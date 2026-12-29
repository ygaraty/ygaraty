"""Native Muse-Glimmer-1.5-30B-NVFP4 sessions wired into the standard Ygaraty runner and chat UI."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import secrets
import socket
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

from ygaraty.backend_contracts.models import SessionState

from ygaraty.backends.progress import stage
from ygaraty.backends.webgpu.browser_assets import BROWSER_ROOT, CHAT_VENDOR, chat_origin
from ygaraty.serving.lan import check_address, lan_address, lan_certificate
from ygaraty.serving.sharing import serve_launch

CHAT_ASSETS = {
    **CHAT_VENDOR,
    "/sw.js": ("sw.js", "text/javascript"),
    "/chat": ("session_chat.html", "text/html"),
    "/public_chat.mjs": ("public_chat.mjs", "text/javascript"),
    "/session_stats_view.mjs": ("session_stats_view.mjs", "text/javascript"),
}
MODEL_ID = "muse-glimmer-1.5-30b-nvfp4"
DEFAULT_CONTEXT = 8192
DEFAULT_REPLY_TOKENS = 2048
MAX_BODY = 2 << 20


class MuseSession:
    """In-process Muse-Glimmer-1.5-30B-NVFP4 (+ DFlash-2) session compatible with Ygaraty's official chat UI."""

    def __init__(
        self,
        engine: Any,
        tokenizer: Any,
        *,
        drafter: Any = None,
        api_key: str = "",
        no_auth: bool = False,
        context: int = DEFAULT_CONTEXT,
        max_output: int = DEFAULT_REPLY_TOKENS,
        use_tensor_gemm: bool = False,
        model_id: str = MODEL_ID,
    ) -> None:
        self.engine = engine
        self.drafter = drafter
        self.tokenizer = tokenizer
        self.api_key = api_key
        self.no_auth = no_auth
        self.context = int(context)
        self.max_output = int(max_output)
        self.use_tensor_gemm = bool(use_tensor_gemm)
        self.model_id = model_id
        self.modalities = ["text"]
        self.max_chats = 1
        self.warmed = True
        self.warmup_failed = False

        self.chat_lock = threading.Lock()
        self.active_requests = 0
        self.completed_requests = 0
        self.total_tokens = 0
        self.tok_s_sum = 0.0
        self.tok_s_count = 0
        self.last_tok_s: float | None = None
        self.ttft_sum = 0.0
        self.ttft_count = 0
        self.last_ttft_s: float | None = None

    @property
    def stage_info(self) -> list[dict[str, Any]]:
        return [
            {
                "adapter": getattr(self.engine, "adapter", "GPU"),
                "backend": getattr(self.engine, "backend", "metal"),
                "first": getattr(self.engine, "first", 0),
                "last": getattr(self.engine, "last", 52),
                "dflash2": self.drafter is not None,
                "metal4_tensor_ops": self.use_tensor_gemm,
            }
        ]

    def status(self) -> dict[str, Any]:
        adapter = getattr(self.engine, "adapter", "GPU")
        backend = getattr(self.engine, "backend", "metal")
        extras = [
            x
            for x in (
                "Metal 4" if self.use_tensor_gemm else "",
                "DFlash-2" if self.drafter is not None else "",
            )
            if x
        ]
        label = f"{backend} ({' + '.join(extras)})" if extras else backend
        loaded = int(getattr(self.engine, "loaded_bytes", 0))
        return {
            "model": self.model_id,
            "state": "ready",
            "workers_required": 1,
            "workers_ready": 1,
            "workers_joined": 1,
            "workers": [
                {
                    "slot": 0,
                    "stage": "A",
                    "state": "active",
                    "ready": True,
                    "adapter": adapter,
                    "backend": label,
                    "layers": [
                        int(getattr(self.engine, "first", 0)),
                        int(getattr(self.engine, "last", 52)),
                    ],
                    "gpuPeakBytes": loaded,
                }
            ],
        }

    def chat_status(self) -> dict[str, Any]:
        workers = self.status()["workers"]
        with self.chat_lock:
            active = self.active_requests
            total_tokens = self.total_tokens
            completed = self.completed_requests
            avg_tps = (self.tok_s_sum / self.tok_s_count) if self.tok_s_count else None
            last_tps = self.last_tok_s
            avg_ttft = (self.ttft_sum / self.ttft_count) if self.ttft_count else None
            last_ttft = self.last_ttft_s
        return {
            "state": "ready",
            "network": "one worker, no links",
            "retain_length_limited_answers": True,
            "details": {
                "model": self.model_id,
                "network": "one worker, no links",
                "modalities": list(self.modalities),
                "context_tokens": self.context,
                "max_output_tokens": self.max_output,
                "slots": self.max_chats,
                "warmed": self.warmed,
                "workers_required": 1,
                "workers_ready": 1,
                "workers_joined": 1,
                "stats": {
                    "active_requests": active,
                    "total_tokens": total_tokens if completed else None,
                    "requests": {"completed": completed},
                    "tokens_per_s": {"last": last_tps, "average": avg_tps},
                    "ttft_s": {"last": last_ttft, "average": avg_ttft},
                },
                "workers": [
                    {
                        "stage": "A",
                        "state": w["state"],
                        "adapter": w["adapter"],
                        "gpu_peak_bytes": w["gpuPeakBytes"],
                        "layers": w["layers"],
                        "backend": w["backend"],
                    }
                    for w in workers
                ],
            },
        }

    def generate(
        self,
        data: dict[str, Any],
        *,
        on_text: Any = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        from ygaraty.backends.native.engines.muse_dflash2 import run_local_session_generate

        messages = data.get("messages") or []
        if not isinstance(messages, list):
            raise ValueError("messages must be a list")
        max_tokens = int(data.get("max_tokens") or self.max_output)
        max_tokens = max(1, min(max_tokens, self.context))
        temperature = float(data.get("temperature", 0.0))
        top_p = float(data.get("top_p", 0.95))

        t0 = time.perf_counter()
        with self.chat_lock:
            self.active_requests += 1
            try:
                res = run_local_session_generate(
                    self.engine,
                    self.drafter,
                    self.tokenizer,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    on_text=on_text,
                    cancel_event=cancel_event,
                )
            finally:
                self.active_requests = max(0, self.active_requests - 1)
            elapsed = time.perf_counter() - t0
            gen_n = int(res["generated_tokens"])
            prefill_s = float(res.get("prefill_s", 0.0))
            decode_s = float(res.get("decode_s", 0.0))
            tps = (gen_n / decode_s) if (gen_n > 0 and decode_s > 0) else None
            self.completed_requests += 1
            self.total_tokens += gen_n
            if tps is not None:
                self.last_tok_s = tps
                self.tok_s_sum += tps
                self.tok_s_count += 1
            if prefill_s > 0:
                self.last_ttft_s = prefill_s
                self.ttft_sum += prefill_s
                self.ttft_count += 1

        return {
            "id": "chatcmpl-" + secrets.token_hex(8),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": res["text"]},
                    "finish_reason": res.get("finish_reason", "stop"),
                }
            ],
            "usage": {
                "prompt_tokens": int(res["prompt_tokens"]),
                "completion_tokens": gen_n,
                "total_tokens": int(res["prompt_tokens"]) + gen_n,
                "prefill_s": round(prefill_s, 3),
                "decode_s": round(decode_s, 3),
            },
            "ygaraty": {
                "generated": gen_n,
                "resumedConversationTokens": 0,
                "completionSeconds": elapsed,
                "timeToFirstTokenSeconds": prefill_s,
                "decodeTokensPerSecond": tps,
            },
        }

    def close(self) -> None:
        if self.drafter is not None:
            self.drafter.close()
            self.drafter = None
        if self.engine is not None:
            self.engine.close()
            self.engine = None


from ygaraty.serving.native_http import (
    AsyncNativeHttpServer as _NativeMuseServer,
    SingleWorkerLaunchStatus as _MuseLaunchStatus,
    native_openai_handler as muse_http_handler,
)


def _resolve_muse_dir(args: Any) -> Path:
    ckpt = getattr(args, "checkpoint", None)
    if ckpt is not None:
        p = Path(ckpt).expanduser().resolve()
        return p.parent if p.is_file() else p
    default_dir = (
        Path.home() / ".cache" / "ygaraty" / "models" / "Muse-Glimmer-1.5-30B-NVFP4"
    )
    if not (default_dir / "model.safetensors.index.json").is_file():
        from ygaraty.backends.native.engines.muse_glimmer_runner import pull_muse_glimmer_nvfp4

        stage("Model", "Downloading Muse-Glimmer-1.5-30B-NVFP4")
        pull_muse_glimmer_nvfp4(default_dir, include_drafter=True)
    return default_dir


def load_muse_session(
    model_dir: Path,
    *,
    drafter_dir: Path | None = None,
    api_key: str = "",
    no_auth: bool = False,
    context: int = DEFAULT_CONTEXT,
    max_output: int = DEFAULT_REPLY_TOKENS,
    tensor_gemm: str = "auto",
    speculative: str = "auto",
) -> MuseSession:
    from tokenizers import Tokenizer
    from ygaraty.checkpoints.safetensors_index import read_safetensors_dir
    from ygaraty.backends.native.engines.muse_dflash2 import MuseDFlash2Drafter
    from ygaraty.backends.native.engines.muse_glimmer_runner import (
        MuseGlimmerStageEngine,
        _detect_m5_metal4,
    )

    model_dir = Path(model_dir).expanduser().resolve()
    d_dir = (
        Path(drafter_dir).expanduser().resolve()
        if drafter_dir is not None
        else (model_dir.parent / "Muse-Glimmer-1.5-30B-NVFP4-assistant")
    )
    has_drafter = (
        speculative != "off"
        and d_dir.is_dir()
        and (d_dir / "model.safetensors").is_file()
    )
    use_tensor = _detect_m5_metal4() if tensor_gemm == "auto" else (tensor_gemm == "on")
    tap_layers: tuple[int, ...] = ()
    verify_sizes: tuple[int, ...] = ()
    if has_drafter:
        dc = read_safetensors_dir(d_dir).config["dflash_config"]
        tap_layers = tuple(int(x) for x in dc["target_layer_ids"])
        block_size = int(dc.get("block_size", 16))
        verify_sizes = (8, block_size) if block_size > 8 else (block_size,)

    engine = MuseGlimmerStageEngine(
        model_dir,
        first=0,
        last=52,
        backend="metal",
        context=context,
        use_tensor_gemm=use_tensor,
        dflash_tap_layers=tap_layers,
        verify_batches=verify_sizes,
    )
    drafter = (
        MuseDFlash2Drafter(d_dir, engine, use_tensor_gemm=use_tensor)
        if has_drafter
        else None
    )
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    return MuseSession(
        engine,
        tok,
        drafter=drafter,
        api_key=api_key,
        no_auth=no_auth,
        context=context,
        max_output=max_output,
        use_tensor_gemm=use_tensor,
    )


def run(args: Any) -> int:
    """Launch Muse-Glimmer-1.5-30B-NVFP4 via the standard Ygaraty run/serve lifecycle."""
    from ygaraty.serving.cli import ensure_keys

    no_auth = getattr(args, "no_auth", False)
    args.workers = int(getattr(args, "contributors", None) or 1)
    context = DEFAULT_CONTEXT if getattr(args, "context", None) is None else int(args.context)
    output_limit = (
        DEFAULT_REPLY_TOKENS
        if getattr(args, "generate", None) is None
        else int(args.generate)
    )
    if not 1 <= args.port <= 65535:
        raise ValueError("Require port 1–65535")

    model_dir = _resolve_muse_dir(args)
    args.workspace = (
        getattr(args, "workspace", None)
        or Path(os.environ.get("YGARATY_WORKSPACE_ROOT", "runs"))
        / MODEL_ID
        / f"{args.workers}-workers"
    ).resolve()
    args.keys = args.workspace / "keys"
    args.native_muse = True
    args.context = context
    args.planned_tokens = output_limit
    args.planned_quant = "NVFP4"
    args.model_id = MODEL_ID
    args.share = getattr(args, "public", False)
    args.tls = None
    args.route_label = "local Metal 4 + DFlash-2"

    if getattr(args, "public_url", None):
        pass
    elif not args.share:
        if getattr(args, "lan", None):
            address = lan_address() if args.lan == "auto" else check_address(args.lan)
            args.host = address
            host = f"[{address}]" if ":" in address else address
            args.public_url = f"https://{host}:{args.port}"
            args.tls = lan_certificate(args.workspace / ".lan", address)
        else:
            address = args.host
            host = f"[{address}]" if ":" in address else address
            args.public_url = f"http://{host}:{args.port}"
            args.tls = None

    ensure_keys(args.keys)
    owner_key = (args.keys / "owner.key").read_text().strip()

    if getattr(args, "prepare_only", False):
        prepared = {
            "prepared": True,
            "model": MODEL_ID,
            "workers": args.workers,
            "checkpoint": str(model_dir),
            "workspace": str(args.workspace),
            "keys": str(args.keys),
        }
        if getattr(args, "json", False):
            return json.dumps(prepared)  # type: ignore[return-value]
        print(f"Prepared {MODEL_ID} in {args.workspace}")
        return 0

    stage("Workspace", "Loading Muse-Glimmer-1.5-30B-NVFP4")
    session = load_muse_session(
        model_dir,
        drafter_dir=getattr(args, "drafter", None),
        api_key=owner_key,
        no_auth=no_auth,
        context=context,
        max_output=output_limit,
        speculative=getattr(args, "speculative", "auto"),
    )

    class HTTPServer(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in args.host else socket.AF_INET

    stage("Server", f"Starting on port {args.port}")
    try:
        with HTTPServer((args.host, args.port), muse_http_handler(session)) as http:
            if args.tls:
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.load_cert_chain(*args.tls)
                http.socket = ctx.wrap_socket(
                    http.socket, server_side=True, do_handshake_on_connect=False
                )
            app = SimpleNamespace(
                state=SimpleNamespace(session=_MuseLaunchStatus(session))
            )
            asyncio.run(serve_launch(_NativeMuseServer(http), app, args))
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
    return 0
