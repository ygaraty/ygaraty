"""Native `aspaslabs/pascal-mini-base` (`aspas_rlm_v11`) wired into Ygaraty's general runner & chat UI."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import socket
import ssl
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ygaraty.backend_contracts.models import SessionState

from ygaraty.backends.progress import stage
from ygaraty.serving.lan import check_address, lan_address, lan_certificate
from ygaraty.serving.sharing import serve_launch
from ygaraty.serving.native_http import (
    AsyncNativeHttpServer as _NativeMuseServer,
    native_openai_handler as muse_http_handler,
)

MODEL_ID = "pascal-mini-base"
DEFAULT_CONTEXT = 2048
DEFAULT_REPLY_TOKENS = 512


def _messages_to_base_prompt(messages: list[dict[str, Any]]) -> str:
    """Convert chat messages into a plain-text continuation prompt (base model, no chat template)."""
    parts: list[str] = []
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(
                str(p.get("text", ""))
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            )
        if isinstance(content, str) and content:
            parts.append(content)
    return "\n\n".join(parts)


class PascalSession:
    """In-process `aspas_rlm_v11` session with continuous batching for up to `slots` concurrent streams."""

    def __init__(
        self,
        engine: Any,
        tokenizer: Any,
        *,
        api_key: str = "",
        no_auth: bool = False,
        context: int = DEFAULT_CONTEXT,
        max_output: int = DEFAULT_REPLY_TOKENS,
        slots: int | None = None,
        model_id: str = MODEL_ID,
    ) -> None:
        from ygaraty.backends.native.engines.pascal_runner import PascalContinuousBatcher

        self.engine = engine
        self.tokenizer = tokenizer
        self.api_key = api_key
        self.no_auth = no_auth
        self.context = int(context)
        self.max_output = int(max_output)
        self.model_id = model_id
        self.modalities = ["text"]
        self.max_chats = int(slots if slots is not None else getattr(engine, "num_slots", 1))
        self.warmed = True
        self.warmup_failed = False
        self._batcher = (
            PascalContinuousBatcher(engine, tokenizer)
            if hasattr(engine, "step_batch")
            else None
        )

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
                "first": 0,
                "last": getattr(self.engine, "logical_layers", 12),
                "loops": getattr(self.engine, "num_loops", 2),
            }
        ]

    def status(self) -> dict[str, Any]:
        adapter = getattr(self.engine, "adapter", "GPU")
        loops = getattr(self.engine, "num_loops", 2)
        logical = getattr(self.engine, "logical_layers", 12)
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
                    "backend": f"metal (RLM-MoE ×{loops})",
                    "layers": [0, logical],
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
        from ygaraty.backends.native.engines.pascal_runner import pascal_generate

        messages = data.get("messages") or []
        if not isinstance(messages, list):
            raise ValueError("messages must be a list")
        prompt = _messages_to_base_prompt(messages)
        max_tokens = int(data.get("max_tokens") or self.max_output)
        max_tokens = max(1, min(max_tokens, self.context))
        temperature = float(data.get("temperature", 0.0))
        top_p = float(data.get("top_p", 0.95))

        t0 = time.perf_counter()
        with self.chat_lock:
            self.active_requests += 1
        try:
            if self._batcher is not None:
                res = self._batcher.submit(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    on_text=on_text,
                    cancel_event=cancel_event,
                )
            else:
                with self.chat_lock:
                    res = pascal_generate(
                        self.engine,
                        self.tokenizer,
                        prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        on_text=on_text,
                        cancel_event=cancel_event,
                    )
        finally:
            with self.chat_lock:
                self.active_requests = max(0, self.active_requests - 1)
        elapsed = time.perf_counter() - t0
        gen_n = int(res["generated_tokens"])
        prefill_s = float(res.get("prefill_s", 0.0))
        decode_s = float(res.get("decode_s", 0.0))
        tps = (gen_n / decode_s) if (gen_n > 0 and decode_s > 0) else None
        with self.chat_lock:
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
        if self._batcher is not None:
            self._batcher.close()
            self._batcher = None
        if self.engine is not None:
            self.engine.close()
            self.engine = None


class _PascalLaunchStatus:
    def __init__(self, session: PascalSession) -> None:
        self.session = session
        self.engine = self

    def snapshot(self) -> Any:
        return SimpleNamespace(state=SessionState.READY)

    def status(self) -> dict[str, Any]:
        return {
            "network": "one worker, no links",
            "roster": {
                "required": 1,
                "contributors": [{"assignment": {"stage": "A"}, "state": "active"}],
            },
        }


def _resolve_pascal_dir(args: Any) -> Path:
    ckpt = getattr(args, "checkpoint", None)
    if ckpt is not None:
        p = Path(ckpt).expanduser().resolve()
        return p.parent if p.is_file() else p
    default_dir = Path.home() / ".cache" / "ygaraty" / "models" / "pascal-mini-base"
    if not (default_dir / "model.safetensors").is_file():
        from ygaraty.backends.native.engines.pascal_runner import pull_pascal_mini_base

        stage("Model", "Downloading aspaslabs/pascal-mini-base")
        pull_pascal_mini_base(default_dir)
    return default_dir


def load_pascal_session(
    model_dir: Path,
    *,
    api_key: str = "",
    no_auth: bool = False,
    context: int = DEFAULT_CONTEXT,
    max_output: int = DEFAULT_REPLY_TOKENS,
    slots: int = 8,
    num_loops: int | None = None,
) -> PascalSession:
    from tokenizers import Tokenizer
    from ygaraty.backends.native.engines.pascal_runner import PascalMetalEngine

    model_dir = Path(model_dir).expanduser().resolve()
    engine = PascalMetalEngine(
        model_dir, context=context, slots=slots, num_loops=num_loops
    )
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    return PascalSession(
        engine,
        tok,
        api_key=api_key,
        no_auth=no_auth,
        context=context,
        max_output=max_output,
        slots=slots,
    )


def run(args: Any) -> int:
    """Launch `aspaslabs/pascal-mini-base` via the standard Ygaraty run/serve lifecycle."""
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

    model_dir = _resolve_pascal_dir(args)
    args.workspace = (
        getattr(args, "workspace", None)
        or Path(os.environ.get("YGARATY_WORKSPACE_ROOT", "runs"))
        / MODEL_ID
        / f"{args.workers}-workers"
    ).resolve()
    args.keys = args.workspace / "keys"
    args.native_muse = True  # Reuse in-process native coordinator path in launch.py
    args.context = context
    args.planned_tokens = output_limit
    args.planned_quant = "FP16"
    args.model_id = MODEL_ID
    args.share = getattr(args, "public", False)
    args.tls = None
    args.route_label = "local Metal RLM-MoE"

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

    slots = int(getattr(args, "slots", None) or 8)
    stage("Workspace", "Loading aspaslabs/pascal-mini-base")
    session = load_pascal_session(
        model_dir,
        api_key=owner_key,
        no_auth=no_auth,
        context=context,
        max_output=output_limit,
        slots=slots,
    )

    class HTTPServer(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in args.host else socket.AF_INET

    stage("Server", f"Starting on port {args.port}")
    try:
        with HTTPServer((args.host, args.port), muse_http_handler(session)) as http:  # type: ignore[arg-type]
            if args.tls:
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.load_cert_chain(*args.tls)
                http.socket = ctx.wrap_socket(
                    http.socket, server_side=True, do_handshake_on_connect=False
                )
            app = SimpleNamespace(
                state=SimpleNamespace(session=_PascalLaunchStatus(session))
            )
            asyncio.run(serve_launch(_NativeMuseServer(http), app, args))
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
    return 0
