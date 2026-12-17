"""Local-bundle factory without platform imports or provider provisioning."""

import asyncio
from pathlib import Path

from ygaraty.backend_contracts.models import (
    BackendDescriptor,
    Route,
    SessionSpec,
)
from ygaraty.backend_contracts.protocols import RuntimeServices

from .bundle_validation import remote_base
from .configuration import WebGPUConfig, json_object
from .preparation import prepare_session
from .session import WebGPUSession


def _attach_multimodal(engine, bundle_path, metadata, *, model_id: str | None = None):
    """Attach optional mmproj auto-discovery, lazy vision encoder, and Stage-0 token embed lookup."""
    import os
    import threading
    import numpy as np
    from .checkpoints.source import find_mmproj_gguf, hf_cache_root, standard_hf_hub_dirs
    from .checkpoints.gguf_remote import GGML_TYPES
    from ygaraty.multimodal.mmproj import dequantize_rows, load_mmproj
    from ygaraty.multimodal.qwen_vision import QwenVisionEncoder

    mode = os.environ.get("YGARATY_MODE", "auto").strip().lower()
    if mode == "text":
        engine.mmproj_path = None
        engine.vision_encoder = None
        engine.vision_disabled = True
        engine.get_vision_encoder = lambda: None
        return

    engine.vision_disabled = False
    env_mmproj = os.environ.get("YGARATY_MMPROJ")
    mmproj = Path(env_mmproj).expanduser().resolve() if env_mmproj else None
    if mmproj is not None and not mmproj.is_file():
        mmproj = None
    if mmproj is None:
        search_paths = [Path(bundle_path), Path(bundle_path).parent.parent]
        for entry in (getattr(engine, "files", None) or {}).values():
            p = Path(entry[0]) if isinstance(entry, tuple) else Path(entry)
            if p.suffix.lower() == ".gguf":
                search_paths.append(p)
                break
        if model_id:
            try:
                from . import model_registry

                rec = model_registry.load().models.get(model_id)
                if rec and rec.hf and rec.hf.mmproj:
                    search_paths.extend(standard_hf_hub_dirs(rec.hf.repo))
                    search_paths.append(hf_cache_root() / rec.hf.repo.replace("/", "--"))
            except Exception:
                pass
        for cand in search_paths:
            mmproj = find_mmproj_gguf(cand)
            if mmproj is not None:
                break
    engine.mmproj_path = mmproj
    engine.vision_encoder = None
    enc_lock = threading.Lock()

    def get_vision_encoder():
        if engine.vision_encoder is not None:
            return engine.vision_encoder
        if engine.mmproj_path is None:
            return None
        with enc_lock:
            if engine.vision_encoder is None:
                import platform

                placement = os.environ.get("YGARATY_VISION_PLACEMENT", "auto").strip().lower()
                if placement != "coordinator" and platform.system() == "Darwin":
                    try:
                        from ygaraty.multimodal.metal_vision import NativeMetalVisionEncoder

                        engine.vision_encoder = NativeMetalVisionEncoder(engine.mmproj_path)
                    except Exception:
                        engine.vision_encoder = QwenVisionEncoder(load_mmproj(engine.mmproj_path))
                else:
                    engine.vision_encoder = QwenVisionEncoder(load_mmproj(engine.mmproj_path))
        return engine.vision_encoder

    engine.get_vision_encoder = get_vision_encoder

    # Build a lightweight row-lookup helper for token_embd.weight from Stage 0's embed chunks.
    stage0_entry = engine.stages[0] if getattr(engine, "stages", None) else {}
    stage0 = (stage0_entry.get("manifest") if isinstance(stage0_entry, dict) else {}) or {}
    if engine.mmproj_path is not None and getattr(engine, "inbox", None):
        hidden_dim = int((stage0.get("config") or {}).get("hidden", 0))
        cap = int(getattr(engine, "capacity", 4096) or 4096)
        if hidden_dim > 0 and hasattr(engine.inbox[0], "max_bytes"):
            engine.inbox[0].max_bytes = max(engine.inbox[0].max_bytes, cap * (hidden_dim * 4 + 12))
    embed_info = stage0.get("embed")
    chunks = (embed_info or {}).get("chunks") or []
    files_map = getattr(engine, "files", None) or {}
    block_by_kind = {kind: (cnt, sz) for kind, cnt, sz in GGML_TYPES.values()}

    if chunks:
        chunk_specs = []
        cursor = 0
        for part in chunks:
            rows = int(part["shape"][0])
            cols = int(part["shape"][1])
            kind = str(part["kind"])
            blk, bsz = block_by_kind[kind]
            row_bytes = (cols // blk) * bsz
            entry = files_map.get(part["file"])
            if isinstance(entry, tuple):
                fpath, base_offset = Path(entry[0]), int(entry[1])
            elif entry is not None:
                fpath, base_offset = Path(entry), 0
            else:
                fpath, base_offset = Path(bundle_path).parent / part["file"], 0
            chunk_specs.append((cursor, cursor + rows, kind, cols, row_bytes, fpath, base_offset))
            cursor += rows

        def embed_tokens(token_ids):
            if not token_ids:
                return np.zeros((0, chunk_specs[0][3]), dtype=np.float32)
            hidden = chunk_specs[0][3]
            out = np.empty((len(token_ids), hidden), dtype=np.float32)
            # Group lookups by chunk file to minimize seeks.
            by_chunk = {}
            for idx, tid in enumerate(token_ids):
                tid_i = int(tid)
                for c_idx, (lo, hi, *_rest) in enumerate(chunk_specs):
                    if lo <= tid_i < hi:
                        by_chunk.setdefault(c_idx, []).append((idx, tid_i - lo))
                        break
                else:
                    raise ValueError(f"Token ID {tid_i} out of embedding table range")
            for c_idx, pairs in by_chunk.items():
                _, _, kind, cols, row_bytes, fpath, base_offset = chunk_specs[c_idx]
                buf = bytearray(len(pairs) * row_bytes)
                with fpath.open("rb") as fh:
                    for pos, (_, local_row) in enumerate(pairs):
                        fh.seek(base_offset + local_row * row_bytes)
                        raw = fh.read(row_bytes)
                        if len(raw) != row_bytes:
                            raise ValueError(f"Truncated embedding row {local_row} in {fpath}")
                        buf[pos * row_bytes : (pos + 1) * row_bytes] = raw
                decoded = dequantize_rows(bytes(buf), kind, len(pairs), cols)
                for pos, (out_idx, _) in enumerate(pairs):
                    out[out_idx] = decoded[pos]
            return out

        engine.embed_tokens = embed_tokens


def load_engine(path, output, config, metadata, *, turn=None, model_id=None):
    from ._legacy.prepared import PreparedSession

    # __new__ lets failed initialization unwind handles acquired before errors.
    engine = PreparedSession.__new__(PreparedSession)
    try:
        engine.__init__(
            path,
            output,
            [{"layers": list(bounds)} for bounds in config.stage_layers],
            config.memory_budget_bytes / 1024**3,
            route={
                Route.RELAY: "relay",
                Route.DIRECT: "webrtc",
                Route.PRIVATE_TURN: "private",
            }[config.route],
            turn=turn,
            context_window=config.context_tokens,
            conversation_slots=config.conversation_slots,
            metadata=metadata,
        )
        # Chat/API ingress stays on HTTP; only contributor links use WebRTC.
        for stage in engine.stages:
            stage["fixture"]["chat_direct"] = False
        _attach_multimodal(engine, path, metadata, model_id=model_id)
    except BaseException:
        log = getattr(engine, "log", None)
        if log is not None:
            log.close()
        raise
    return engine


class WebGPUFactory:
    def __init__(
        self,
        bundle: Path,
        output: Path,
        *,
        engine_loader=load_engine,
        turn=None,
    ):
        self.bundle = Path(bundle).resolve()
        self.output = Path(output).resolve()
        self._loader = engine_loader
        self.turn = turn

    def describe(self) -> BackendDescriptor:
        return BackendDescriptor("webgpu", "0.1.0a1")

    def validate(self, spec: SessionSpec) -> None:
        config = WebGPUConfig.from_contract(spec.configuration)
        if config.route == Route.PRIVATE_TURN and self.turn is None:
            raise ValueError(
                "TURN-only routes require a configured TURN server"
            )

    async def open(
        self, spec: SessionSpec, services: RuntimeServices
    ) -> WebGPUSession:
        self.validate(spec)
        config = WebGPUConfig.from_contract(spec.configuration)
        if self.bundle.stat().st_size > 16 << 20:
            raise ValueError("Bundle exceeds 16 MiB")
        raw = self.bundle.read_bytes()
        prepare_session(spec, bundle=raw)
        metadata = json_object(raw)
        remote_base(metadata)  # local, or public HTTPS weight pieces
        # Retain the worker until initialization completes, even on cancel.
        extra_kwargs = {"turn": self.turn} if config.route != Route.RELAY else {}
        if self._loader is load_engine:
            extra_kwargs["model_id"] = spec.model.model_id
        loading = asyncio.create_task(
            asyncio.to_thread(
                self._loader,
                self.bundle,
                self.output,
                config,
                metadata,
                **extra_kwargs,
            )
        )
        try:
            engine = await asyncio.shield(loading)
        except asyncio.CancelledError:
            engine = await loading
            await asyncio.to_thread(engine.close)
            raise
        return WebGPUSession(spec, config, services, engine)
