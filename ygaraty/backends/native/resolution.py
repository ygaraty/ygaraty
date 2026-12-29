"""Describe the local compiler inputs for an available Metal stage."""
import ctypes
import os

from ..webgpu._legacy.join_capabilities import matching_stages
from .qwen35_context import VERIFIED, WINDOW, stage_identity


def has_libdatachannel():
    if os.getenv("YGARATY_DISABLE_WEBRTC"):
        return False
    override = os.getenv("YGARATY_LIBDATACHANNEL")
    candidates = (
        override,
        "libdatachannel.so",
        "libdatachannel.so.0.24",
        "libdatachannel.so.0",
        "libdatachannel.dylib",
        "/opt/homebrew/lib/libdatachannel.dylib",
        "/usr/local/lib/libdatachannel.dylib",
    )
    for name in candidates:
        if not name:
            continue
        try:
            lib = ctypes.CDLL(name)
            if hasattr(lib, "rtcCreatePeerConnection"):
                return True
        except OSError:
            continue
    return False


def stage_recipe(engine, backend="metal"):
    if backend not in ("metal", "wgpu", "vulkan"):
        raise ValueError("Unknown native stage backend")
    runtime = {"wgpu": "Linux wgpu-native", "vulkan": "Linux Vulkan", "metal": "direct Metal"}[backend]
    engine.expire_contributors()
    roster = engine.contributor_roster()
    with engine.lock, roster.lock:
        occupied = {r["slot"] for r in roster.records.values() if r["state"] != "former"}
        stages = engine.stages
        if engine.state != "waiting":
            raise ValueError("Session is not accepting contributors")
        reason = f"No free compatible {runtime} stage: all stages are occupied"
        for index, stage in enumerate(stages):
            if index in occupied:
                continue
            f, m = stage["fixture"], stage["manifest"]
            caps = dict(version=1, profile="image", layers=stage["layers"], stages=len(stages),
                        capacity=f["max_positions"], chunk=f["max_tokens"],
                        metal_tape=backend == "metal", native_tape=backend in ("metal", "vulkan"),
                        webrtc=has_libdatachannel(),
                        draft=backend in ("metal", "vulkan"))
            reasons = {}
            if index not in matching_stages(stages, caps, "spaces" if engine.storage else "local", engine.files, reasons=reasons):
                reason = reasons[index]
                continue
            if m["plan"]["family"] not in ("qwen35", "qwen3moe", "kolibri1", "inkling2"):
                reason = f"{runtime} does not support model family {m['plan']['family']}"
                continue
            if f["max_tokens"] > 64:
                reason = f"{runtime} supports chunks up to 64 tokens; the session requires {f['max_tokens']}"
                continue
            config = m["config"]
            is_inkling2 = m["plan"]["family"] == "inkling2"
            if is_inkling2:
                geometry = (config["layers"], config["hidden"], config["top_k"] * 2 * config["expert_ffn"])
                target, capacity = "tape", 16384
            else:
                geometry = (config["layers"], config["hidden"], config["intermediate"])
                targets = {
                    (24, 1024, 3584): ("dense", 4096),
                    (24, 2048, 6144): ("tape", WINDOW),
                    (32, 4096, 12288): ("packed", 512),
                    (32, 2560, 9216): ("packed", 16384),
                    (64, 5120, 17408): ("tape", 16384),
                    (48, 2048, 12288): ("tape", 32768),
                    (50, 1024, 2304): ("tape", 16384),
                }
                if geometry not in targets:
                    reason = f"Unsupported {runtime} model geometry {geometry}"
                    continue
                target, capacity = targets[geometry]
                embed_chunks = (m.get("embed") or {}).get("chunks")
                has_quant_embed = bool(embed_chunks and embed_chunks[0].get("kind") in ("Q4_K", "Q6_K"))
                if (
                    target == "packed"
                    and backend in ("metal", "vulkan")
                    and len(stages) == 1
                    and (
                        has_quant_embed
                        or config.get("vocab") == 248320
                        or getattr(engine, "mmproj_path", None) is not None
                    )
                ):
                    target, capacity = "tape", WINDOW
            if f["max_positions"] > capacity and backend == "metal" and len(stages) == 1:
                pieces = {n: [engine.files[n][2], engine.hashes[n]] for n in stage["names"]}
                if stage_identity(m, pieces) in VERIFIED.values():
                    target, capacity = "tape", WINDOW
            if f["max_positions"] > capacity:
                reason = f"This {runtime} runtime supports {capacity} positions; the session requires {f['max_positions']}"
                continue
            if target == "tape":
                if backend not in ("metal", "vulkan"):
                    reason = "Format 2 Tape sessions require a Metal or Vulkan contributor"
                    continue
                if len(stages) != 1 and not is_inkling2 and geometry not in ((64, 5120, 17408), (48, 2048, 12288)):
                    reason = "Format 2 split Tape sessions require Qwen3.8-27B, Qwen3-Coder-30B-A3B, or Inkling-2"
                    continue
                if stage["layers"][0] == 0:
                    if is_inkling2:
                        emb = (m.get("tensors") or {}).get("token_embd.weight") or {}
                        if emb.get("kind") != "Q8_0":
                            reason = "Inkling-2 native Tape requires Q8_0 embeddings"
                            continue
                    else:
                        chunks = (m.get("embed") or {}).get("chunks")
                        if not chunks or chunks[0].get("kind") not in ("Q4_K", "Q6_K"):
                            reason = "Quantized Metal Tape requires Q4_K or Q6_K embeddings"
                            continue
            if target == "dense":
                if backend != "metal":
                    reason = "Linux standalone C supports packed 9B and S5 stages; use --runtime deno-native for dense stages"
                    continue
                if len(stages) != 1:
                    reason = "The dense Metal image requires all 24 layers on one worker"
                    continue
                if any(t["kind"] not in ("F32", "BF16") for layer in m["layers"] for t in layer["tensors"].values()):
                    chunks = (m.get("embed") or {}).get("chunks")
                    if not chunks or chunks[0].get("kind") != "Q6_K":
                        reason = "Quantized 0.8B Tape requires Q6_K embeddings"
                        continue
                    target = "tape"
            half = engine.selftest["f16"]
            stage_fixture = {k: f[k] for k in ("max_positions", "max_tokens", "kv", "wire")}
            if f.get("draft"):
                stage_fixture["draft"] = f["draft"]
            return dict(version=1, target=target, index=index, stages=len(stages),
                        stage=dict(manifest=m, layers=stage["layers"], fixture=stage_fixture),
                        files={n: dict(length=engine.files[n][2], sha256=engine.hashes[n]) for n in stage["names"]},
                        cases=engine.selftest["cases"], f16=half, half_bytes=len(engine.test_files[half]))
    raise ValueError(reason)


def vision_stage_recipe(engine, backend="metal"):
    """Build a version-1 native StageImageV2 recipe for a dedicated `role="vision"` contributor."""
    if backend not in ("metal", "vulkan"):
        raise ValueError(f"Vision stages require a native Metal or Vulkan worker, got {backend!r}")
    mmproj = getattr(engine, "mmproj_path", None)
    if mmproj is None:
        raise ValueError("This session has no mmproj vision encoder configured")
    from ygaraty.models.qwen import compile_qwen_vision_stage

    stage_img = compile_qwen_vision_stage(mmproj, target=backend)
    return dict(
        version=1,
        target="vision",
        stageRole="vision",
        backend=backend,
        mmproj=str(mmproj),
        image=stage_img,
    )
