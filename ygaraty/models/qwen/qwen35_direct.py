"""Direct-GGUF Qwen3.5 / S5 manifest inspector and unified Stage Image compiler.

Reads raw GGUF headers directly (no prepared bundles, no 512-token cap) and
lowers any Qwen3.5/S5 model (0.8B, s5-nano, 9B, 27B) through:
  GGUF header -> build_qwen35_tape() -> lower_tape_to_stage_ir() -> link_stage_image()
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ygaraty.compiler.gguf_planner import (
    DistributedPlan,
    WorkerProfile,
    extract_gguf_profile,
    plan_distributed_stages,
)
from ygaraty.compiler.kernel_registry import link_stage_image

from .qwen35_tape import build_qwen35_tape


def inspect_qwen35_gguf(
    path: str | Path, *, context: int = 16384
) -> dict[str, Any]:
    """Read raw Qwen3.5 / S5 GGUF headers into a direct-execution manifest."""
    from ygaraty.backends.webgpu.checkpoints import gguf_remote

    p = Path(path).expanduser().resolve()
    expected = [p.with_name(n) for n in gguf_remote.split_names(p.name)]
    paths = expected if all(cand.is_file() for cand in expected) else [p]
    header = gguf_remote.read_split_headers(paths)

    blocks = int(header.get("block_count"))
    prediction_blocks = int(header.get("nextn_predict_layers", 0))
    if not 0 <= prediction_blocks < blocks:
        raise ValueError(f"Invalid GGUF prediction layer count {prediction_blocks} for {blocks} blocks")
    layers = blocks - prediction_blocks
    hidden = int(header.get("embedding_length"))
    inter = int(header.get("feed_forward_length"))
    heads = int(header.get("attention.head_count"))
    kv_heads = int(header.get("attention.head_count_kv"))
    head_dim = int(header.get("attention.key_length") or 256)
    kh = int(header.get("ssm.group_count") or 16)
    vh = int(header.get("ssm.time_step_rank") or 32)
    dh = int(header.get("ssm.state_size") or 128)
    kernel = int(header.get("ssm.conv_kernel") or 4)
    tied = "output.weight" not in header.tensors
    full_every = int(header.get("full_attention_interval") or 4)
    recurrent = [((i + 1) % full_every) != 0 for i in range(layers)]

    tensors = {
        name: {
            "shard": int(t.shard),
            "offset": int(t.offset),
            "nbytes": int(t.nbytes),
            "row_bytes": int(t.row_bytes),
            "shape": list(t.shape),
            "kind": str(t.kind),
        }
        for name, t in header.tensors.items()
    }
    return {
        "paths": [str(item) for item in paths],
        "config": {
            "family": "qwen35",
            "layers": layers,
            "hidden": hidden,
            "intermediate": inter,
            "hc": 1,
            "heads": heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "rope_base": float(header.get("rope.freq_base", 10000000)),
            "rotary": int(header.get("rope.dimension_count", head_dim // 4)),
            "kh": kh,
            "vh": vh,
            "dh": dh,
            "kernel": kernel,
            "top_k": 1,
            "experts": 1,
            "tied_embeddings": tied,
            "context": int(context),
            "recurrent": recurrent,
        },
        "tensors": tensors,
    }


def compile_qwen35_direct_stage(
    manifest: Mapping[str, Any],
    first: int,
    last: int,
    *,
    target: str = "metal",
    context: int | None = None,
    slots: int = 1,
    fuse_projections: bool = True,
    fold_rms_norm: bool = False,
    compile_spirv: bool = False,
    projection_tile: int | None = None,
    tensor_prefill: bool = False,
    verify_drafts: int = 0,
) -> dict[str, Any]:
    """Compile a direct-GGUF Qwen3.5/S5 slice [first, last) via ShapeTape -> StageImageV2."""
    from ygaraty.compiler.tape_inference import lower_tape_to_stage_ir

    tape = build_qwen35_tape(
        manifest,
        first,
        last,
        context=context,
        slots=slots,
        fuse_projections=fuse_projections,
        fold_rms_norm=fold_rms_norm,
    )
    portable = lower_tape_to_stage_ir(
        tape,
        manifest,
        first=first,
        last=last,
        context=context,
        tile_attention=(
            target == "metal"
            or tensor_prefill
            or projection_tile is not None
            or verify_drafts > 0
        ),
        projection_tile=projection_tile,
        tensor_prefill=tensor_prefill,
        verify_drafts=verify_drafts,
    )
    if target == "portable":
        return portable
    return link_stage_image(
        portable,
        target=target,
        compile_spirv=compile_spirv,
    )


def plan_and_compile_qwen35(
    manifest: Mapping[str, Any],
    workers: list[WorkerProfile],
    *,
    context: int | None = None,
    slots: int = 1,
    fuse_projections: bool = True,
) -> tuple[DistributedPlan, list[dict[str, Any]]]:
    """Auto-split a direct-GGUF Qwen3.5/S5 model across heterogeneous workers and compile each stage."""
    profile = extract_gguf_profile(manifest, context=context)
    plan = plan_distributed_stages(profile, workers, requested_slots=slots)
    images = []
    for st, w in zip(plan.stages, workers):
        target = "metal" if w.backend == "metal" else "vulkan"
        images.append(
            compile_qwen35_direct_stage(
                manifest,
                st.first,
                st.last,
                target=target,
                context=context,
                slots=st.planned_slots,
                fuse_projections=fuse_projections,
            )
        )
    return plan, images
