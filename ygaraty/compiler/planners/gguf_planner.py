"""Direct-GGUF model profiler and heterogeneous distributed stage planner.

Extracts per-layer memory and active decode bandwidth costs straight from a
GGUF manifest (no prepared bundle required) and computes optimal contiguous
layer splits across heterogeneous workers using exact dynamic programming.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

GIB = 1024**3
MIB = 1024**2

ROUTED_EXPERT_SUFFIXES = frozenset(
    {
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
        "ffn_gate_up_exps.weight",
    }
)

# Default penalty multipliers when weights cannot stay resident in GPU memory.
DEFAULT_OFFLOAD_BW_GB_S = 14.0  # PCIe / CPU-offloaded expert read throughput
DEFAULT_PLE_DISK_MS = 0.35      # Per-token disk lookup latency for streamed PLE
DEFAULT_DISPATCH_MS = 0.08      # Fixed per-layer GPU dispatch overhead
DEFAULT_STAGE_HOP_MS = 0.45     # Network activation hop between adjacent stages


@dataclass(frozen=True)
class LayerProfile:
    """Memory and per-token decode cost of one transformer/hybrid layer."""

    index: int
    kind: str  # "recurrent", "full", or "dense"
    trunk_bytes: int
    moe_bytes: int
    kv_per_slot_bytes: int
    active_weight_bytes: int


@dataclass(frozen=True)
class ModelProfile:
    """Hardware-independent cost profile extracted from a GGUF manifest."""

    family: str
    layers: tuple[LayerProfile, ...]
    embed_bytes: int
    head_bytes: int
    ple_bytes: int
    drafter_bytes: int
    context: int
    vocab: int
    hidden: int
    top_k: int
    experts: int

    @property
    def num_layers(self) -> int:
        return len(self.layers)


@dataclass(frozen=True)
class WorkerProfile:
    """Hardware capabilities of a single contributor."""

    memory_budget_bytes: int
    bandwidth_gb_s: float = 100.0
    name: str = ""
    backend: str = "native"
    max_buffer_bytes: int = 0
    offload_bw_gb_s: float = DEFAULT_OFFLOAD_BW_GB_S
    prefer_ple_resident: bool = True

    @classmethod
    def from_capabilities(
        cls,
        caps: Mapping[str, Any],
        *,
        name: str = "",
        default_budget_bytes: int = 16 * GIB,
        default_bandwidth_gb_s: float = 100.0,
    ) -> WorkerProfile:
        """Build a WorkerProfile from a contributor /join capabilities payload."""
        budget = (
            caps.get("memory_budget_bytes")
            or caps.get("memoryBudgetBytes")
            or caps.get("vram_bytes")
            or caps.get("memory_bytes")
            or default_budget_bytes
        )
        bw = (
            caps.get("bandwidth_gb_s")
            or caps.get("bandwidthGbS")
            or caps.get("memory_bandwidth_gb_s")
            or default_bandwidth_gb_s
        )
        max_buf = (
            caps.get("max_buffer_bytes")
            or caps.get("maxBufferBytes")
            or caps.get("buffer_bytes")
            or 0
        )
        backend = str(
            caps.get("backend")
            or caps.get("profile")
            or caps.get("executor")
            or "native"
        )
        device_name = str(caps.get("device_name") or caps.get("name") or name)
        return cls(
            memory_budget_bytes=max(0, int(budget)),
            bandwidth_gb_s=max(1.0, float(bw)),
            name=device_name,
            backend=backend,
            max_buffer_bytes=max(0, int(max_buf)),
            offload_bw_gb_s=max(
                1.0,
                float(caps.get("offload_bw_gb_s", DEFAULT_OFFLOAD_BW_GB_S)),
            ),
            prefer_ple_resident=bool(caps.get("prefer_ple_resident", True)),
        )


@dataclass(frozen=True)
class StageAssignment:
    """Planned layer slice, residency decisions, and decode estimate for one worker."""

    worker_index: int
    worker_name: str
    first: int
    last: int
    trunk_bytes: int
    moe_bytes: int
    moe_resident_layers: tuple[int, ...]
    moe_offloaded_layers: tuple[int, ...]
    ple_resident: bool
    kv_per_slot_bytes: int
    planned_slots: int
    estimated_gpu_bytes: int
    estimated_decode_ms: float
    fits_memory: bool


@dataclass(frozen=True)
class DistributedPlan:
    """Complete multi-worker placement plan produced by the distributed planner."""

    bounds: tuple[int, ...]
    stages: tuple[StageAssignment, ...]
    bottleneck_decode_ms: float
    pipeline_hop_ms: float
    estimated_tok_s: float
    fits_all: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bounds": list(self.bounds),
            "bottleneck_decode_ms": round(self.bottleneck_decode_ms, 3),
            "pipeline_hop_ms": round(self.pipeline_hop_ms, 3),
            "estimated_tok_s": round(self.estimated_tok_s, 2),
            "fits_all": self.fits_all,
            "stages": [
                {
                    "worker_index": s.worker_index,
                    "worker_name": s.worker_name,
                    "layers": [s.first, s.last],
                    "trunk_bytes": s.trunk_bytes,
                    "moe_bytes": s.moe_bytes,
                    "moe_resident_layers": list(s.moe_resident_layers),
                    "moe_offloaded_layers": list(s.moe_offloaded_layers),
                    "ple_resident": s.ple_resident,
                    "kv_per_slot_bytes": s.kv_per_slot_bytes,
                    "planned_slots": s.planned_slots,
                    "estimated_gpu_bytes": s.estimated_gpu_bytes,
                    "estimated_decode_ms": round(s.estimated_decode_ms, 3),
                    "fits_memory": s.fits_memory,
                }
                for s in self.stages
            ],
        }


def _tensor_nbytes(tensor: Mapping[str, Any]) -> int:
    if "nbytes" in tensor:
        return int(tensor["nbytes"])
    if "length" in tensor:
        return int(tensor["length"])
    return 0


def _kv_per_slot_for_layer(
    config: Mapping[str, Any], is_recurrent: bool, context: int, *, layer_idx: int = 0
) -> int:
    if is_recurrent:
        vh = int(config.get("vh", config.get("linear_v_heads", 32)))
        kh = int(config.get("kh", config.get("linear_k_heads", 16)))
        dh = int(config.get("dh", 128))
        kernel = int(config.get("kernel", 4))
        state_bytes = vh * dh * dh * 4
        conv_bytes = max(0, kernel - 1) * (2 * kh + vh) * dh * 4
        return state_bytes + conv_bytes
    kv_heads = int(config.get("kv_heads", config.get("attention_kv_heads", 4)))
    head_dim = int(config.get("head_dim", 256))
    if config.get("family") == "muse_glimmer":
        sliding = config.get("sliding") or []
        window = int(config.get("window", 2048))
        is_sliding = bool(sliding[layer_idx]) if layer_idx < len(sliding) else ((layer_idx % 4) != 3)
        eff_ctx = min(window, context) if is_sliding else context
        return eff_ctx * kv_heads * head_dim * 2 * 2  # FP16 K + V
    # Group-32 Q8_0 K + V (34 bytes per 32-element block) + QSA pooled keys.
    q8_head_bytes = math.ceil(head_dim / 32) * 34
    kv_bytes = context * kv_heads * q8_head_bytes * 2
    qsa_bytes = math.ceil(context / 4) * 128 * 4 if context > 2048 else 0
    return kv_bytes + qsa_bytes


def extract_gguf_profile(
    manifest: Mapping[str, Any],
    *,
    context: int | None = None,
    drafter_bytes: int = 0,
    all_experts_resident: bool = False,
) -> ModelProfile:
    """Extract a ModelProfile directly from a GGUF manifest (no bundle needed)."""
    config = manifest.get("config") or {}
    tensors = manifest.get("tensors") or {}
    num_layers = int(config["layers"])
    ctx = int(context if context is not None else config.get("context", 32768))
    hidden = int(config.get("hidden", 2048))
    top_k = int(config.get("top_k", 1))
    experts = int(config.get("experts", 1))
    recurrent_flags = list(config.get("recurrent") or [False] * num_layers)
    if len(recurrent_flags) < num_layers:
        recurrent_flags.extend([False] * (num_layers - len(recurrent_flags)))

    trunk_by_layer = [0] * num_layers
    moe_by_layer = [0] * num_layers
    embed_bytes = 0
    head_bytes = 0
    ple_bytes = 0
    detected_drafter = 0

    for name, meta in tensors.items():
        nbytes = _tensor_nbytes(meta)
        if name.startswith("blk."):
            dot = name.find(".", 4)
            if dot < 0:
                continue
            try:
                layer_idx = int(name[4:dot])
            except ValueError:
                continue
            suffix = name[dot + 1 :]
            if 0 <= layer_idx < num_layers:
                if suffix in ROUTED_EXPERT_SUFFIXES:
                    moe_by_layer[layer_idx] += nbytes
                else:
                    trunk_by_layer[layer_idx] += nbytes
            elif layer_idx >= num_layers:
                # Extra blocks beyond trunk_layers belong to MTP / nextn drafter.
                detected_drafter += nbytes
        elif name.startswith("model.language_model.layers."):
            rest = name[len("model.language_model.layers."):]
            dot = rest.find(".")
            if dot > 0:
                try:
                    layer_idx = int(rest[:dot])
                except ValueError:
                    layer_idx = -1
                if 0 <= layer_idx < num_layers:
                    trunk_by_layer[layer_idx] += nbytes
        elif name == "token_embd.weight" or name.startswith("model.language_model.embed_tokens."):
            embed_bytes += nbytes
        elif (
            name in ("output.weight", "output_norm.weight", "model.language_model.norm.weight")
            or name.startswith("lm_head.")
        ):
            head_bytes += nbytes
        elif name == "per_layer_token_embd.weight":
            ple_bytes += nbytes

    vocab = int(config.get("vocab", 0))
    emb = tensors.get("token_embd.weight") or tensors.get("model.language_model.embed_tokens.weight")
    if emb and emb.get("shape"):
        vocab = int(emb["shape"][0])

    family = str(
        config.get("family")
        or ("qwen4" if ple_bytes > 0 or experts > 1 else "dense")
    )
    if family == "inkling2":
        if "token_embd_norm.weight" in tensors:
            embed_bytes += _tensor_nbytes(tensors["token_embd_norm.weight"])
        if "output_res_query.weight" in tensors:
            head_bytes += _tensor_nbytes(tensors["output_res_query.weight"])
        if "output.weight" not in tensors and "token_embd.weight" in tensors:
            head_bytes += _tensor_nbytes(tensors["token_embd.weight"])

    active_frac = (
        min(1.0, float(top_k) / float(experts))
        if experts > 1 and top_k >= 1
        else 1.0
    )
    layers = []
    for i in range(num_layers):
        is_rec = bool(recurrent_flags[i])
        kind = "recurrent" if is_rec else ("full" if experts > 1 else "dense")
        t_bytes = trunk_by_layer[i]
        m_bytes = moe_by_layer[i]
        active = t_bytes + int(round(m_bytes * active_frac))
        if all_experts_resident and experts > 1:
            t_bytes += m_bytes
            m_bytes = 0
        if family == "inkling2":
            # Native Inkling uses one FP16 key/value pair per layer visit.
            kv_base = 4 * int(config["head_dim"]) * int(config["kv_heads"]) * ctx
            loop_start = int(config.get("loop_start", 0))
            loop_end = int(config.get("loop_end", 0))
            passes = int(config.get("passes", 1))
            kv_bytes = kv_base * (passes if loop_start <= i < loop_end else 1)
        else:
            kv_bytes = _kv_per_slot_for_layer(config, is_rec, ctx, layer_idx=i)
        layers.append(
            LayerProfile(
                index=i,
                kind=kind,
                trunk_bytes=t_bytes,
                moe_bytes=m_bytes,
                kv_per_slot_bytes=kv_bytes,
                active_weight_bytes=active,
            )
        )

    return ModelProfile(
        family=family,
        layers=tuple(layers),
        embed_bytes=embed_bytes,
        head_bytes=head_bytes,
        ple_bytes=ple_bytes,
        drafter_bytes=max(int(drafter_bytes), detected_drafter),
        context=ctx,
        vocab=vocab,
        hidden=hidden,
        top_k=top_k,
        experts=experts,
    )


def usable_memory(budget, headroom_ratio=0.12, headroom_bytes=256 * MIB):
    """Memory left for resident weights and state after planner reserves."""
    return max(0, int(budget * (1.0 - headroom_ratio)) - headroom_bytes)


def evaluate_stage(
    profile: ModelProfile,
    worker: WorkerProfile,
    worker_index: int,
    first: int,
    last: int,
    *,
    requested_slots: int = 1,
    headroom_ratio: float = 0.12,
    headroom_bytes: int = 256 * MIB,
    drafter_on_last: bool = True,
) -> StageAssignment:
    """Evaluate memory residency and decode latency for worker owning [first, last)."""
    if not 0 <= first < last <= profile.num_layers:
        raise ValueError(f"Invalid layer range [{first}, {last})")

    slice_layers = profile.layers[first:last]
    trunk_bytes = sum(layer.trunk_bytes for layer in slice_layers)
    if first == 0:
        trunk_bytes += profile.embed_bytes
    if last == profile.num_layers:
        trunk_bytes += profile.head_bytes

    drafter = (
        profile.drafter_bytes
        if (drafter_on_last and last == profile.num_layers)
        else 0
    )
    kv_per_slot = sum(layer.kv_per_slot_bytes for layer in slice_layers)

    usable = usable_memory(worker.memory_budget_bytes, headroom_ratio, headroom_bytes)
    mandatory = trunk_bytes + drafter + kv_per_slot
    fits_memory = mandatory <= usable
    remaining = max(0, usable - mandatory)

    # Priority 1: Routed MoE experts (contiguous suffix preferred for CPU offload).
    moe_resident: list[int] = []
    moe_offloaded: list[int] = []
    moe_resident_bytes = 0
    for layer in reversed(slice_layers):
        if layer.moe_bytes == 0:
            continue
        if layer.moe_bytes <= remaining:
            moe_resident.append(layer.index)
            moe_resident_bytes += layer.moe_bytes
            remaining -= layer.moe_bytes
        else:
            moe_offloaded.append(layer.index)
    moe_resident.sort()
    moe_offloaded.sort()
    moe_resident_set = set(moe_resident)

    # Priority 2: PLE table residency on stage 0 (if present and fits).
    ple_resident = False
    ple_gpu_bytes = 0
    if first == 0 and profile.ple_bytes > 0:
        if worker.prefer_ple_resident and profile.ple_bytes <= remaining:
            ple_resident = True
            ple_gpu_bytes = profile.ple_bytes
            remaining -= profile.ple_bytes

    # Priority 3: Extra concurrent KV slots from remaining headroom.
    extra_slots = (
        min(requested_slots - 1, remaining // kv_per_slot)
        if kv_per_slot > 0 and requested_slots > 1
        else 0
    )
    planned_slots = 1 + max(0, int(extra_slots))
    total_gpu_bytes = (
        trunk_bytes
        + drafter
        + moe_resident_bytes
        + ple_gpu_bytes
        + kv_per_slot * planned_slots
    )

    # Decode latency estimate: bandwidth-bound active reads + offload penalty.
    active_frac = (
        min(1.0, float(profile.top_k) / float(profile.experts))
        if profile.experts > 1 and profile.top_k >= 1
        else 1.0
    )
    gpu_read_bytes = trunk_bytes
    offload_read_bytes = 0
    for layer in slice_layers:
        active_moe = int(round(layer.moe_bytes * active_frac))
        if layer.index in moe_resident_set:
            gpu_read_bytes += active_moe
        else:
            offload_read_bytes += active_moe

    # GB/s -> bytes/ms is * 1e6.
    gpu_ms = gpu_read_bytes / (worker.bandwidth_gb_s * 1e6)
    offload_ms = (
        offload_read_bytes / (worker.offload_bw_gb_s * 1e6)
        if offload_read_bytes > 0
        else 0.0
    )
    ple_ms = (
        DEFAULT_PLE_DISK_MS
        if (first == 0 and profile.ple_bytes > 0 and not ple_resident)
        else 0.0
    )
    dispatch_ms = len(slice_layers) * DEFAULT_DISPATCH_MS
    decode_ms = gpu_ms + offload_ms + ple_ms + dispatch_ms

    return StageAssignment(
        worker_index=worker_index,
        worker_name=worker.name or f"worker-{worker_index}",
        first=first,
        last=last,
        trunk_bytes=trunk_bytes,
        moe_bytes=sum(layer.moe_bytes for layer in slice_layers),
        moe_resident_layers=tuple(moe_resident),
        moe_offloaded_layers=tuple(moe_offloaded),
        ple_resident=ple_resident,
        kv_per_slot_bytes=kv_per_slot,
        planned_slots=planned_slots,
        estimated_gpu_bytes=total_gpu_bytes,
        estimated_decode_ms=decode_ms,
        fits_memory=fits_memory,
    )


def plan_distributed_stages(
    profile: ModelProfile,
    workers: Sequence[WorkerProfile],
    *,
    requested_slots: int = 1,
    headroom_ratio: float = 0.12,
    headroom_bytes: int = 256 * MIB,
    drafter_on_last: bool = True,
    stage_hop_ms: float = DEFAULT_STAGE_HOP_MS,
    serial_decode: bool | None = None,
) -> DistributedPlan:
    """Compute optimal heterogeneous contiguous layer splits via exact DP.

    When ``serial_decode`` is True (default for ``requested_slots == 1``),
    minimizes single-stream autoregressive step time (weighted with pipelined
    prefill balance) while respecting each worker's safe memory headroom. When
    False (``requested_slots > 1``), minimizes bottleneck stage decode time.
    """
    use_serial = (requested_slots <= 1) if serial_decode is None else bool(serial_decode)
    n_workers = len(workers)
    n_layers = profile.num_layers
    if n_workers < 1:
        raise ValueError("Require at least one worker")
    if n_workers > n_layers:
        raise ValueError(
            f"More workers ({n_workers}) than model layers ({n_layers})"
        )

    if n_workers == 1:
        stage = evaluate_stage(
            profile,
            workers[0],
            0,
            0,
            n_layers,
            requested_slots=requested_slots,
            headroom_ratio=headroom_ratio,
            headroom_bytes=headroom_bytes,
            drafter_on_last=drafter_on_last,
        )
        tok_s = 1000.0 / max(stage.estimated_decode_ms, 1e-3)
        return DistributedPlan(
            bounds=(0, n_layers),
            stages=(stage,),
            bottleneck_decode_ms=stage.estimated_decode_ms,
            pipeline_hop_ms=0.0,
            estimated_tok_s=tok_s,
            fits_all=stage.fits_memory,
        )

    # DP state: dp[w][end] = ((fail, primary, secondary), bottleneck, total, stages_tuple)
    dp: list[
        dict[int, tuple[tuple[int, float, float], float, float, tuple[StageAssignment, ...]]]
    ] = [{} for _ in range(n_workers)]

    def _score(fail: int, bottleneck: float, total: float) -> tuple[int, float, float]:
        if use_serial:
            # 85% serial decode step latency + 15% pipelined prefill balance
            primary = 0.85 * total + 0.15 * n_workers * bottleneck
            return (fail, primary, bottleneck)
        return (fail, bottleneck, total)

    # Base case: worker 0 owns [0, end)
    max_first_end = n_layers - (n_workers - 1)
    for end in range(1, max_first_end + 1):
        st = evaluate_stage(
            profile,
            workers[0],
            0,
            0,
            end,
            requested_slots=requested_slots,
            headroom_ratio=headroom_ratio,
            headroom_bytes=headroom_bytes,
            drafter_on_last=drafter_on_last,
        )
        fail = 0 if st.fits_memory else 1
        ms = st.estimated_decode_ms
        dp[0][end] = (_score(fail, ms, ms), ms, ms, (st,))

    # Transitions: worker w owns [start, end)
    for w in range(1, n_workers):
        min_end = w + 1
        max_end = n_layers - (n_workers - 1 - w)
        ends = [n_layers] if w == n_workers - 1 else range(min_end, max_end + 1)
        for end in ends:
            best = None
            for start, (prev_sc, prev_bn, prev_tot, prev_stages) in dp[w - 1].items():
                if start >= end:
                    continue
                st = evaluate_stage(
                    profile,
                    workers[w],
                    w,
                    start,
                    end,
                    requested_slots=requested_slots,
                    headroom_ratio=headroom_ratio,
                    headroom_bytes=headroom_bytes,
                    drafter_on_last=drafter_on_last,
                )
                fail = prev_sc[0] + (0 if st.fits_memory else 1)
                bottleneck = max(prev_bn, st.estimated_decode_ms)
                total = prev_tot + st.estimated_decode_ms
                cand = (_score(fail, bottleneck, total), bottleneck, total, prev_stages + (st,))
                if best is None or cand[0] < best[0]:
                    best = cand
            if best is not None:
                dp[w][end] = best

    best_sc, best_bn, _, stages = dp[n_workers - 1][n_layers]
    bounds = tuple([0] + [s.last for s in stages])
    hop_ms = (n_workers - 1) * stage_hop_ms
    # Single-stream autoregressive decode is sum of stage latencies + hops.
    total_step_ms = sum(s.estimated_decode_ms for s in stages) + hop_ms
    tok_s = 1000.0 / max(total_step_ms, 1e-3)
    return DistributedPlan(
        bounds=bounds,
        stages=stages,
        bottleneck_decode_ms=best_bn,
        pipeline_hop_ms=hop_ms,
        estimated_tok_s=tok_s,
        fits_all=(best_sc[0] == 0),
        metadata={
            "family": profile.family,
            "context": profile.context,
            "requested_slots": requested_slots,
            "serial_decode": use_serial,
            "total_step_ms": round(total_step_ms, 3),
        },
    )


VISION_PLACEMENTS = ("auto", "coordinator", "stage0", "worker")


@dataclass(frozen=True)
class VisionPlacementPlan:
    """Placement decision for a multimodal vision encoder (`mmproj-*.gguf`)."""

    placement: str  # "none" | "coordinator" | "stage0" | "worker"
    mmproj_bytes: int
    worker_index: int | None
    backend: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "placement": self.placement,
            "mmproj_bytes": self.mmproj_bytes,
            "worker_index": self.worker_index,
            "backend": self.backend,
            "reason": self.reason,
        }


def plan_vision_placement(
    mmproj_bytes: int,
    workers: Sequence[WorkerProfile],
    *,
    preference: str = "auto",
    stage0_used_bytes: int = 0,
    spare_workers: Sequence[WorkerProfile] = (),
    headroom_bytes: int = 512 * MIB,
) -> VisionPlacementPlan:
    """Choose where to run the vision encoder: co-located on Stage 0, on a dedicated
    vision contributor, or locally on the coordinator.

    Rules for ``preference="auto"``:
      1. If Stage 0 is a native Metal/Vulkan worker with ``mmproj_bytes + headroom_bytes``
         of free memory, co-locate on ``stage0`` (fastest, zero extra hop).
      2. Else if a dedicated spare worker fits ``mmproj_bytes + headroom_bytes``, assign
         ``worker`` (keeps Stage 0 VRAM free for tight 27B/35B splits).
      3. Else run on ``coordinator`` (universal CPU/NumPy fallback).
    """
    if preference not in VISION_PLACEMENTS:
        raise ValueError(
            f"Unsupported vision placement {preference!r}; expected one of {VISION_PLACEMENTS}"
        )
    if mmproj_bytes <= 0:
        return VisionPlacementPlan("none", 0, None, "none", "no mmproj vision weights")

    need = int(mmproj_bytes) + int(headroom_bytes)
    stage0 = workers[0] if workers else None
    stage0_free = (
        max(0, stage0.memory_budget_bytes - int(stage0_used_bytes))
        if stage0 is not None
        else 0
    )
    stage0_native = stage0 is not None and stage0.backend in ("metal", "vulkan")

    if preference == "coordinator":
        return VisionPlacementPlan(
            "coordinator", int(mmproj_bytes), None, "cpu", "explicit --vision-placement coordinator"
        )

    if preference == "stage0":
        if not stage0_native:
            raise ValueError("vision placement 'stage0' requires a native Metal or Vulkan Stage 0 worker")
        if stage0_free < int(mmproj_bytes):
            raise ValueError(
                f"Stage 0 has {stage0_free // MIB} MiB free, need {mmproj_bytes // MIB} MiB for mmproj"
            )
        return VisionPlacementPlan(
            "stage0",
            int(mmproj_bytes),
            0,
            stage0.backend,
            f"explicit co-location on Stage 0 ({stage0.name or stage0.backend})",
        )

    if preference == "worker":
        candidates = list(spare_workers) if spare_workers else list(workers)
        for idx, w in enumerate(candidates):
            if w.backend in ("metal", "vulkan", "webgpu") and w.memory_budget_bytes >= need:
                return VisionPlacementPlan(
                    "worker",
                    int(mmproj_bytes),
                    idx,
                    w.backend,
                    f"explicit dedicated vision worker {idx} ({w.name or w.backend})",
                )
        raise ValueError("No eligible worker with enough memory for dedicated vision stage")

    # preference == "auto"
    if stage0_native and stage0_free >= need:
        return VisionPlacementPlan(
            "stage0",
            int(mmproj_bytes),
            0,
            stage0.backend,
            f"co-located on native Stage 0 ({stage0_free // MIB} MiB free >= {need // MIB} MiB)",
        )
    for idx, w in enumerate(spare_workers):
        if w.backend in ("metal", "vulkan", "webgpu") and w.memory_budget_bytes >= need:
            return VisionPlacementPlan(
                "worker",
                int(mmproj_bytes),
                idx,
                w.backend,
                f"offloaded to dedicated vision worker {idx} ({w.name or w.backend})",
            )
    return VisionPlacementPlan(
        "coordinator",
        int(mmproj_bytes),
        None,
        "cpu",
        "fallback to coordinator CPU vision encoder (Stage 0 tight or non-native)",
    )


STAGE_ROLES = ("vision", "audio", "drafter", "llm")


@dataclass(frozen=True)
class StageEdge:
    """Typed data-flow edge between two nodes in a heterogeneous ExecutionDAG."""

    src: str
    dst: str
    tensor_kind: str  # "vision_embeddings" | "audio_embeddings" | "draft_tokens" | "activations"
    payload_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "src": self.src,
            "dst": self.dst,
            "tensorKind": self.tensor_kind,
            "payloadBytes": int(self.payload_bytes),
        }


@dataclass(frozen=True)
class StageNode:
    """One executable stage assigned to a worker (or coordinator) in an ExecutionDAG."""

    node_id: str
    role: str  # "vision" | "audio" | "drafter" | "llm"
    worker_index: int | None
    worker_name: str
    backend: str
    layers: tuple[int, int] | None = None
    estimated_gpu_bytes: int = 0
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodeId": self.node_id,
            "role": self.role,
            "workerIndex": self.worker_index,
            "workerName": self.worker_name,
            "backend": self.backend,
            "layers": list(self.layers) if self.layers is not None else None,
            "estimatedGpuBytes": int(self.estimated_gpu_bytes),
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
        }


@dataclass(frozen=True)
class ExecutionDAG:
    """Heterogeneous multi-role execution graph spanning vision, audio, drafter, and LLM stages."""

    model_name: str
    nodes: tuple[StageNode, ...]
    edges: tuple[StageEdge, ...]
    llm_plan: DistributedPlan
    vision_plan: VisionPlacementPlan | None = None
    notes: tuple[str, ...] = ()

    def node_map(self) -> dict[str, StageNode]:
        return {n.node_id: n for n in self.nodes}

    def topological_order(self) -> list[StageNode]:
        """Return a deterministic topological ordering of all nodes; raises ValueError on cycle."""
        by_id = self.node_map()
        indeg: dict[str, int] = {n.node_id: 0 for n in self.nodes}
        adj: dict[str, list[str]] = {n.node_id: [] for n in self.nodes}
        for e in self.edges:
            if e.src not in by_id or e.dst not in by_id:
                raise ValueError(f"DAG edge references unknown node: {e.src!r} -> {e.dst!r}")
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1
        order: list[StageNode] = []
        ready = [n.node_id for n in self.nodes if indeg[n.node_id] == 0]
        while ready:
            nid = ready.pop(0)
            order.append(by_id[nid])
            for nxt in adj[nid]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)
        if len(order) != len(self.nodes):
            raise ValueError("ExecutionDAG contains a cycle")
        return order

    def parallel_waves(self) -> list[list[StageNode]]:
        """Group independent nodes into concurrent execution waves (e.g. vision + audio before llm-0)."""
        by_id = self.node_map()
        indeg: dict[str, int] = {n.node_id: 0 for n in self.nodes}
        adj: dict[str, list[str]] = {n.node_id: [] for n in self.nodes}
        for e in self.edges:
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1
        waves: list[list[StageNode]] = []
        frontier = [n.node_id for n in self.nodes if indeg[n.node_id] == 0]
        visited = 0
        while frontier:
            waves.append([by_id[nid] for nid in frontier])
            visited += len(frontier)
            next_frontier: list[str] = []
            for nid in frontier:
                for nxt in adj[nid]:
                    indeg[nxt] -= 1
                    if indeg[nxt] == 0:
                        next_frontier.append(nxt)
            frontier = next_frontier
        if visited != len(self.nodes):
            raise ValueError("ExecutionDAG contains a cycle")
        return waves

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "waves": [[n.node_id for n in w] for w in self.parallel_waves()],
            "llmPlan": self.llm_plan.to_dict(),
            "visionPlan": self.vision_plan.to_dict() if self.vision_plan else None,
            "notes": list(self.notes),
        }


def plan_execution_dag(
    profile: ModelProfile,
    workers: Sequence[WorkerProfile],
    *,
    requested_slots: int = 1,
    vision_bytes: int = 0,
    vision_preference: str = "auto",
    audio_bytes: int = 0,
    drafter_bytes: int = 0,
    spare_workers: Sequence[WorkerProfile] = (),
) -> ExecutionDAG:
    """Plan a heterogeneous multi-role ExecutionDAG across LLM, vision, audio, and drafter nodes."""
    llm_plan = plan_distributed_stages(profile, workers, requested_slots=requested_slots)
    nodes: list[StageNode] = []
    edges: list[StageEdge] = []
    notes: list[str] = list(getattr(llm_plan, "notes", ()))

    stage0_used = llm_plan.stages[0].estimated_gpu_bytes if llm_plan.stages else 0
    vision_plan: VisionPlacementPlan | None = None
    stage0_inputs: list[str] = []

    if vision_bytes > 0:
        vision_plan = plan_vision_placement(
            vision_bytes,
            workers,
            preference=vision_preference,
            stage0_used_bytes=stage0_used,
            spare_workers=spare_workers,
        )
        if vision_plan.placement == "worker" and vision_plan.worker_index is not None:
            pool = list(spare_workers) if spare_workers else list(workers)
            vw = pool[vision_plan.worker_index]
            v_worker_idx = (len(workers) + vision_plan.worker_index) if spare_workers else vision_plan.worker_index
            v_name = vw.name or f"vision-{vision_plan.worker_index}"
        elif vision_plan.placement == "stage0":
            v_worker_idx = 0
            v_name = workers[0].name or "stage0"
        else:
            v_worker_idx = None
            v_name = "coordinator"
        nodes.append(
            StageNode(
                node_id="vision-0",
                role="vision",
                worker_index=v_worker_idx,
                worker_name=v_name,
                backend=vision_plan.backend,
                estimated_gpu_bytes=vision_bytes if vision_plan.backend != "cpu" else 0,
                inputs=("vision_patches",),
                outputs=("llm-0",),
            )
        )
        edges.append(StageEdge("vision-0", "llm-0", "vision_embeddings", profile.hidden * 4))
        stage0_inputs.append("vision-0")
        notes.append(f"vision-0: {vision_plan.reason}")

    if audio_bytes > 0:
        # Place audio encoder on a spare native worker if available, else co-locate or coordinator.
        a_worker_idx: int | None = None
        a_name = "coordinator"
        a_backend = "cpu"
        for idx, sw in enumerate(spare_workers):
            if sw.backend in ("metal", "vulkan") and sw.memory_budget_bytes >= audio_bytes + 256 * MIB:
                a_worker_idx = len(workers) + idx
                a_name = sw.name or f"spare-{idx}"
                a_backend = sw.backend
                break
        nodes.append(
            StageNode(
                node_id="audio-0",
                role="audio",
                worker_index=a_worker_idx,
                worker_name=a_name,
                backend=a_backend,
                estimated_gpu_bytes=audio_bytes if a_backend != "cpu" else 0,
                inputs=("audio_frames",),
                outputs=("llm-0",),
            )
        )
        edges.append(StageEdge("audio-0", "llm-0", "audio_embeddings", profile.hidden * 4))
        stage0_inputs.append("audio-0")
        notes.append(f"audio-0: placed on {a_name} ({a_backend})")

    if drafter_bytes > 0:
        # Prefer a spare native worker (e.g. M1 drafting for M5/680M), else co-locate on Stage 0.
        d_worker_idx: int | None = 0 if workers else None
        d_name = (workers[0].name or "stage0") if workers else "coordinator"
        d_backend = workers[0].backend if workers else "cpu"
        for idx, sw in enumerate(spare_workers):
            if sw.backend in ("metal", "vulkan") and sw.memory_budget_bytes >= drafter_bytes + 256 * MIB:
                d_worker_idx = len(workers) + idx
                d_name = sw.name or f"drafter-{idx}"
                d_backend = sw.backend
                break
        nodes.append(
            StageNode(
                node_id="drafter-0",
                role="drafter",
                worker_index=d_worker_idx,
                worker_name=d_name,
                backend=d_backend,
                estimated_gpu_bytes=drafter_bytes if d_backend != "cpu" else 0,
                inputs=("tokens",),
                outputs=("llm-0",),
            )
        )
        edges.append(StageEdge("drafter-0", "llm-0", "draft_tokens", 32))
        stage0_inputs.append("drafter-0")
        notes.append(f"drafter-0: placed on {d_name} ({d_backend})")

    n_llm = len(llm_plan.stages)
    for i, st in enumerate(llm_plan.stages):
        nid = f"llm-{i}"
        ins = tuple(stage0_inputs) if i == 0 else (f"llm-{i - 1}",)
        outs = (f"llm-{i + 1}",) if i + 1 < n_llm else ("logits",)
        nodes.append(
            StageNode(
                node_id=nid,
                role="llm",
                worker_index=st.worker_index,
                worker_name=st.worker_name or f"worker-{st.worker_index}",
                backend=workers[st.worker_index].backend if st.worker_index < len(workers) else "metal",
                layers=(st.first, st.last),
                estimated_gpu_bytes=st.estimated_gpu_bytes,
                inputs=ins,
                outputs=outs,
            )
        )
        if i > 0:
            hc = 4 if profile.family == "qwen4" else 1
            edges.append(StageEdge(f"llm-{i - 1}", nid, "activations", profile.hidden * hc * 4))

    dag = ExecutionDAG(
        model_name=profile.family,
        nodes=tuple(nodes),
        edges=tuple(edges),
        llm_plan=llm_plan,
        vision_plan=vision_plan,
        notes=tuple(notes),
    )
    # Validate acyclicity immediately
    dag.topological_order()
    return dag
