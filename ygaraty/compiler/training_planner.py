"""Alpa-style hierarchical auto-parallelism training planner + Hybrid Islands.

Extends Ygaraty's exact-DP inference planner (gguf_planner.py) to training:
1. Level 1 (Intra-op): searches (TP, DP, ZeRO-0/1/2) per sub-mesh minimizing
   compute + collective communication subject to per-GPU training VRAM.
2. Level 2 (Inter-op): exact Dynamic Programming partitioning Transformer
   layers into contiguous 1F1B pipeline stages across heterogeneous sub-meshes.
3. Level 3 (Hybrid Islands / DO-12 & DO-13): wraps Alpa-planned islands in
   DiLoCo outer averaging (blocking or eager/overlapped) across WAN links.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from ygaraty.compiler.gguf_planner import ModelProfile, WorkerProfile

GIB = 1024**3
MIB = 1024**2


@dataclass(frozen=True)
class TrainingModelSpec:
    """Hardware-independent Transformer training cost and memory profile."""

    name: str
    num_layers: int
    hidden: int
    ffn_hidden: int
    heads: int
    vocab: int
    seq_len: int
    global_batch: int
    kv_heads: int | None = None
    mixed_precision: bool = True
    optimizer: str = "adam"  # "adam" or "muon"

    @property
    def act_bytes(self) -> int:
        return 2 if self.mixed_precision else 4

    @property
    def layer_params(self) -> int:
        kvh = self.kv_heads or self.heads
        head_dim = self.hidden // self.heads
        # Q, K, V, O + SwiGLU/MLP (gate, up, down) + 2 norms
        attn = self.hidden * self.hidden * 2 + 2 * self.hidden * (kvh * head_dim)
        ffn = 3 * self.hidden * self.ffn_hidden
        norms = 2 * self.hidden
        return attn + ffn + norms

    @property
    def embed_params(self) -> int:
        return self.vocab * self.hidden

    @property
    def total_params(self) -> int:
        # Tied embeddings/head
        return self.num_layers * self.layer_params + self.embed_params

    def layer_forward_flops(self, microbatch: int) -> float:
        tokens = microbatch * self.seq_len
        # 2 * params * tokens for linear projections + 4 * seq * hidden * tokens for attention
        return float(
            2 * self.layer_params * tokens
            + 4 * self.seq_len * self.hidden * tokens
        )

    def embed_head_forward_flops(self, microbatch: int) -> float:
        tokens = microbatch * self.seq_len
        return float(2 * self.embed_params * tokens)

    def state_bytes_per_param(self) -> tuple[float, float, float]:
        """Returns (weight_bytes, grad_bytes, optimizer_bytes) per parameter."""
        # FP32 master weights + optional FP16/BF16 working copy
        w_bytes = 6.0 if self.mixed_precision else 4.0
        g_bytes = 2.0 if self.mixed_precision else 4.0
        # Adam keeps FP32 m + v (8 B); Muon keeps FP32 m only (4 B) on matrix params
        opt_bytes = 4.0 if self.optimizer == "muon" else 8.0
        return w_bytes, g_bytes, opt_bytes

    def layer_activation_bytes(
        self, microbatch: int, *, checkpointing: bool
    ) -> int:
        tokens = microbatch * self.seq_len
        if checkpointing:
            # Store only layer boundary inputs; recompute internals during backward.
            return 2 * tokens * self.hidden * self.act_bytes
        # Standard Transformer saved activations (attn QKV/scores + FFN intermediates).
        return int(
            tokens
            * (10 * self.hidden + 2 * self.ffn_hidden + 2 * self.heads * self.seq_len)
            * self.act_bytes
        )


@dataclass(frozen=True)
class DeviceMesh:
    """One fast local node/sub-mesh eligible for intra-op TP/DP/ZeRO."""

    name: str
    num_devices: int
    vram_bytes: int
    tflops: float  # effective sustained TFLOP/s per device
    intra_bw_gb_s: float = 16.0  # PCIe4 ~16 GB/s, NVLink ~300 GB/s, Thunderbolt ~4 GB/s
    intra_rtt_ms: float = 0.05


@dataclass(frozen=True)
class IntraOpChoice:
    tp: int
    dp: int
    zero_stage: int
    checkpointing: bool
    microbatch_time_s: float
    dp_sync_time_s: float
    peak_vram_bytes: int


@dataclass(frozen=True)
class StageAssignment:
    stage_id: int
    mesh_name: str
    first_layer: int
    last_layer: int
    intra: IntraOpChoice
    in_flight_microbatches: int


@dataclass(frozen=True)
class AlpaIslandPlan:
    stages: tuple[StageAssignment, ...]
    num_microbatches: int
    microbatch_size: int
    step_time_s: float
    bubble_fraction: float
    inter_stage_comm_s: float
    peak_vram_bytes: int
    tokens_per_sec: float


@dataclass(frozen=True)
class HybridIslandPlan:
    strategy: str  # "single_alpa_pool" | "hybrid_diloco_blocking" | "hybrid_diloco_eager"
    num_islands: int
    local_steps_h: int
    island_plan: AlpaIslandPlan
    outer_sync_s: float
    effective_step_time_s: float
    tokens_per_sec: float
    comm_efficiency: float


def _ring_time_s(
    payload_bytes: float, ranks: int, bw_gb_s: float, rtt_ms: float, *, is_all_reduce: bool
) -> float:
    if ranks <= 1 or payload_bytes <= 0:
        return 0.0
    factor = (2.0 if is_all_reduce else 1.0) * (ranks - 1) / ranks
    bw_bytes_s = max(bw_gb_s, 1e-6) * 1e9
    latency_s = (ranks - 1) * (rtt_ms / 1000.0)
    return (payload_bytes * factor) / bw_bytes_s + latency_s


def plan_intra_op(
    model: TrainingModelSpec,
    mesh: DeviceMesh,
    *,
    first_layer: int,
    last_layer: int,
    microbatch: int,
    in_flight_mb: int,
    checkpointing: bool,
    vram_headroom: float = 0.90,
) -> IntraOpChoice | None:
    """Alpa Level-1 pass: choose optimal (TP, DP, ZeRO) for one stage on one mesh."""
    num_layers = last_layer - first_layer
    if num_layers <= 0:
        return None
    has_embed = first_layer == 0
    has_head = last_layer == model.num_layers
    params = num_layers * model.layer_params + (
        model.embed_params if (has_embed or has_head) else 0
    )
    w_b, g_b, opt_b = model.state_bytes_per_param()
    max_vram = int(mesh.vram_bytes * vram_headroom)

    best: IntraOpChoice | None = None
    for tp in range(1, mesh.num_devices + 1):
        if mesh.num_devices % tp != 0:
            continue
        if model.heads % tp != 0 or model.hidden % tp != 0:
            continue
        dp = mesh.num_devices // tp
        if microbatch % dp != 0 and dp > 1:
            continue
        local_mb = max(1, microbatch // dp)

        for zero_stage in (0, 1, 2):
            if dp == 1 and zero_stage > 0:
                continue
            w_mem = (params * w_b) / tp
            g_mem = (params * g_b) / (tp * (dp if zero_stage >= 2 else 1))
            opt_mem = (params * opt_b) / (tp * (dp if zero_stage >= 1 else 1))
            act_per_mb = (
                num_layers
                * model.layer_activation_bytes(local_mb, checkpointing=checkpointing)
                / tp
            )
            peak_vram = int(w_mem + g_mem + opt_mem + in_flight_mb * act_per_mb)
            if peak_vram > max_vram:
                continue

            # Compute time: forward (1x) + backward (2x, or 3x with recompute)
            bwd_mult = 3.0 if checkpointing else 2.0
            fwd_flops = num_layers * model.layer_forward_flops(local_mb)
            if has_head:
                fwd_flops += model.embed_head_forward_flops(local_mb)
            total_flops_per_dev = (1.0 + bwd_mult) * fwd_flops / tp
            compute_s = total_flops_per_dev / (mesh.tflops * 1e12)

            # Megatron TP: 2 AllReduces/layer in fwd + 2 in bwd (each mb*seq*hidden*act_bytes)
            tp_payload = local_mb * model.seq_len * model.hidden * model.act_bytes
            tp_comm_s = (
                4
                * num_layers
                * _ring_time_s(
                    tp_payload,
                    tp,
                    mesh.intra_bw_gb_s,
                    mesh.intra_rtt_ms,
                    is_all_reduce=True,
                )
            )
            mb_time_s = compute_s + tp_comm_s

            # DP gradient/param sync once per global step across dp ranks
            dp_payload = (params * g_b) / tp
            dp_sync_s = _ring_time_s(
                dp_payload,
                dp,
                mesh.intra_bw_gb_s,
                mesh.intra_rtt_ms,
                is_all_reduce=True,
            )

            cand = IntraOpChoice(
                tp=tp,
                dp=dp,
                zero_stage=zero_stage,
                checkpointing=checkpointing,
                microbatch_time_s=mb_time_s,
                dp_sync_time_s=dp_sync_s,
                peak_vram_bytes=peak_vram,
            )
            if best is None or (
                cand.microbatch_time_s + cand.dp_sync_time_s * 0.1
                < best.microbatch_time_s + best.dp_sync_time_s * 0.1
            ):
                best = cand
    return best


def plan_inter_op_dp(
    model: TrainingModelSpec,
    meshes: Sequence[DeviceMesh],
    *,
    inter_stage_bw_gb_s: float = 1.25,  # 10 Gbps LAN default
    inter_stage_rtt_ms: float = 0.5,
    microbatch_candidates: Sequence[int] = (1, 2, 4, 8, 16),
) -> AlpaIslandPlan | None:
    """Alpa Level-2 pass: exact DP partitioning layers into 1F1B stages across meshes."""
    num_stages = len(meshes)
    if num_stages < 1 or num_stages > model.num_layers:
        return None

    best_plan: AlpaIslandPlan | None = None

    for ckpt in (False, True):
        for mb_size in microbatch_candidates:
            if mb_size > model.global_batch or model.global_batch % mb_size != 0:
                continue
            num_mb = model.global_batch // mb_size

            # Precompute intra-op choice for every (stage s, interval [i, j)).
            # In 1F1B, stage s holds at most min(num_mb, num_stages - s) in-flight microbatches.
            dp_cost = [
                [math.inf] * (model.num_layers + 1) for _ in range(num_stages + 1)
            ]
            dp_back: list[list[tuple[int, IntraOpChoice] | None]] = [
                [None] * (model.num_layers + 1) for _ in range(num_stages + 1)
            ]
            dp_cost[0][0] = 0.0

            # Activation P2P transfer per microbatch (fwd + bwd) between adjacent stages
            hop_bytes = mb_size * model.seq_len * model.hidden * model.act_bytes
            hop_s = (
                2.0 * (hop_bytes / (max(inter_stage_bw_gb_s, 1e-6) * 1e9) + inter_stage_rtt_ms / 1000.0)
                if num_stages > 1
                else 0.0
            )

            for s in range(num_stages):
                in_flight = min(num_mb, num_stages - s)
                min_i = s
                max_i = model.num_layers - (num_stages - s)
                for i in range(min_i, max_i + 1):
                    if not math.isfinite(dp_cost[s][i]):
                        continue
                    min_j = i + 1
                    max_j = model.num_layers - (num_stages - 1 - s)
                    for j in range(min_j, max_j + 1):
                        if s == num_stages - 1 and j != model.num_layers:
                            continue
                        choice = plan_intra_op(
                            model,
                            meshes[s],
                            first_layer=i,
                            last_layer=j,
                            microbatch=mb_size,
                            in_flight_mb=in_flight,
                            checkpointing=ckpt,
                        )
                        if choice is None:
                            continue
                        # Pipeline bottleneck is max stage time across stages!
                        stage_t = choice.microbatch_time_s + (hop_s if s < num_stages - 1 else 0.0)
                        bottleneck = max(dp_cost[s][i], stage_t)
                        if bottleneck < dp_cost[s + 1][j]:
                            dp_cost[s + 1][j] = bottleneck
                            dp_back[s + 1][j] = (i, choice)

            if not math.isfinite(dp_cost[num_stages][model.num_layers]):
                continue

            # Reconstruct optimal stage intervals
            assignments: list[StageAssignment] = []
            cur = model.num_layers
            for s in range(num_stages - 1, -1, -1):
                prev, choice = dp_back[s + 1][cur]
                assignments.append(
                    StageAssignment(
                        stage_id=s,
                        mesh_name=meshes[s].name,
                        first_layer=prev,
                        last_layer=cur,
                        intra=choice,
                        in_flight_microbatches=min(num_mb, num_stages - s),
                    )
                )
                cur = prev
            assignments.reverse()

            max_stage_s = max(
                st.intra.microbatch_time_s + (hop_s if st.stage_id < num_stages - 1 else 0.0)
                for st in assignments
            )
            max_dp_sync_s = max(st.intra.dp_sync_time_s for st in assignments)
            # 1F1B wall time = (M + S - 1) * max_stage_s + DP sync
            step_time_s = (num_mb + num_stages - 1) * max_stage_s + max_dp_sync_s
            bubble = (num_stages - 1) / (num_mb + num_stages - 1)
            tokens = model.global_batch * model.seq_len
            plan = AlpaIslandPlan(
                stages=tuple(assignments),
                num_microbatches=num_mb,
                microbatch_size=mb_size,
                step_time_s=step_time_s,
                bubble_fraction=bubble,
                inter_stage_comm_s=hop_s * max(0, num_stages - 1) * num_mb,
                peak_vram_bytes=max(st.intra.peak_vram_bytes for st in assignments),
                tokens_per_sec=tokens / max(step_time_s, 1e-9),
            )
            if best_plan is None or plan.step_time_s < best_plan.step_time_s:
                best_plan = plan

    return best_plan


def plan_hybrid_islands(
    model: TrainingModelSpec,
    island_meshes: Sequence[DeviceMesh],
    *,
    num_islands: int,
    local_steps_h: int = 32,
    inter_stage_bw_gb_s: float = 1.25,
    inter_stage_rtt_ms: float = 0.5,
    wan_bw_mbps: float = 100.0,
    wan_rtt_ms: float = 50.0,
) -> list[HybridIslandPlan]:
    """Compare single synchronous pool vs K Hybrid Islands (DO-12 blocking & DO-13 eager)."""
    if num_islands < 1:
        raise ValueError("num_islands must be >= 1")
    results: list[HybridIslandPlan] = []

    # 1. Single synchronous Alpa pool across all islands over WAN (baseline)
    all_meshes = list(island_meshes) * num_islands
    if len(all_meshes) <= model.num_layers:
        single_plan = plan_inter_op_dp(
            model,
            all_meshes,
            inter_stage_bw_gb_s=(wan_bw_mbps / 8000.0) if num_islands > 1 else inter_stage_bw_gb_s,
            inter_stage_rtt_ms=wan_rtt_ms if num_islands > 1 else inter_stage_rtt_ms,
        )
        if single_plan is not None:
            results.append(
                HybridIslandPlan(
                    strategy="single_alpa_pool",
                    num_islands=1,
                    local_steps_h=1,
                    island_plan=single_plan,
                    outer_sync_s=0.0,
                    effective_step_time_s=single_plan.step_time_s,
                    tokens_per_sec=single_plan.tokens_per_sec,
                    comm_efficiency=1.0 - single_plan.bubble_fraction,
                )
            )

    # 2. K Hybrid Islands: each island runs Alpa 1F1B locally; outer DiLoCo every H steps
    per_island_batch = max(1, model.global_batch // num_islands)
    island_model = TrainingModelSpec(
        name=model.name,
        num_layers=model.num_layers,
        hidden=model.hidden,
        ffn_hidden=model.ffn_hidden,
        heads=model.heads,
        vocab=model.vocab,
        seq_len=model.seq_len,
        global_batch=per_island_batch,
        kv_heads=model.kv_heads,
        mixed_precision=model.mixed_precision,
        optimizer=model.optimizer,
    )
    island_plan = plan_inter_op_dp(
        island_model,
        island_meshes,
        inter_stage_bw_gb_s=inter_stage_bw_gb_s,
        inter_stage_rtt_ms=inter_stage_rtt_ms,
    )
    if island_plan is not None:
        # Outer DiLoCo sync: upload f32 pseudo-grad + download updated f32 weights per owner
        # Distributed across stages in the island, bottlenecked by largest stage's param share.
        max_stage_params = max(
            (st.last_layer - st.first_layer) * model.layer_params
            + (model.embed_params if (st.first_layer == 0 or st.last_layer == model.num_layers) else 0)
            for st in island_plan.stages
        )
        wan_bytes_s = max(wan_bw_mbps, 1e-6) * 1e6 / 8.0
        outer_sync_s = (
            (2.0 * max_stage_params * 4.0) / wan_bytes_s + 2.0 * (wan_rtt_ms / 1000.0)
            if num_islands > 1
            else 0.0
        )
        round_compute_s = local_steps_h * island_plan.step_time_s
        round_tokens = num_islands * local_steps_h * per_island_batch * model.seq_len

        # DO-12: Blocking outer DiLoCo barrier
        blocking_round_s = round_compute_s + outer_sync_s
        results.append(
            HybridIslandPlan(
                strategy="hybrid_diloco_blocking",
                num_islands=num_islands,
                local_steps_h=local_steps_h,
                island_plan=island_plan,
                outer_sync_s=outer_sync_s,
                effective_step_time_s=blocking_round_s / local_steps_h,
                tokens_per_sec=round_tokens / max(blocking_round_s, 1e-9),
                comm_efficiency=round_compute_s / max(blocking_round_s, 1e-9),
            )
        )

        # DO-13: Eager outer updates overlap outer sync behind the next H inner steps
        eager_round_s = max(round_compute_s, outer_sync_s)
        results.append(
            HybridIslandPlan(
                strategy="hybrid_diloco_eager",
                num_islands=num_islands,
                local_steps_h=local_steps_h,
                island_plan=island_plan,
                outer_sync_s=outer_sync_s,
                effective_step_time_s=eager_round_s / local_steps_h,
                tokens_per_sec=round_tokens / max(eager_round_s, 1e-9),
                comm_efficiency=round_compute_s / max(eager_round_s, 1e-9),
            )
        )

    results.sort(key=lambda r: r.tokens_per_sec, reverse=True)
    return results


@dataclass(frozen=True)
class ClusterTopology:
    """Declarative cluster topology description for Alpa + Hybrid Islands planning."""

    island_meshes: tuple[DeviceMesh, ...]
    num_islands: int = 1
    local_steps_h: int = 32
    inter_stage_bw_gb_s: float = 1.25
    inter_stage_rtt_ms: float = 0.5
    wan_bw_mbps: float = 100.0
    wan_rtt_ms: float = 50.0


def model_spec_from_gguf_profile(
    profile: ModelProfile,
    *,
    seq_len: int = 1024,
    global_batch: int = 32,
    heads: int = 16,
    kv_heads: int | None = None,
    ffn_hidden: int | None = None,
    mixed_precision: bool = True,
    optimizer: str = "muon",
) -> TrainingModelSpec:
    """Convert a gguf_planner.ModelProfile directly into a TrainingModelSpec."""
    h = max(1, int(profile.hidden))
    ffn = ffn_hidden or int(round(h * 8 / 3 / 64) * 64) or (4 * h)
    eff_heads = heads if h % heads == 0 else max(1, h // 64)
    return TrainingModelSpec(
        name=profile.family,
        num_layers=max(1, profile.num_layers),
        hidden=h,
        ffn_hidden=ffn,
        heads=eff_heads,
        kv_heads=kv_heads,
        vocab=max(1, int(profile.vocab)),
        seq_len=seq_len,
        global_batch=global_batch,
        mixed_precision=mixed_precision,
        optimizer=optimizer,
    )


def mesh_from_worker_profile(
    worker: WorkerProfile,
    *,
    num_devices: int = 1,
    tflops: float | None = None,
    intra_bw_gb_s: float = 16.0,
) -> DeviceMesh:
    """Convert a gguf_planner.WorkerProfile into an Alpa DeviceMesh."""
    # Heuristic sustained compute from memory bandwidth if TFLOP/s isn't explicit
    est_tflops = tflops if tflops is not None else max(1.0, worker.bandwidth_gb_s / 15.0)
    return DeviceMesh(
        name=worker.name or worker.backend,
        num_devices=num_devices,
        vram_bytes=worker.memory_budget_bytes,
        tflops=est_tflops,
        intra_bw_gb_s=intra_bw_gb_s,
    )


def emit_training_plan(
    model: TrainingModelSpec | ModelProfile,
    topology: ClusterTopology,
    *,
    seq_len: int = 1024,
    global_batch: int = 32,
) -> dict[str, Any]:
    """Emit a complete JSON-serializable (intra-op, inter-op, outer DiLoCo) plan."""
    spec = (
        model_spec_from_gguf_profile(model, seq_len=seq_len, global_batch=global_batch)
        if isinstance(model, ModelProfile)
        else model
    )
    candidates = plan_hybrid_islands(
        spec,
        topology.island_meshes,
        num_islands=topology.num_islands,
        local_steps_h=topology.local_steps_h,
        inter_stage_bw_gb_s=topology.inter_stage_bw_gb_s,
        inter_stage_rtt_ms=topology.inter_stage_rtt_ms,
        wan_bw_mbps=topology.wan_bw_mbps,
        wan_rtt_ms=topology.wan_rtt_ms,
    )
    if not candidates:
        raise ValueError("No feasible Alpa training plan fits within cluster VRAM")
    winner = candidates[0]
    return dict(
        format="ygaraty-alpa-training-plan/v1",
        model=dict(name=spec.name, total_params=spec.total_params, num_layers=spec.num_layers),
        selected_strategy=winner.strategy,
        outer_diloco_islands=dict(
            num_islands=winner.num_islands,
            local_steps_h=winner.local_steps_h,
            eager_outer_update=(winner.strategy == "hybrid_diloco_eager"),
            outer_sync_s=round(winner.outer_sync_s, 4),
        ),
        inter_op_stages=[
            dict(
                stage_id=st.stage_id,
                mesh=st.mesh_name,
                layers=[st.first_layer, st.last_layer],
                in_flight_microbatches=st.in_flight_microbatches,
                intra_op_sharding=dict(
                    tp=st.intra.tp,
                    dp=st.intra.dp,
                    zero_stage=st.intra.zero_stage,
                    activation_checkpointing=st.intra.checkpointing,
                    peak_vram_bytes=st.intra.peak_vram_bytes,
                ),
            )
            for st in winner.island_plan.stages
        ],
        schedule_1f1b=dict(
            num_microbatches=winner.island_plan.num_microbatches,
            microbatch_size=winner.island_plan.microbatch_size,
            bubble_fraction=round(winner.island_plan.bubble_fraction, 4),
        ),
        estimates=dict(
            effective_step_time_s=round(winner.effective_step_time_s, 4),
            tokens_per_sec=round(winner.tokens_per_sec, 1),
            comm_efficiency=round(winner.comm_efficiency, 4),
        ),
        alternatives=[
            dict(
                strategy=c.strategy,
                tokens_per_sec=round(c.tokens_per_sec, 1),
                comm_efficiency=round(c.comm_efficiency, 4),
            )
            for c in candidates[1:]
        ],
    )
