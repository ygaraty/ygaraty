"""Operation work estimates for fitted timing models: seconds = a + b *
work.

These are operation-specific work units, not measured durations or FLOP
counts. The caller separately accounts for any constituent kernels in
``extra_work``.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

Shape = Sequence[int]
_FACTORIZATION = frozenset(
    {
        "factorization_block",
        "factorization_tile",
        "factorization_tiles",
    }
)
_TRANSFORMER_FORWARD = frozenset({"tf_layer", "tf_owned_layer"})
_TRANSFORMER_BACKWARD = frozenset({"tf_layer_grad", "tf_owned_grad"})
_OWNER_TRANSFER = frozenset(
    {
        "tf_owned_step",
        "tf_vocab_step",
        "tf_owned_load",
        "tf_vocab_load",
    }
)


def _transformer_work(rows: int, width: int, attrs: Mapping[str, Any]):
    """Projection/feed-forward work plus attention over sequence positions."""
    projections = 8 if attrs.get("decoder") else 4
    return rows * width * width * projections + rows * width * attrs.get(
        "steps", 1
    )


def task_work(
    op: str,
    attrs: Mapping[str, Any],
    shape: Shape,
    inputs: Sequence[Shape],
) -> int | float:
    """Estimate work for an output shape and its input-region shapes.

    Shapes and attributes are supplied by validated compiler plans. Unknown
    operations retain the generic input-plus-output element estimate.
    """
    output_elements = math.prod(shape)
    input_elements = sum(math.prod(dims) for dims in inputs)
    rows, width = shape[0], shape[1]
    if op == "matmul":
        (rows, inner), (_, columns) = inputs[0], inputs[1]
        return rows * inner * columns
    if op in _FACTORIZATION:
        # extra_work already describes the constituent kernels. Retain only
        # the fitted dispatch intercept here; do not double-count their work.
        return 0
    if op in _TRANSFORMER_FORWARD:
        return _transformer_work(rows, width, attrs)
    if op in _TRANSFORMER_BACKWARD:
        return 3 * _transformer_work(inputs[0][0], width, attrs)
    if op == "ce_fused":
        return inputs[0][0] * inputs[0][1] * inputs[1][1]
    if op in ("tf_vocab_stats", "tf_vocab_grad"):
        start, stop = attrs["rows"]
        passes = 1 if op == "tf_vocab_stats" else 3
        return inputs[0][0] * inputs[0][1] * (stop - start) * passes
    if op in _OWNER_TRANSFER:
        return input_elements + attrs.get("elements", 0)
    if op == "moe_matmul":
        top_k = max(1, int(attrs.get("top_k", 1)))
        inner = int(attrs.get("inner", width))
        return rows * inner * width * top_k
    if op in ("moe_route", "moe_route_softmax"):
        experts = max(1, int(attrs.get("experts", width)))
        return rows * width * experts
    if op == "moe_combine":
        top_k = max(1, int(attrs.get("top_k", 1)))
        return rows * width * top_k
    if op == "gated_delta":
        heads = max(1, int(attrs.get("v_heads", attrs.get("heads", 1))))
        head_dim = max(1, int(attrs.get("head_dim", 128)))
        return rows * heads * head_dim * head_dim * 2
    if op == "qsa_attention":
        top_k_pools = max(1, int(attrs.get("top_k_pools", attrs.get("steps", 1))))
        return rows * width * top_k_pools * 2
    if op in ("all_reduce", "reduce_scatter", "all_gather"):
        ranks = max(1, int(attrs.get("world_size", 1)))
        # Ring collective volume factor: 2*(P-1)/P for all_reduce, (P-1)/P otherwise.
        factor = (2.0 if op == "all_reduce" else 1.0) * (ranks - 1) / ranks
        return output_elements * factor
    if op in ("p2p_send", "p2p_recv"):
        return output_elements
    return input_elements + output_elements


@dataclass(frozen=True)
class BlockProfile:
    """Cost and memory profile of one contiguous partitionable block on a ``ShapeTape``."""

    index: int
    name: str
    node_start: int
    node_end: int
    output_tensor: str
    flops: float
    parameter_bytes: int
    activation_bytes: int
    boundary_bytes: int


def _forward_node_count(tape) -> int:
    """Return the number of forward nodes (before backward/loss-seed nodes, if any)."""
    if tape.loss is None:
        return len(tape.nodes)
    for idx, node in enumerate(tape.nodes):
        if node.id == tape.loss:
            return idx + 1
    return len(tape.nodes)


def profile_shape_tape_blocks(
    compiled,
    *,
    bytes_per_elem: int = 4,
) -> list[BlockProfile]:
    """Profile FLOPs, parameter bytes, activation bytes, and boundary bytes per block.

    Uses explicit ``StageBoundary`` / ``Repeat`` cut-points when present; otherwise
    automatically groups forward nodes into logical blocks (starting a new block
    at each parameter-bearing op like ``conv2d`` or ``matmul``).
    """
    tape = compiled.tape
    fwd_end = _forward_node_count(tape)
    fwd_nodes = tape.nodes[:fwd_end]
    if not fwd_nodes:
        return []

    param_set = set(compiled.parameters)
    # Build (name, start, end) block ranges
    ranges: list[tuple[str, int, int]] = []
    if compiled.stage_boundaries:
        cur = 0
        for b in compiled.stage_boundaries:
            end = min(int(b["node_index"]), fwd_end)
            if end > cur:
                ranges.append((str(b["name"]), cur, end))
                cur = end
        if cur < fwd_end:
            ranges.append(("tail", cur, fwd_end))
    else:
        # Auto-group into logical blocks on parameter-consuming ops
        cut_starts = [0]
        for idx, node in enumerate(fwd_nodes):
            if idx > 0 and any(inp in param_set for inp in node.inputs):
                if node.op not in ("add_bias",):
                    cut_starts.append(idx)
        cut_starts.append(fwd_end)
        for i, (s, e) in enumerate(zip(cut_starts, cut_starts[1:])):
            if e > s:
                ranges.append((f"block_{i}", s, e))

    seen_params: set[str] = set()
    profiles: list[BlockProfile] = []
    for idx, (bname, start, end) in enumerate(ranges):
        block_nodes = fwd_nodes[start:end]
        flops = 0.0
        param_bytes = 0
        act_bytes = 0
        for node in block_nodes:
            in_shapes = [tape.shapes[inp] for inp in node.inputs if inp in tape.shapes]
            w = float(task_work(node.op, node.attrs, node.shape, in_shapes))
            # Standard 2*MACs for matmul/conv forward; 3x total for fwd+bwd training
            if node.op == "matmul":
                flops += 2.0 * w * 3.0
            elif node.op == "conv2d":
                k = int(node.attrs.get("kernel", 3))
                in_c = int(node.attrs.get("in_channels", 1))
                flops += 2.0 * float(math.prod(node.shape)) * in_c * k * k * 3.0
            elif node.op in ("mha_causal_fwd", "mha_cross_fwd"):
                rows, d = node.shape
                seq = int(node.attrs.get("seq_len", 1))
                flops += 4.0 * rows * seq * d * 3.0
            else:
                flops += w * 3.0

            act_bytes += int(math.prod(node.shape)) * bytes_per_elem
            for inp in node.inputs:
                if inp in param_set and inp not in seen_params:
                    seen_params.add(inp)
                    param_bytes += int(math.prod(tape.shapes[inp])) * bytes_per_elem

        out_tid = block_nodes[-1].id
        boundary_bytes = int(math.prod(tape.shapes[out_tid])) * bytes_per_elem
        profiles.append(
            BlockProfile(
                index=idx,
                name=bname,
                node_start=start,
                node_end=end,
                output_tensor=out_tid,
                flops=flops,
                parameter_bytes=param_bytes,
                activation_bytes=act_bytes,
                boundary_bytes=boundary_bytes,
            )
        )
    return profiles


def plan_blocks_to_stages(
    blocks: Sequence[BlockProfile],
    device_tflops: Sequence[float],
    device_vram_bytes: Sequence[int],
    *,
    inter_stage_bw_gb_s: float = 1.0,
    num_microbatches: int = 4,
) -> dict[str, Any]:
    """Exact DP partition of ``blocks`` across heterogeneous devices (VRAM + bandwidth aware)."""
    n_blocks = len(blocks)
    n_stages = min(len(device_tflops), n_blocks)
    if n_blocks == 0 or n_stages == 0:
        raise ValueError("Need at least one block and one device to plan stages")

    bw_bytes_s = max(1e6, float(inter_stage_bw_gb_s) * 1e9)
    # Prefix sums for O(1) range cost
    p_flops = [0.0]
    p_param = [0]
    p_act = [0]
    for b in blocks:
        p_flops.append(p_flops[-1] + b.flops)
        p_param.append(p_param[-1] + b.parameter_bytes)
        p_act.append(p_act[-1] + b.activation_bytes)

    def stage_cost(s_idx: int, i: int, j: int) -> tuple[float, int]:
        flops = p_flops[j] - p_flops[i]
        params = p_param[j] - p_param[i]
        acts = p_act[j] - p_act[i]
        # 4x params (weights + grads + Adam m/v) + in-flight microbatch activations
        vram = 4 * params + acts * min(num_microbatches, n_stages)
        if vram > device_vram_bytes[s_idx]:
            return float("inf"), vram
        tflops = max(1e-3, float(device_tflops[s_idx]))
        compute_s = flops / (tflops * 1e12)
        comm_s = (blocks[j - 1].boundary_bytes * 2.0 / bw_bytes_s) if j < n_blocks else 0.0
        return compute_s + comm_s, vram

    # dp[s][j] = (min max-stage-time for first s stages covering blocks[0:j], prev_split)
    inf = float("inf")
    dp: list[list[tuple[float, int]]] = [
        [(inf, -1)] * (n_blocks + 1) for _ in range(n_stages + 1)
    ]
    dp[0][0] = (0.0, 0)
    for s in range(1, n_stages + 1):
        for j in range(s, n_blocks - (n_stages - s) + 1):
            best_t = inf
            best_i = -1
            for i in range(s - 1, j):
                prev_t, _ = dp[s - 1][i]
                if prev_t == inf:
                    continue
                st_t, _ = stage_cost(s - 1, i, j)
                cand = max(prev_t, st_t)
                if cand < best_t:
                    best_t = cand
                    best_i = i
            dp[s][j] = (best_t, best_i)

    if dp[n_stages][n_blocks][0] == inf:
        raise ValueError("Model blocks do not fit within the provided device VRAM budgets")

    splits: list[tuple[int, int]] = []
    cur = n_blocks
    for s in range(n_stages, 0, -1):
        prev = dp[s][cur][1]
        splits.append((prev, cur))
        cur = prev
    splits.reverse()

    stages_out = []
    peak_vram = 0
    total_compute = 0.0
    max_stage_t = 0.0
    for s_idx, (i, j) in enumerate(splits):
        st_t, vram = stage_cost(s_idx, i, j)
        peak_vram = max(peak_vram, vram)
        max_stage_t = max(max_stage_t, st_t)
        total_compute += st_t
        stages_out.append(
            {
                "stage_id": s_idx,
                "block_range": [i, j],
                "block_names": [blocks[k].name for k in range(i, j)],
                "node_range": [blocks[i].node_start, blocks[j - 1].node_end],
                "parameter_bytes": p_param[j] - p_param[i],
                "estimated_vram_bytes": vram,
                "estimated_stage_time_s": round(st_t, 6),
            }
        )

    # 1F1B pipeline step time: (num_microbatches + n_stages - 1) * max_stage_t
    step_time_s = (num_microbatches + n_stages - 1) * max_stage_t
    return {
        "strategy": "generic_shape_tape_1f1b",
        "num_blocks": n_blocks,
        "num_stages": n_stages,
        "stage_block_splits": [j - i for i, j in splits],
        "microbatches": num_microbatches,
        "peak_vram_gb": round(peak_vram / (1024**3), 4),
        "effective_step_s": round(step_time_s, 6),
        "stages": stages_out,
    }

