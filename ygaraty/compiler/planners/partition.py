"""Graph partitioning pass: split any `ShapeTape` across heterogeneous stages.

Consumes a `DistributedPlan` (`gguf_planner`), an `AlpaIslandPlan`
(`training_planner`), an `ExecutionDAG`, or explicit `(first, last)` layer
ranges, partitions `ShapeTape` nodes/states/parameters into per-stage sub-tapes,
and automatically inserts matched `p2p_send` / `p2p_recv` boundary collectives
for every tensor crossing a stage boundary.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..graph.shapes import ShapeTape


@dataclass(frozen=True)
class PartitionedStage:
    """One partitioned worker stage with its own sub-tape and boundary descriptors."""

    stage_id: int
    worker_name: str
    backend: str
    layer_range: tuple[int, int]
    tape: ShapeTape
    boundary_sends: tuple[dict[str, Any], ...]
    boundary_recvs: tuple[dict[str, Any], ...]
    estimated_gpu_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "worker_name": self.worker_name,
            "backend": self.backend,
            "layers": list(self.layer_range),
            "nodes": len(self.tape.nodes),
            "states": len(self.tape.states),
            "parameters": len(self.tape.parameters),
            "boundary_sends": list(self.boundary_sends),
            "boundary_recvs": list(self.boundary_recvs),
            "estimated_gpu_bytes": self.estimated_gpu_bytes,
        }


@dataclass(frozen=True)
class PartitionedGraph:
    """Complete multi-stage partitioned graph ready for distributed execution."""

    stages: tuple[PartitionedStage, ...]
    dag_dict: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "num_stages": len(self.stages),
            "stages": [s.to_dict() for s in self.stages],
        }
        if self.dag_dict is not None:
            out["dag"] = self.dag_dict
        return out


def _extract_stage_specs(
    plan_or_ranges: Any,
    worker_names: Sequence[str] | None = None,
    backends: Sequence[str] | None = None,
) -> tuple[list[tuple[int, int, str, str, int]], dict[str, Any] | None]:
    """Normalize DistributedPlan, AlpaIslandPlan, ExecutionDAG, or raw ranges."""
    dag_dict: dict[str, Any] | None = None
    specs: list[tuple[int, int, str, str, int]] = []

    # ExecutionDAG
    if hasattr(plan_or_ranges, "nodes") and hasattr(plan_or_ranges, "parallel_waves"):
        dag_dict = plan_or_ranges.to_dict()
        llm_nodes = [n for n in plan_or_ranges.nodes if n.role == "llm" and n.layers]
        for idx, n in enumerate(llm_nodes):
            specs.append(
                (
                    int(n.layers[0]),
                    int(n.layers[1]),
                    str(n.worker_name or f"worker-{idx}"),
                    str(n.backend or "metal"),
                    int(n.estimated_gpu_bytes),
                )
            )
        return specs, dag_dict

    # DistributedPlan (gguf_planner) or AlpaIslandPlan (training_planner)
    if hasattr(plan_or_ranges, "stages"):
        for idx, st in enumerate(plan_or_ranges.stages):
            first = int(getattr(st, "first", getattr(st, "first_layer", 0)))
            last = int(getattr(st, "last", getattr(st, "last_layer", 0)))
            wname = str(
                getattr(
                    st,
                    "worker_name",
                    getattr(st, "mesh_name", f"worker-{idx}"),
                )
            )
            backend = str(getattr(st, "worker_backend", "metal"))
            est = int(
                getattr(
                    st,
                    "estimated_gpu_bytes",
                    getattr(st, "estimated_memory_bytes", 0),
                )
            )
            specs.append((first, last, wname, backend, est))
        return specs, dag_dict

    # Sequence of (first, last) tuples or PipelineStagePlan objects
    for idx, item in enumerate(plan_or_ranges):
        if hasattr(item, "first_layer"):
            first, last = int(item.first_layer), int(item.last_layer)
            wname = str(getattr(item, "mesh_name", f"worker-{idx}"))
            backend = "metal"
            est = int(getattr(item, "estimated_memory_bytes", 0))
        else:
            first, last = int(item[0]), int(item[1])
            wname = (
                str(worker_names[idx])
                if worker_names and idx < len(worker_names)
                else f"worker-{idx}"
            )
            backend = (
                str(backends[idx])
                if backends and idx < len(backends)
                else "metal"
            )
            est = 0
        specs.append((first, last, wname, backend, est))
    return specs, dag_dict


def _parse_layer_prefix(ident: str) -> int | None:
    if ident.startswith("l"):
        rest = ident[1:]
        digits = []
        for ch in rest:
            if ch.isdigit():
                digits.append(ch)
            else:
                break
        if digits and len(digits) < len(rest) and rest[len(digits)] in ("_", "."):
            return int("".join(digits))
    return None


def _layer_of_node(node: Any) -> int | None:
    if "layer" in node.attrs:
        return int(node.attrs["layer"])
    if "logical_layer" in node.attrs:
        return int(node.attrs["logical_layer"])
    parsed = _parse_layer_prefix(str(node.id))
    if parsed is not None:
        return parsed
    for inp in node.inputs:
        parsed = _parse_layer_prefix(str(inp))
        if parsed is not None:
            return parsed
    return None


def _stage_for_layer(layer: int, specs: list[tuple[int, int, str, str, int]]) -> int:
    for idx, (first, last, *_rest) in enumerate(specs):
        if first <= layer < last:
            return idx
    if layer < specs[0][0]:
        return 0
    return len(specs) - 1


def partition_tape(
    tape: ShapeTape,
    plan_or_ranges: Any,
    *,
    worker_names: Sequence[str] | None = None,
    backends: Sequence[str] | None = None,
) -> PartitionedGraph:
    """Partition any `ShapeTape` into per-stage sub-tapes with matched P2P boundaries."""
    specs, dag_dict = _extract_stage_specs(plan_or_ranges, worker_names, backends)
    if not specs:
        raise ValueError("partition_tape requires at least one stage")
    num_stages = len(specs)
    max_layer = max(last for _, last, *_ in specs)

    # 1. Assign every node to a stage index in [0, num_stages)
    node_stage: dict[str, int] = {}
    last_stage_seen = 0
    for node in tape.nodes:
        layer = _layer_of_node(node)
        if layer is not None:
            if layer >= max_layer:
                st = num_stages - 1
            else:
                st = _stage_for_layer(layer, specs)
            last_stage_seen = st
        elif node.op in ("input_tokens", "input_hidden", "embedding"):
            st = 0
        elif node.op in ("sample", "cross_entropy", "logit_softcap") or node.attrs.get("role") == "lm_head":
            st = num_stages - 1
        else:
            # Inherit from latest input stage if any, else current cursor
            inp_stages = [node_stage[i] for i in node.inputs if i in node_stage]
            st = max(inp_stages) if inp_stages else last_stage_seen
        node_stage[node.id] = st

    # 2. Construct per-stage ShapeTapes
    sub_tapes = [ShapeTape() for _ in range(num_stages)]
    sends: list[list[dict[str, Any]]] = [[] for _ in range(num_stages)]
    recvs: list[list[dict[str, Any]]] = [[] for _ in range(num_stages)]
    created_recvs: dict[tuple[int, str], str] = {}
    created_sends: set[tuple[int, int, str]] = set()
    declared_leaves: list[set[str]] = [set() for _ in range(num_stages)]
    param_set = set(tape.parameters)
    states_map = getattr(tape, "states", {})

    def _ensure_leaf(st_idx: int, ref: str) -> str:
        if ref in declared_leaves[st_idx]:
            return ref
        sub = sub_tapes[st_idx]
        if ref in states_map:
            meta = states_map[ref]
            shape = tuple(meta["shape"]) if isinstance(meta, dict) else tuple(meta)
            extra = {k: v for k, v in meta.items() if k != "shape"} if isinstance(meta, dict) else {}
            sub.declare_state(ref, shape, **extra)
            declared_leaves[st_idx].add(ref)
            return ref
        if ref in tape.values:
            init = dict(tape.values[ref]) if isinstance(tape.values[ref], dict) else {"kind": "array"}
            init.pop("shape", None)
            sub.declare(ref, tape.shapes[ref], init, parameter=(ref in param_set))
            declared_leaves[st_idx].add(ref)
            return ref
        return ref

    for node in tape.nodes:
        st_idx = node_stage[node.id]
        sub = sub_tapes[st_idx]
        remapped_inputs: list[str] = []
        for inp in node.inputs:
            if inp in node_stage and node_stage[inp] != st_idx:
                src_stage = node_stage[inp]
                tag = f"edge_s{src_stage}_to_s{st_idx}_{inp}"
                shape = tuple(tape.shapes[inp])
                if (src_stage, st_idx, inp) not in created_sends:
                    created_sends.add((src_stage, st_idx, inp))
                    sub_tapes[src_stage].op(
                        "p2p_send",
                        [inp],
                        shape,
                        {"peer": st_idx, "tag": tag},
                        name=f"send_{tag}",
                    )
                    sends[src_stage].append(
                        {"tensor": inp, "dst_stage": st_idx, "tag": tag, "shape": list(shape)}
                    )
                if (st_idx, inp) not in created_recvs:
                    recv_id = sub.op(
                        "p2p_recv",
                        [],
                        shape,
                        {"peer": src_stage, "tag": tag, "shape": list(shape)},
                        name=f"recv_{tag}",
                    )
                    created_recvs[(st_idx, inp)] = recv_id
                    recvs[st_idx].append(
                        {"tensor": inp, "src_stage": src_stage, "tag": tag, "shape": list(shape)}
                    )
                remapped_inputs.append(created_recvs[(st_idx, inp)])
            else:
                remapped_inputs.append(_ensure_leaf(st_idx, inp))

        sub.op(
            node.op,
            remapped_inputs,
            tuple(node.shape),
            dict(node.attrs),
            name=node.id,
        )

    stages = tuple(
        PartitionedStage(
            stage_id=idx,
            worker_name=wname,
            backend=backend,
            layer_range=(first, last),
            tape=sub_tapes[idx],
            boundary_sends=tuple(sends[idx]),
            boundary_recvs=tuple(recvs[idx]),
            estimated_gpu_bytes=est,
        )
        for idx, (first, last, wname, backend, est) in enumerate(specs)
    )
    return PartitionedGraph(stages=stages, dag_dict=dag_dict)


def slice_shape_tape_stage(
    compiled,
    node_start: int,
    node_end: int,
    *,
    stage_id: int,
    num_stages: int,
    insert_p2p: bool = False,
) -> tuple[ShapeTape, list[str], list[str]]:
    """Slice ``compiled.tape.nodes[node_start:node_end]`` into a standalone stage ``ShapeTape``.

    Returns ``(stage_tape, boundary_inputs, boundary_outputs)``.
    """
    src_tape = compiled.tape
    param_set = set(compiled.parameters)
    stage_nodes = src_tape.nodes[node_start:node_end]
    stage_node_ids = {n.id for n in stage_nodes}
    downstream_inputs = {
        inp for n in src_tape.nodes[node_end:] for inp in n.inputs
    }

    stage_tape = ShapeTape()
    boundary_inputs: list[str] = []
    boundary_outputs: list[str] = []
    remap: dict[str, str] = {}

    for node in stage_nodes:
        for inp in node.inputs:
            if inp in stage_node_ids or inp in stage_tape.shapes or inp in remap:
                continue
            if inp in param_set:
                meta = dict(src_tape.values[inp])
                meta.pop("shape", None)
                stage_tape.declare(inp, src_tape.shapes[inp], meta, parameter=True)
            elif inp in src_tape.values:
                meta = dict(src_tape.values[inp])
                meta.pop("shape", None)
                stage_tape.declare(inp, src_tape.shapes[inp], meta, parameter=False)
            else:
                boundary_inputs.append(inp)
                if insert_p2p and stage_id > 0:
                    recv_id = stage_tape.p2p_recv(
                        src_tape.shapes[inp], peer=stage_id - 1, tag=len(boundary_inputs) - 1
                    )
                    remap[inp] = recv_id
                else:
                    stage_tape.declare(
                        inp, src_tape.shapes[inp], dict(kind="zeros"), parameter=False
                    )

    for node in stage_nodes:
        mapped_inputs = [remap.get(inp, inp) for inp in node.inputs]
        out_id = stage_tape.op(
            node.op,
            mapped_inputs,
            tuple(node.shape),
            attrs=dict(node.attrs),
            name=node.id,
        )
        if node.id in downstream_inputs:
            boundary_outputs.append(out_id)
            if insert_p2p and stage_id < num_stages - 1:
                stage_tape.p2p_send(
                    out_id, peer=stage_id + 1, tag=len(boundary_outputs) - 1
                )

    if not boundary_outputs and stage_nodes:
        boundary_outputs.append(stage_nodes[-1].id)

    return stage_tape, boundary_inputs, boundary_outputs


def _compute_pipeline_node_ranges(
    compiled,
    num_stages: int,
    *,
    layer_split: Sequence[int] | None = None,
    stage_capacities: Sequence[float] | None = None,
) -> list[tuple[int, int]]:
    """Compute S contiguous ``(node_start, node_end)`` slices for a forward ``ShapeTape``."""
    nodes = compiled.tape.nodes
    total = len(nodes)
    if num_stages < 1:
        raise ValueError(f"num_stages must be >= 1, got {num_stages}")
    if total == 0:
        raise ValueError("Cannot partition an empty ShapeTape")
    if num_stages == 1:
        return [(0, total)]

    # Extract strictly interior, sorted, deduplicated stage boundary indices.
    raw_bounds = sorted(
        {
            int(b["node_index"])
            for b in getattr(compiled, "stage_boundaries", ())
            if 0 < int(b["node_index"]) < total
        }
    )

    if raw_bounds and len(raw_bounds) >= num_stages - 1:
        num_bounds = len(raw_bounds)
        if layer_split is not None:
            counts = [int(c) for c in layer_split]
            if len(counts) != num_stages or any(c < 1 for c in counts):
                raise ValueError(
                    f"Invalid layer_split {counts} for {num_stages} stages"
                )
            if sum(counts) == num_bounds:
                # e.g. 12 transformer layers => 12 boundaries; trailing head/loss joins last stage.
                cuts = []
                acc = 0
                for c in counts[:-1]:
                    acc += c
                    cuts.append(raw_bounds[acc - 1])
            elif sum(counts) == num_bounds + 1:
                cuts = []
                acc = 0
                for c in counts[:-1]:
                    acc += c
                    cuts.append(raw_bounds[acc - 1])
            else:
                raise ValueError(
                    f"sum(layer_split)={sum(counts)} does not match "
                    f"{num_bounds} stage boundaries (or {num_bounds + 1} blocks)"
                )
        elif stage_capacities is not None:
            caps = [float(c) for c in stage_capacities]
            if len(caps) != num_stages or any(c <= 0 for c in caps):
                raise ValueError("stage_capacities must be positive floats matching num_stages")
            try:
                from ..graph.cost import (
                    plan_blocks_to_stages,
                    profile_shape_tape_blocks,
                )

                blocks = profile_shape_tape_blocks(compiled)
                if len(blocks) >= num_stages:
                    plan = plan_blocks_to_stages(blocks, caps)
                    ranges = [
                        (int(st["node_start"]), int(st["node_end"]))
                        for st in plan["stages"]
                    ]
                    if (
                        len(ranges) == num_stages
                        and ranges[0][0] == 0
                        and ranges[-1][1] == total
                        and all(a < b for a, b in ranges)
                    ):
                        return ranges
            except Exception:
                pass
            # Proportional fallback across K = num_bounds + 1 blocks (each stage gets >= 1 block).
            num_blocks = num_bounds + 1
            if num_blocks == num_stages:
                cuts = list(raw_bounds)
            else:
                total_cap = sum(caps)
                raw = [max(1.0, num_blocks * (c / total_cap)) for c in caps]
                counts = [max(1, int(round(x))) for x in raw]
                while sum(counts) > num_blocks:
                    idx = max(
                        range(num_stages),
                        key=lambda i: counts[i] - raw[i] if counts[i] > 1 else -1e9,
                    )
                    counts[idx] -= 1
                while sum(counts) < num_blocks:
                    idx = max(range(num_stages), key=lambda i: raw[i] - counts[i])
                    counts[idx] += 1
                cuts = []
                acc = 0
                for c in counts[:-1]:
                    acc += c
                    cuts.append(raw_bounds[acc - 1])
        else:
            # Evenly distribute boundaries across stages
            base, rem = divmod(num_bounds, num_stages)
            if base == 0:
                # num_bounds == num_stages - 1 => every boundary is a cut
                cuts = list(raw_bounds)
            else:
                counts = [base + (1 if s < rem else 0) for s in range(num_stages)]
                cuts = []
                acc = 0
                for c in counts[:-1]:
                    acc += c
                    cuts.append(raw_bounds[acc - 1])

        edges = [0, *cuts, total]
        return [(edges[s], edges[s + 1]) for s in range(num_stages)]

    # Arbitrary DAG with fewer than S-1 explicit boundaries: split forward nodes evenly,
    # keeping the final loss node on the last stage.
    if total < num_stages:
        raise ValueError(
            f"Cannot split {total} tape nodes across {num_stages} pipeline stages"
        )
    base, rem = divmod(total, num_stages)
    counts = [base + (1 if s < rem else 0) for s in range(num_stages)]
    ranges: list[tuple[int, int]] = []
    cur = 0
    for c in counts:
        ranges.append((cur, cur + c))
        cur += c
    return ranges


def partition_compiled_tape_for_pipeline(
    compiled,
    num_stages: int,
    *,
    layer_split: Sequence[int] | None = None,
    stage_capacities: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Partition any forward ``CompiledDeclarativeTape`` into S 1F1B pipeline stages.

    Handles arbitrary DAGs, multi-tensor boundaries, multi-hop skip connections
    (e.g. encoder outputs in Encoder-Decoder models), and tied parameters shared
    across stages. Returns stage sub-tapes, ordered boundary lists, and tied
    parameter ownership metadata.
    """
    src_tape = compiled.tape
    if src_tape.loss is not None:
        raise ValueError(
            "partition_compiled_tape_for_pipeline expects a forward-only tape (backward=False)"
        )
    ranges = _compute_pipeline_node_ranges(
        compiled,
        num_stages,
        layer_split=layer_split,
        stage_capacities=stage_capacities,
    )
    nodes = src_tape.nodes
    param_set = set(compiled.parameters)

    # Map every forward node ID to its producing stage and ordinal.
    producer_stage: dict[str, int] = {}
    node_order: dict[str, int] = {}
    for s, (lo, hi) in enumerate(ranges):
        for idx in range(lo, hi):
            nid = nodes[idx].id
            producer_stage[nid] = s
            node_order[nid] = idx

    # For each cut s -> s+1, find every tensor produced in stage <= s and consumed in stage > s.
    live_after: list[list[str]] = [[] for _ in range(max(0, num_stages - 1))]
    for s in range(num_stages - 1):
        downstream_needed: set[str] = set()
        for ds in range(s + 1, num_stages):
            lo, hi = ranges[ds]
            for idx in range(lo, hi):
                for inp in nodes[idx].inputs:
                    if inp in producer_stage and producer_stage[inp] <= s:
                        downstream_needed.add(inp)
        live_after[s] = sorted(downstream_needed, key=lambda tid: node_order[tid])

    stages: list[dict[str, Any]] = []
    param_owners: dict[str, list[int]] = {}

    for s, (lo, hi) in enumerate(ranges):
        stage_nodes = nodes[lo:hi]
        stage_node_ids = {n.id for n in stage_nodes}
        b_inputs = list(live_after[s - 1]) if s > 0 else []
        b_outputs = list(live_after[s]) if s < num_stages - 1 else []

        sub = ShapeTape()
        # Declare boundary inputs first (including pass-through skips).
        for tid in b_inputs:
            sub.declare(tid, src_tape.shapes[tid], dict(kind="zeros"), parameter=False)

        # Declare stage-local parameters and leaf constants/inputs.
        stage_params: list[str] = []
        for node in stage_nodes:
            for inp in node.inputs:
                if inp in stage_node_ids or inp in sub.shapes:
                    continue
                if inp in param_set:
                    meta = dict(src_tape.values[inp])
                    meta.pop("shape", None)
                    sub.declare(inp, src_tape.shapes[inp], meta, parameter=True)
                    stage_params.append(inp)
                    param_owners.setdefault(inp, []).append(s)
                elif inp in src_tape.values:
                    meta = dict(src_tape.values[inp])
                    meta.pop("shape", None)
                    sub.declare(inp, src_tape.shapes[inp], meta, parameter=False)
                else:
                    raise ValueError(
                        f"Stage {s} node {node.id!r} references missing tensor {inp!r}"
                    )

        for node in stage_nodes:
            sub.op(
                node.op,
                list(node.inputs),
                tuple(node.shape),
                attrs=dict(node.attrs),
                name=node.id,
            )

        stages.append(
            {
                "stage_id": s,
                "num_stages": num_stages,
                "node_range": (lo, hi),
                "tape": sub,
                "boundary_inputs": b_inputs,
                "boundary_outputs": b_outputs,
                "parameters": tuple(stage_params),
                "has_loss": bool(compiled.loss in stage_node_ids),
            }
        )

    tied_parameters = {
        p: tuple(owners) for p, owners in param_owners.items() if len(owners) > 1
    }
    for st in stages:
        s = st["stage_id"]
        st["unique_parameters"] = tuple(
            p for p in st["parameters"] if param_owners[p][0] == s
        )
        st["tied_parameters"] = tied_parameters

    return {
        "num_stages": num_stages,
        "node_ranges": ranges,
        "stages": stages,
        "tied_parameters": tied_parameters,
    }

