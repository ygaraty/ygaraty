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

