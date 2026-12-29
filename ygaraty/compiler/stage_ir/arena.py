"""Buffer liveness analysis and scratch memory arena allocator for ShapeTape.

Computes exact [born, last_use] intervals across any ShapeTape (inference or
training + backward) and packs non-overlapping intermediate activations into a
minimal set of reusable device scratch slots while keeping persistent state
tensors (KV caches, DeltaNet states, parameters, optimizer moments) pinned
outside the transient arena.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ..graph.shapes import ShapeTape

SKIP_ARENA_OPS = frozenset({"input_tokens", "input_hidden", "speculative_draft"})


@dataclass(frozen=True)
class ArenaAssignment:
    """Slot assignment for one intermediate tensor produced by a ShapeTape node."""

    node_id: str
    slot_id: int
    size_bytes: int
    first_step: int
    last_step: int


@dataclass(frozen=True)
class ArenaPlan:
    """Complete scratch buffer aliasing plan for a ShapeTape."""

    assignments: dict[str, ArenaAssignment]
    slot_sizes: tuple[int, ...]
    unaliased_bytes: int
    aliased_bytes: int

    @property
    def saved_bytes(self) -> int:
        return max(0, self.unaliased_bytes - self.aliased_bytes)

    @property
    def reuse_ratio(self) -> float:
        if self.aliased_bytes <= 0:
            return 1.0
        return self.unaliased_bytes / self.aliased_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "slots": len(self.slot_sizes),
            "slotSizes": list(self.slot_sizes),
            "unaliasedBytes": self.unaliased_bytes,
            "aliasedBytes": self.aliased_bytes,
            "savedBytes": self.saved_bytes,
            "reuseRatio": round(self.reuse_ratio, 2),
            "tensors": len(self.assignments),
        }


def _align_up(n: int, alignment: int) -> int:
    return max(alignment, ((int(n) + alignment - 1) // alignment) * alignment)


def compute_liveness(
    tape: ShapeTape,
    *,
    outputs: Iterable[str] | None = None,
) -> dict[str, tuple[int, int]]:
    """Compute [first_step, last_step] liveness intervals for transient tape nodes."""
    pinned = set(getattr(tape, "states", {}).keys()) | set(
        getattr(tape, "parameters", ())
    )
    born: dict[str, int] = {}
    last_use: dict[str, int] = {}

    for idx, node in enumerate(tape.nodes):
        for inp in node.inputs:
            if inp in born:
                last_use[inp] = idx
        if node.op in SKIP_ARENA_OPS or node.id in pinned:
            continue
        born[node.id] = idx
        last_use[node.id] = idx

    explicit_outputs = set(outputs or ())
    if getattr(tape, "loss", None):
        explicit_outputs.add(tape.loss)
    end_step = len(tape.nodes)
    for out_id in explicit_outputs:
        if out_id in born:
            last_use[out_id] = end_step

    return {nid: (born[nid], last_use[nid]) for nid in born}


def allocate_arena(
    tape: ShapeTape,
    *,
    dtype_bytes: int = 4,
    alignment: int = 256,
    outputs: Iterable[str] | None = None,
) -> ArenaPlan:
    """Assign non-overlapping transient tape activations to reusable arena slots."""
    liveness = compute_liveness(tape, outputs=outputs)
    if not liveness:
        return ArenaPlan(
            assignments={},
            slot_sizes=(),
            unaliased_bytes=0,
            aliased_bytes=0,
        )

    # Active slots: list of (slot_free_after_step, slot_peak_bytes)
    slot_free_after: list[int] = []
    slot_peak: list[int] = []
    assignments: dict[str, ArenaAssignment] = {}
    unaliased_bytes = 0

    for node in tape.nodes:
        nid = node.id
        if nid not in liveness:
            continue
        first_step, last_step = liveness[nid]
        elem_bytes = int(node.attrs.get("dtype_bytes", dtype_bytes))
        raw_bytes = max(1, math.prod(node.shape)) * elem_bytes
        size_bytes = _align_up(raw_bytes, alignment)
        unaliased_bytes += size_bytes

        # Best-fit reuse among slots whose previous occupant finished strictly before first_step.
        best_slot = -1
        best_waste = None
        for s_idx, free_after in enumerate(slot_free_after):
            if free_after < first_step:
                waste = abs(slot_peak[s_idx] - size_bytes)
                if best_slot < 0 or waste < best_waste:
                    best_slot = s_idx
                    best_waste = waste

        if best_slot < 0:
            best_slot = len(slot_peak)
            slot_peak.append(size_bytes)
            slot_free_after.append(last_step)
        else:
            if size_bytes > slot_peak[best_slot]:
                slot_peak[best_slot] = size_bytes
            slot_free_after[best_slot] = last_step

        assignments[nid] = ArenaAssignment(
            node_id=nid,
            slot_id=best_slot,
            size_bytes=size_bytes,
            first_step=first_step,
            last_step=last_step,
        )

    aliased_bytes = sum(slot_peak)
    return ArenaPlan(
        assignments=assignments,
        slot_sizes=tuple(slot_peak),
        unaliased_bytes=unaliased_bytes,
        aliased_bytes=aliased_bytes,
    )
