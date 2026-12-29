"""StageImageV2 lowerer for recurrent weight-tied sparse MoE ShapeTapes.

Delegates directly to the generic op-registry lowerer (`op_registry.lower_registered_tape`)
with real `ArenaPlan` buffer aliasing.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..op_registry import lower_registered_tape


def lower_recurrent_moe_tape(
    tape,
    manifest: Mapping[str, Any],
    *,
    first: int = 0,
    last: int | None = None,
    context: int | None = None,
) -> dict[str, Any]:
    """Lower any recurrent-MoE ShapeTape via the op-registry + arena aliaser."""
    return lower_registered_tape(
        tape,
        manifest,
        first=first,
        last=last,
        context=context,
    )
