"""Unified workload registry for model pull and launch dispatch.

Replaces hardcoded `if model == ...` branches in `ygaraty/cli.py` and
`ygaraty/serving/launch.py` with a clean, extensible registry.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WorkloadEntry:
    name: str
    aliases: tuple[str, ...]
    family: str
    pull_handler: Callable[[list[str]], int] | None = None
    launch_handler: Callable[..., Any] | None = None
    tape_builder: str | None = None
    legacy_runner: str | None = None


_WORKLOADS: list[WorkloadEntry] = []


def register_workload(entry: WorkloadEntry) -> WorkloadEntry:
    """Register a workload entry (replacing any previous entry with the same name)."""
    _WORKLOADS[:] = [w for w in _WORKLOADS if w.name != entry.name]
    _WORKLOADS.append(entry)
    return entry


def list_workloads() -> tuple[WorkloadEntry, ...]:
    _ensure_builtins()
    return tuple(_WORKLOADS)


def resolve_workload(
    model: str | None = None, *, family: str | None = None
) -> WorkloadEntry | None:
    """Look up a registered workload by model alias or resolved checkpoint family."""
    _ensure_builtins()
    key = (model or "").strip().lower()
    fam = (family or "").strip().lower()
    for entry in _WORKLOADS:
        if key and key in entry.aliases:
            return entry
    if fam:
        for entry in _WORKLOADS:
            if entry.family == fam:
                return entry
    return None


def resolve_pull_handler(model: str) -> Callable[[list[str]], int] | None:
    entry = resolve_workload(model)
    return entry.pull_handler if entry is not None else None


def resolve_launch_handler(
    model: str | None = None, *, family: str | None = None
) -> Callable[..., Any] | None:
    entry = resolve_workload(model, family=family)
    return entry.launch_handler if entry is not None else None


def resolve_tape_builder(
    model: str | None = None, *, family: str | None = None
) -> Callable[..., Any] | None:
    """Resolve the canonical ShapeTape builder callable for a registered workload."""
    import importlib

    entry = resolve_workload(model, family=family)
    if entry is None or not entry.tape_builder:
        return None
    mod_name, fn_name = entry.tape_builder.rsplit(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


_INITIALIZED = False


def _ensure_builtins() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return
    _INITIALIZED = True

    def _launch_qwen4(args: Any, **kwargs: Any) -> Any:
        from ygaraty.backends.native.qwen4_launch import run

        return run(args, **kwargs)

    def _pull_muse(extra_args: list[str]) -> int:
        from ygaraty.backends.native.engines.muse_glimmer_runner import (
            pull_muse_glimmer_nvfp4,
        )

        pull_muse_glimmer_nvfp4(include_drafter="--no-drafter" not in extra_args)
        return 0

    def _launch_muse(args: Any, **_kwargs: Any) -> Any:
        from ygaraty.backends.native.engines.muse_launch import run

        return run(args)

    def _pull_pascal(_extra_args: list[str]) -> int:
        from ygaraty.backends.native.engines.pascal_runner import (
            pull_pascal_mini_base,
        )

        pull_pascal_mini_base()
        return 0

    def _launch_pascal(args: Any, **_kwargs: Any) -> Any:
        from ygaraty.backends.native.engines.pascal_launch import run

        return run(args)

    register_workload(
        WorkloadEntry(
            name="qwen4",
            aliases=("qwen4", "qwen4-35b-a3b"),
            family="qwen4",
            pull_handler=None,
            launch_handler=_launch_qwen4,
            tape_builder="ygaraty.models.qwen.qwen4_tape:build_qwen4_tape",
            legacy_runner="ygaraty/backends/native/agent/qwen4_worker.c",
        )
    )
    register_workload(
        WorkloadEntry(
            name="muse-glimmer",
            aliases=(
                "muse-glimmer",
                "muse-glimmer-1.5-30b-nvfp4",
                "meta-models/muse-glimmer-1.5-30b-nvfp4",
            ),
            family="muse_glimmer",
            pull_handler=_pull_muse,
            launch_handler=_launch_muse,
            tape_builder="ygaraty.models.muse_glimmer_tape:build_muse_glimmer_tape",
            legacy_runner="ygaraty/backends/native/engines/muse_glimmer_runner.py",
        )
    )
    register_workload(
        WorkloadEntry(
            name="pascal-mini-base",
            aliases=(
                "pascal-mini",
                "pascal-mini-base",
                "aspaslabs/pascal-mini-base",
            ),
            family="pascal_rlm",
            pull_handler=_pull_pascal,
            launch_handler=_launch_pascal,
            tape_builder="ygaraty.models.pascal_tape:build_pascal_tape",
            legacy_runner="ygaraty/backends/native/engines/pascal_runner.py",
        )
    )
