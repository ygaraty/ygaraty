"""Reproducible kernel profiler and benchmark harness for Ygaraty.

Provides:
- ``FIXTURE_REGISTRY`` & ``@register_fixture`` for deterministic, versioned
  kernel and multimodal benchmark fixtures.
- ``MetalKernelProfiler`` for hardware-timed single-kernel roofline measurements
  and per-dispatch ``StageImageV2`` GPU profiling.
- ``run_kernel_suite``, ``run_vision_suite``, ``compare_reports`` for JSON and
  Markdown benchmark reporting and before/after regression tracking.
"""

from .fixtures import (
    FIXTURE_REGISTRY,
    BenchFixture,
    get_fixture,
    list_fixtures,
    make_deterministic_png,
    register_fixture,
)
from .harness import (
    compare_reports,
    format_compare_markdown,
    format_compare_table,
    format_markdown,
    format_table,
    run_kernel_suite,
    run_vision_suite,
)
from .profiler import MetalKernelProfiler, collect_environment, profile_vision_mmproj

__all__ = [
    "BenchFixture",
    "FIXTURE_REGISTRY",
    "MetalKernelProfiler",
    "collect_environment",
    "compare_reports",
    "format_compare_markdown",
    "format_compare_table",
    "format_markdown",
    "format_table",
    "get_fixture",
    "list_fixtures",
    "make_deterministic_png",
    "profile_vision_mmproj",
    "register_fixture",
    "run_kernel_suite",
    "run_vision_suite",
]
