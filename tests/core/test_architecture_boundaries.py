"""AST-enforced architectural boundary guardrails for Ygaraty.

Ensures the core layering invariants hold across PRs:
  1. `compiler/` never imports `models/`, `serving/`, `training/`, `backends/`, or `multimodal/`.
  2. `models/` never imports `backends/` or `serving/`, and never constructs `StageImageV2Builder`.
  3. Core `checkpoints/` readers never import `backends/` or `serving/`.
  4. `compiler/stage_ir/tape_inference.py` contains zero `cfg.get("family")` branches.
  5. `ygaraty/cli.py` contains zero hardcoded model-name dispatch (uses `workload_registry`).
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "ygaraty"


def _imported_modules(path: Path) -> list[tuple[int, str]]:
    """Return `(lineno, dotted_module)` for every absolute import in `path`."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module))
    return found


def test_compiler_has_no_upward_imports() -> None:
    forbidden = (
        "ygaraty.models",
        "ygaraty.serving",
        "ygaraty.training",
        "ygaraty.backends",
        "ygaraty.multimodal",
    )
    violations: list[str] = []
    comp_dir = ROOT / "compiler"
    for path in sorted(comp_dir.rglob("*.py")):
        rel = path.relative_to(comp_dir)
        if rel.parts[0] == "legacy_packed":
            continue
        for lineno, mod in _imported_modules(path):
            if any(mod == p or mod.startswith(p + ".") for p in forbidden):
                violations.append(f"{path.relative_to(ROOT.parent)}:{lineno}: imports {mod}")
    assert not violations, "Forbidden upward imports in compiler/:\n" + "\n".join(violations)


def test_models_are_pure_tapes_with_no_backend_or_stage_builder_coupling() -> None:
    forbidden_prefixes = ("ygaraty.backends", "ygaraty.serving")
    violations: list[str] = []
    for path in sorted((ROOT / "models").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "StageImageV2Builder" in text:
            violations.append(
                f"{path.relative_to(ROOT.parent)}: references StageImageV2Builder directly"
            )
        for lineno, mod in _imported_modules(path):
            if any(mod == p or mod.startswith(p + ".") for p in forbidden_prefixes):
                violations.append(f"{path.relative_to(ROOT.parent)}:{lineno}: imports {mod}")
    assert not violations, "Architectural violations in models/:\n" + "\n".join(violations)


def test_core_checkpoint_readers_have_no_backend_coupling() -> None:
    # `source.py`, `preparation.py`, and `chat_template.py` bridge download/bundle/serving helpers.
    bridge_files = {"source.py", "preparation.py", "chat_template.py"}
    forbidden_prefixes = ("ygaraty.backends", "ygaraty.serving")
    violations: list[str] = []
    for path in sorted((ROOT / "checkpoints").glob("*.py")):
        if path.name in bridge_files:
            continue
        for lineno, mod in _imported_modules(path):
            if any(mod == p or mod.startswith(p + ".") for p in forbidden_prefixes):
                violations.append(f"{path.relative_to(ROOT.parent)}:{lineno}: imports {mod}")
    assert not violations, "Core checkpoint readers must stay backend-neutral:\n" + "\n".join(
        violations
    )


def test_tape_inference_has_no_model_family_branches() -> None:
    ti = (ROOT / "compiler" / "stage_ir" / "tape_inference.py").read_text(encoding="utf-8")
    assert 'cfg.get("family")' not in ti
    assert "cfg.get('family')" not in ti


def test_cli_uses_workload_registry_instead_of_hardcoded_models() -> None:
    cli_src = (ROOT / "cli.py").read_text(encoding="utf-8")
    for model_slug in ("muse-glimmer", "pascal-mini", "qwen4"):
        assert model_slug not in cli_src, f"Hardcoded model slug {model_slug!r} found in ygaraty/cli.py"
