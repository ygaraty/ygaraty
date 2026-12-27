"""One CLI for the public compiler, training library and WebGPU server."""

import sys
from difflib import get_close_matches


WELCOME = """Ygaraty · Run AI models on your own hardware

Get started with ygaraty COMMAND
  doctor               Check local hardware or use --remote NAME
  models               Browse available models
  run [MODEL]          Run a model locally or on one or more SSH workers

Try it
  ygaraty run s5-nano
  ygaraty run s5-nano --dry-run
  ygaraty run s5-nano --open-chat

Share compute
  launch MODEL         Add --workers N to coordinate N workers
  join [URL]           Contribute your GPU to a session"""

HELP = """Manage models
  models info NAME     Show the source, quantization and validation
  pull MODEL           Download GGUF weights
  ls                   List cached models
  cache                Inspect disk usage or use cache clear --dry-run
  rm TARGET            Remove a model from Ygaraty's cache

Manage sessions
  workspace            List or clear local run workspaces
  history              List, inspect or repeat previous model runs
  profile              Save run settings and reuse them with run @NAME
  remote               Manage, check and update SSH workers
  ps                   List sessions, --watch live or show --failed
  open [TARGET]        Open chat or use --copy for the private link
  doctor --all         Check SSH workers or use --session TARGET
  diagnose --export    Save a redacted diagnostic report
  logs [TARGET]        Show logs, --errors or --follow live output
  switch [TARGET] MODEL  Replace a session and wait on the same port
  restart [TARGET]     Relaunch a session or --all running sessions
  reconnect [TARGET]   Recover an SSH session
  stop [TARGET]        Stop a background session
  status [URL]         Check server readiness and worker statistics
  toba                 Open the macOS Tobá client for a session
  api [TARGET]         Show API details or copy the endpoint or key
  connect [TARGET]     Print client setup examples

Serve and develop
  serve                Start a server without terminal chat
  contribute [URL]     Same as join
  init --directory DIR  Create owner and contributor keys
  model                Inspect, prepare or validate a local bundle
  bench [SUBCOMMAND]   Kernel profiler & reproducible benchmarks (list, kernels, vision, compare, MODEL)
  compile              Export a saved Tape plan
  train                Run DiLoCo training
  update               Update Ygaraty and keep your workspaces
  completion SHELL     Print Bash, Zsh or Fish completions

Use ygaraty COMMAND --help for options or ygaraty --version for the version."""


def suggestion(value, choices):
    matches = get_close_matches(value, choices, n=1, cutoff=0.72)
    return f" Did you mean '{matches[0]}'?" if matches else ""


def package_version():
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("ygaraty")
    except PackageNotFoundError:
        # A source checkout can run directly without an installed distribution.
        import tomllib
        from pathlib import Path

        project = Path(__file__).resolve().parents[1] / "pyproject.toml"
        return tomllib.loads(project.read_text())["project"]["version"]


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args in (["-h"], ["--help"]):
        print(WELCOME)
        print()
        print(HELP if args else "Run ygaraty --help for all commands.")
        return 0
    if args == ["--version"]:
        print(f"ygaraty {package_version()}")
        return 0
    if len(args) == 1 and args[0].startswith("--"):
        hint = suggestion(args[0], ["--version", "--help"])
        print(f"ygaraty: unknown option {args[0]!r}.{hint} Run 'ygaraty --help'.", file=sys.stderr)
        return 2
    if args[0] == "toba":
        from ygaraty.desktop import main as desktop

        return desktop(args[1:])
    if args[0] == "update":
        from ygaraty.update import main as update

        return update(args[1:])

    if args and args[0] == "train":
        from ygaraty.training.__main__ import main as train

        return train(args[1:])
    if args and args[0] == "compile":
        from ygaraty.compiler.export import main as compile_plan

        return compile_plan(args[1:])
    if args and args[0] == "bench" and (
        len(args) == 1 or args[1] in ("list", "kernels", "vision", "compare", "-h", "--help")
    ):
        from ygaraty.bench.cli import main as bench_main

        return bench_main(args[1:])
    if len(args) >= 2 and args[0] in ("pull", "run") and args[1] in (
        "muse-glimmer-1.5-30b-nvfp4",
        "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
    ):
        from pathlib import Path
        from ygaraty.models.muse_glimmer_runner import main as muse_main, pull_muse_glimmer_nvfp4

        if args[0] == "pull":
            pull_muse_glimmer_nvfp4(include_drafter="--no-drafter" not in args[2:])
            return 0
        default_dir = Path.home() / ".cache" / "ygaraty" / "models" / "Muse-Glimmer-1.5-30B-NVFP4"
        if not (default_dir / "model.safetensors.index.json").is_file():
            pull_muse_glimmer_nvfp4(default_dir, include_drafter=True)
        return muse_main(["serve", "--model-dir", str(default_dir), *args[2:]])
    try:
        from ygaraty.backends.webgpu.cli import main as server
    except ModuleNotFoundError as error:
        if error.name != "numpy":
            raise
        print(
            "Ygaraty requires NumPy. Activate the Ygaraty environment or install "
            "the package with 'python -m pip install .' from the checkout.",
            file=sys.stderr,
        )
        return 1

    if args[0] == "_complete":
        from ygaraty.backends.webgpu.completion import candidates

        for value in candidates(args[1:]):
            print(value)
        return 0
    return server(args)
