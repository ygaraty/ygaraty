"""Named, credential-free launch settings for managed runs."""

import argparse
import copy
import json
import re
import tempfile
from pathlib import Path

from . import daemon, remotes

# Only these fields may cross from a launch into a saved profile.
FIELDS = (
    "model",
    "quant",
    "remote",
    "coordinator",
    "context",
    "generate",
    "slots",
    "backend",
    "mode",
    "vision_placement",
    "splits",
)
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}")


def add_parser(commands):
    group = commands.add_parser(
        "profile", help="Save and reuse run settings with run @NAME"
    )
    actions = group.add_subparsers(dest="action", required=True)
    save = actions.add_parser(
        "save",
        help="Save a running session or define settings for MODEL",
        description="Provide MODEL or --from TARGET. With neither, use the matching managed session or select one.",
    )
    save.add_argument("name")
    save.add_argument("model_pos", metavar="MODEL", nargs="?")
    save.add_argument(
        "--from",
        dest="target",
        metavar="TARGET",
        help="Copy settings from a session",
    )
    save.add_argument(
        "--replace", action="store_true", help="Replace an existing profile"
    )
    for action in commands.choices["run"]._actions:
        if action.dest in FIELDS:
            option = copy.copy(action)
            option.default = argparse.SUPPRESS
            save._add_action(option)
    listing = actions.add_parser(
        "list", help="List saved run settings without connecting"
    )
    listing.add_argument("--json", action="store_true")


def folder():
    return remotes.profile_path().parent / "profiles"


def path_for(name):
    if not NAME.fullmatch(name):
        raise ValueError(
            "Use a profile name of 1–63 letters, digits, dots, underscores or hyphens, starting with a letter or digit"
        )
    return folder() / (name + ".json")


def names():
    return sorted(
        p.stem for p in folder().glob("*.json") if NAME.fullmatch(p.stem)
    )


def settings(args):
    data = {
        field: getattr(args, field)
        for field in FIELDS
        if getattr(args, field, None) is not None
    }
    for key, planned in (
        ("context", "planned_context"),
        ("generate", "planned_tokens"),
    ):
        if getattr(args, planned, None) is not None:
            data.setdefault(key, getattr(args, planned))
    if isinstance(data.get("remote"), str):
        data["remote"] = [data["remote"]]
    return data


def check_fields(data, parser):
    """Treat stored JSON as data, never as an argv fragment."""
    if (
        not isinstance(data, dict)
        or not data.get("model")
        or set(data).difference(FIELDS)
    ):
        raise ValueError(
            "Invalid run profile. Save it again with profile save NAME --replace"
        )
    actions = {a.dest: a for a in parser._actions}
    for key, value in data.items():
        action = actions[key]
        if key == "remote":
            valid = (
                isinstance(value, list)
                and 1 <= len(value) <= 26
                and all(
                    isinstance(n, str)
                    and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", n)
                    for n in value
                )
            )
        elif action.type is int:
            valid = type(value) is int and value > 0
        elif action.choices:
            valid = value in action.choices
        else:
            valid = (
                isinstance(value, str)
                and value.isprintable()
                and not value.startswith(("-", "@"))
            )
            if valid and key == "model":
                valid = not re.search(r"[?#&=@]|://", value)
            elif valid and key == "quant":
                valid = re.fullmatch(r"[a-zA-Z0-9_.+-]+", value)
            elif valid and key == "splits":
                valid = re.fullmatch(r"auto|\d+(,\d+)+", value)
        if not valid:
            raise ValueError(
                f"Invalid profile setting {key}. Use plain model names, paths and SSH profile names only."
            )


def read(name, parser):
    path = path_for(name)
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        raise ValueError(
            f"Unknown profile @{name}. Run 'ygaraty profile list'."
        ) from None
    except (ValueError, OSError):
        raise ValueError(
            f"Cannot read profile @{name}. Save it again with --replace."
        ) from None
    check_fields(data, parser)
    return data


def options(data):
    flags = []
    for field, value in data.items():
        if field == "model":
            continue
        for item in value if field == "remote" else [value]:
            flags.append(f"--{field.replace('_', '-')}={item}")
    return flags


def validate(args):
    from . import managed, split_run
    from ygaraty.checkpoints.source import parse_model_ref
    from .preview import _identity

    ref = parse_model_ref(args.model)
    if ref.kind == "registry":
        record, *_ = _identity(args.model, args.quant)
        args.model = args.model.lower()
        if args.mode == "vision" and "image" not in record.modalities:
            raise ValueError(f"{args.model} does not support vision")
    elif ref.kind in ("local_file", "local_dir"):
        args.model = ref.target
        args.quant = args.quant or ref.quant
    workers = args.remote or []
    for name in workers:
        remotes.lookup(name)
    if len(workers) > 1:
        split_run.validate(args)
        return
    if not workers and args.coordinator == "remote":
        raise ValueError("Select an SSH worker with --remote NAME")
    if args.splits and workers:
        raise ValueError("--splits requires multiple SSH workers")
    if (
        not 1 <= args.slots <= 16
        or args.context is not None
        and args.context < 1
    ):
        raise ValueError("Choose a positive context and 1–16 slots")
    context, tokens = managed.limits(args)
    if args.model.lower() in remotes.QWEN4_NAMES:
        if not 2048 <= context <= 131072 or args.slots not in (1, 2, 4):
            raise ValueError(
                "Qwen4 needs 2048–131072 context tokens and 1, 2 or 4 slots"
            )
        if not 1 <= tokens <= max(8192, context):
            raise ValueError("Invalid Qwen4 output limit")
    elif not 0 < tokens < context:
        raise ValueError("Require 0 < --generate < --context")


def expand(argv, args, parser):
    ref = args.model_pos
    data = read(ref[1:], parser)
    # Materialize once so a later profile edit cannot change a detached
    # child or a restart. Explicit worker lists replace saved ones as a unit.
    if args.remote:
        data.pop("remote", None)
    expanded = list(argv)
    expanded[expanded.index(ref)] = data["model"]
    return ["run", *options(data), *expanded[1:]]


def from_session(args, parser):
    sessions = daemon.load_sessions()
    target = args.target or (args.name if args.name in sessions else None)
    entry = daemon._resolve_target(sessions, target)
    recipe = entry.get("restart") or {}
    argv = recipe.get("argv", [])
    if not argv or argv[0] != "run":
        raise ValueError("No reusable run settings. Provide MODEL explicitly.")
    saved = parser.parse_args(argv[1:])
    if (
        saved.remote_model
        or saved.bundle
        or saved.bundle_url
        or saved.checkpoint
        or saved.gguf != "model.gguf"
    ):
        raise ValueError(
            "This session uses custom model sources. Provide MODEL explicitly."
        )
    data = dict(recipe.get("settings") or settings(saved))
    data["model"] = entry["model"]
    if entry.get("remote"):
        data["remote"] = entry["remote"].split(",")
    if not Path(data["model"]).is_absolute() and "/" in data["model"]:
        local = Path(recipe.get("cwd", ".")) / data["model"]
        if local.exists():
            data["model"] = str(local.resolve())
    return data


def run(args, parser):
    if args.action == "list":
        rows = {name: read(name, parser) for name in names()}
        if args.json:
            print(json.dumps(rows, indent=2))
        elif not rows:
            print("No saved profiles. Try ygaraty profile save NAME MODEL")
        else:
            for name, row in rows.items():
                print(
                    f"  @{name} · {row['model']} · {', '.join(row.get('remote', [])) or 'local'}"
                )
                flags = options(
                    {
                        k: v
                        for k, v in row.items()
                        if k != "remote" and v != "auto"
                    }
                )
                if flags:
                    print("    " + " ".join(flags))
        return 0
    path = path_for(args.name)
    if path.exists() and not args.replace:
        raise ValueError(
            f"Profile @{args.name} already exists. Use --replace to overwrite it."
        )
    data = settings(args)
    if args.model_pos:
        if "model" in data:
            raise ValueError("Choose either MODEL or --model")
        data["model"] = args.model_pos
    if "model" not in data:
        data = from_session(args, parser) | data
    elif args.target:
        raise ValueError("Choose either MODEL or --from TARGET")
    check_fields(data, parser)
    launch = parser.parse_args([data["model"], *options(data)])
    launch.model = launch.model_pos
    validate(launch)
    data = settings(launch)
    check_fields(data, parser)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False
    ) as out:
        json.dump(data, out, indent=2)
        out.write("\n")
    temp = Path(out.name)
    try:
        if args.replace:
            temp.replace(path)
        else:
            path.hardlink_to(temp)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved @{args.name} · ygaraty run @{args.name}")
    return 0
