"""Generate shell hooks from CLI parsers and read-only local state."""

import argparse
import re

from . import daemon, model_registry, models_cache

SCRIPTS = {
    "bash": r"""_ygaraty() {
    local item
    COMPREPLY=()
    while IFS= read -r item; do
        COMPREPLY+=("$item")
    done < <(ygaraty _complete "${COMP_WORDS[COMP_CWORD]}" \
        "${COMP_WORDS[@]:1:COMP_CWORD-1}")
}
complete -o default -F _ygaraty ygaraty""",
    "zsh": r"""_ygaraty() {
    local -a items previous
    previous=()
    (( CURRENT > 2 )) && previous=("${(@)words[2,CURRENT-1]}")
    items=("${(@f)$(ygaraty _complete "$PREFIX" "${previous[@]}")}")
    if [[ -n $items[1] ]]; then
        compadd -- "${items[@]}"
    else
        _files
    fi
}
compdef _ygaraty ygaraty""",
    "fish": r'''function __ygaraty_complete
    set -l words (commandline -opc)
    ygaraty _complete "$(commandline -ct)" $words[2..-1]
end
complete -c ygaraty -a "(__ygaraty_complete)"''',
}

CORE = {
    "toba": "desktop",
    "train": "training.__main__",
    "compile": "compiler.export",
    "update": "update",
}


def _models():
    names = [
        name for name, row in model_registry.load().models.items() if row.hf
    ]
    try:
        names.extend(
            name
            for _, _, name, _, _ in models_cache.cached_groups()
            if "/" in name
        )
    except OSError:
        pass  # Registry suggestions still work with an inaccessible cache.
    return names


def _options(parser):
    return {
        option: action
        for option, action in parser._option_string_actions.items()
        if action.help != argparse.SUPPRESS
    }


def _suggest(prefix, words):
    from .cli import build_parser

    _, commands = build_parser()
    if not words:
        return [
            *(name for name in commands.choices if name != "bootstrap"),
            *CORE,
            "--help",
            "--version",
        ]
    command, *args = words
    nested = []
    if command in CORE:
        from importlib import import_module

        module = CORE[command]
        if command == "train":
            nested = ["serve", "lan"]
            if args and args[0] in nested:
                module = (
                    "training.launch"
                    if args.pop(0) == "serve"
                    else "training.lan"
                )
                nested = []
        parser = import_module("ygaraty." + module).build_parser()
    else:
        parser = commands.choices.get(command)
    if parser is None:
        return []
    positional = []
    pending = None
    for word in args:
        if pending:
            pending = None
            continue
        if word.startswith("-"):
            option, sep, _ = word.partition("=")
            action = _options(parser).get(option)
            if action and not sep and action.nargs != 0:
                pending = action
            continue
        sub = next(
            (
                a
                for a in parser._actions
                if isinstance(a, argparse._SubParsersAction)
            ),
            None,
        )
        if sub and word in sub.choices:
            parser = sub.choices[word]
        else:
            positional.append(word)
    if (pending and pending.dest in {"remote", "fits"}) or (
        command == "remote"
        and args
        and args[0] in {"check", "remove", "update"}
        and not positional
        and not prefix.startswith("-")
    ):
        from .remotes import profiles

        used = {
            value
            for i, value in enumerate(args)
            if i and args[i - 1] == "--remote"
        }
        used.update(
            a.split("=", 1)[1] for a in args if a.startswith("--remote=")
        )
        choices = [name for name in profiles() if name not in used]
        return ["local", *choices] if pending and pending.dest == "fits" else choices
    if pending:
        if command == "doctor" and pending.dest == "session":
            return [*daemon.load_sessions(prune=False), *daemon.failed_sessions()]
        if command == "profile" and pending.dest == "target":
            return [sid for sid, row in daemon.load_sessions(prune=False).items()
                    if daemon._is_alive(row.get("pid"))]
        if command == "open" and pending.dest == "peer":
            return [sid for sid, row in daemon.load_sessions(prune=False).items()
                    if sid not in positional and str(row.get("port")) not in positional
                    and daemon._is_alive(row.get("pid"))]
        if pending.dest in {"model", "model_id"}:
            return _models()
        if pending.choices:
            return list(map(str, pending.choices))
        return []
    options = _options(parser)
    if prefix.startswith("-"):
        return list(options)
    items = list(nested)
    if command == "history" and not positional:
        items.extend(["list", "show", "rerun", "clear"])
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            items.extend(action.choices)
    if command in {"run", "switch"} and prefix.startswith("@"):
        from .profiles import names
        return ["@" + name for name in names()]
    if command == "profile" and "save" in args and len(positional) == 1:
        items.extend(_models())
    if not positional or (command == "switch" and len(positional) == 1):
        if command in {"switch", "run", "launch", "bench", "pull"} or (
            command == "models" and "info" in args
        ):
            items.extend(_models())
        if command == "completion":
            items.extend(SCRIPTS)
        if command == "rm":
            items.extend(
                name
                for origin, _, name, _, _ in models_cache.cached_groups()
                if origin != "hf-hub"
            )
        if not positional and command in {
            "open",
            "stop",
            "logs",
            "api",
            "switch",
            "connect",
            "status",
            "restart",
            "reconnect",
        }:
            for sid, row in daemon.load_sessions(prune=False).items():
                if not isinstance(row, dict) or not daemon._is_alive(
                    row.get("pid")
                ):
                    continue
                if command == "reconnect" and not row.get("remote"):
                    continue
                items.append(sid)
                if isinstance(row.get("port"), int):
                    items.append(str(row["port"]))
            if command in {"restart", "reconnect", "logs"}:
                items.extend(
                    sid
                    for sid, row in daemon.failed_sessions().items()
                    if command != "reconnect" or row.get("remote")
                )
    return items or list(options)


def candidates(argv):
    """Only emit plain tokens, never session URLs, keys or shell code."""
    if not argv:
        return []
    prefix, *words = argv
    if (
        prefix.startswith("--remote=")
        and words
        and words[0] in {"run", "doctor"}
    ):
        suffix = prefix.split("=", 1)[1]
        return [
            "--remote=" + item
            for item in candidates([suffix, *words, "--remote"])
        ]
    return sorted(
        {
            value
            for value in _suggest(prefix, words)
            if value.startswith(prefix)
            and re.fullmatch(r"@?[a-zA-Z0-9_./+-]+", value)
        }
    )
