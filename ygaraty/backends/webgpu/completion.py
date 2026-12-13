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
    return [
        name for name, row in model_registry.load().models.items() if row.hf
    ]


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
    if (pending and pending.dest == "remote") or (
        command == "remote" and args and args[0] in {"check", "remove"} and not positional and not prefix.startswith("-")
    ):
        from .remotes import profiles

        return [name for name in profiles() if name not in args]
    if pending:
        if pending.dest in {"model", "model_id"}:
            return _models()
        if pending.choices:
            return list(map(str, pending.choices))
        return []
    options = _options(parser)
    if prefix.startswith("-"):
        return list(options)
    items = list(nested)
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            items.extend(action.choices)
    if not positional:
        if command in {"run", "launch", "bench", "pull"} or (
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
        if command in {"open", "stop", "logs", "connect", "status", "restart", "reconnect"}:
            items.extend(
                sid
                for sid, row in daemon.load_sessions(prune=False).items()
                if isinstance(row, dict) and daemon._is_alive(row.get("pid"))
            )
    return items or list(options)


def candidates(argv):
    """Only emit plain tokens, never session URLs, keys or shell code."""
    if not argv:
        return []
    prefix, *words = argv
    return sorted(
        {
            value
            for value in _suggest(prefix, words)
            if value.startswith(prefix)
            and re.fullmatch(r"[a-zA-Z0-9_./+-]+", value)
        }
    )
