"""Inspect local run directories and remove only reviewed Ygaraty artifacts."""

import json
import os
import re
import stat
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from . import cache_peer, daemon
from .cache_clear import display, size


def add_parser(commands):
    group = commands.add_parser(
        "workspace", help="Inspect or clear local runs"
    )
    actions = group.add_subparsers(dest="action", required=True)
    listing = actions.add_parser(
        "list", help="Show local workspaces and shared bytes"
    )
    clear = actions.add_parser(
        "clear", help="Remove local workspaces, including keys and state"
    )
    scope = clear.add_mutually_exclusive_group()
    scope.add_argument(
        "target",
        nargs="?",
        help="MODEL or MODEL/WORKSPACE from workspace list",
    )
    scope.add_argument(
        "--all",
        action="store_true",
        help="Select all local workspaces (default)",
    )
    mode = clear.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="Preview without deleting"
    )
    mode.add_argument(
        "--yes", "-y", action="store_true", help="Confirm without prompting"
    )
    for action in (listing, clear):
        action.add_argument(
            "--json",
            action="store_true",
            help="Print machine-readable results",
        )


# Only remove known output paths. An extra file protects the whole workspace.
ARTIFACT = re.compile(
    r"bootstrap\.json|run-record\.txt|\.remote-model\.lock|"
    r"(?:coordinator/)?(?:keys/(?:(?:owner|contributor)\.key|contributor\.url)|ygaraty\.log|"
    r"\.toba-session\.json|state/[0-9a-f]+/(?:session\.log|contributors\.sqlite(?:-wal|-shm)?))|"
    r"\.lan/(?:cert\.pem|key\.pem|address)|\.gguf-meta/(?:config|tokenizer|tokenizer_config)\.json|"
    r"(?:remote-)?model/(?:bundle\.json|tokenizer\.json|\.remote-bundle\.json|\.source\.json|"
    r"pieces/[a-f0-9]{64}\.bin|selftest/(?:input-\d+\.bin|expected-\d+\.npy))"
)


FOLDER = re.compile(
    r"coordinator|(?:coordinator/)?(?:keys|state(?:/[0-9a-f]+)?)|"
    r"\.lan|\.gguf-meta|(?:remote-)?model(?:/pieces|/selftest)?"
)


def directories(path):
    for child in sorted(path.iterdir()):
        if stat.S_ISDIR(child.lstat().st_mode) and not child.is_mount():
            yield child


class Entry(NamedTuple):
    identity: tuple[int, int]
    links: int
    size: int
    changed: int
    modified: int
    directory: bool


def snapshot(path):
    """Record identities, including directory changes, without following links."""
    entries = {}
    pending = [path]
    protected = False
    while pending:
        item = pending.pop()
        info = item.lstat()
        directory = stat.S_ISDIR(info.st_mode)
        entries[item] = Entry(
            (info.st_dev, info.st_ino),
            info.st_nlink,
            info.st_size,
            info.st_ctime_ns,
            info.st_mtime_ns,
            directory,
        )
        relative = item.relative_to(path).as_posix()
        if (
            directory
            and not item.is_mount()
            and (item == path or FOLDER.fullmatch(relative))
        ):
            pending.extend(item.iterdir())
        elif not stat.S_ISREG(info.st_mode) or not ARTIFACT.fullmatch(
            relative
        ):
            protected = True
    return entries, protected


def inventory(root, target):
    if root.is_symlink() or root == root.parent:
        raise ValueError("Choose a real workspace root instead of a symlink.")
    rows, plan = [], {}
    if root.exists():
        for model in directories(root):
            for path in directories(model):
                name = path.relative_to(root).as_posix()
                if target is not None and target not in (model.name, name):
                    continue
                # Both current and legacy coordinator layouts.
                if not any(
                    not base.is_symlink()
                    and not (base / "keys").is_symlink()
                    and all(
                        (base / "keys" / key).is_file()
                        for key in ("owner.key", "contributor.key")
                    )
                    for base in (path, path / "coordinator")
                ):
                    continue
                entries, protected = snapshot(path)
                files = [
                    entry for entry in entries.values() if not entry.directory
                ]
                rows.append(
                    dict(
                        id=name,
                        protected=protected,
                        bytes=sum(f.size for f in files),
                        shared_bytes=sum(f.size for f in files if f.links > 1),
                    )
                )
                if not protected:
                    plan.update(entries)
    if target is not None and not rows:
        raise ValueError(
            "Unknown workspace. Choose an ID from ygaraty workspace list."
        )
    return rows, plan


def reclaimable(plan):
    counts = Counter(
        entry.identity for entry in plan.values() if not entry.directory
    )
    sizes = {
        entry.identity: entry.size
        for entry in plan.values()
        if not entry.directory and counts[entry.identity] == entry.links
    }
    return sum(sizes.values())


def remove_reviewed(plan):
    # A directory can be swapped after confirmation. Anchor each operation
    # to the reviewed parent inode and never recurse into unreviewed content.
    for path, entry in reversed(plan.items()):
        if os.unlink in os.supports_dir_fd and os.rmdir in os.supports_dir_fd:
            fd = os.open(
                path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            )
            try:
                info = os.fstat(fd)
                if (
                    path.parent in plan
                    and (info.st_dev, info.st_ino)
                    != plan[path.parent].identity
                ):
                    raise ValueError(
                        "Workspace directory changed. Cleanup stopped."
                    )
                info = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
                if (info.st_dev, info.st_ino) != entry.identity:
                    raise ValueError(
                        "Workspace entry changed. Cleanup stopped."
                    )
                operation = os.rmdir if entry.directory else os.unlink
                operation(path.name, dir_fd=fd)
            finally:
                os.close(fd)
        elif entry.directory:
            path.rmdir()
        else:
            path.unlink()


def check_idle():
    try:
        busy = (
            any(
                daemon._is_alive(row.get("pid"))
                for row in daemon.load_sessions(prune=False).values()
            )
            or cache_peer.busy()
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise ValueError(
            "Cannot verify local activity. Nothing removed."
        ) from error
    if busy:
        raise ValueError(
            "Ygaraty is busy. Stop local jobs before clearing workspaces."
        )


def run(args):
    from .managed import launch_lock

    clear = args.action == "clear"
    if clear and args.json and not (args.dry_run or args.yes):
        raise ValueError("Use --dry-run or --yes with workspace clear --json.")
    root = Path(os.environ.get("YGARATY_WORKSPACE_ROOT") or "runs").absolute()
    target = args.target if clear else None
    rows, plan = inventory(root, target)
    estimate = reclaimable(plan)
    count = sum(not row["protected"] for row in rows)
    result = dict(root=str(root), workspaces=rows, reclaimable_bytes=estimate)
    if clear and count:
        check_idle()
    if not args.json:
        print(f"Local workspaces · {display(root)}")
        for row in rows:
            note = (
                " · skipped (unknown files or links)"
                if row["protected"]
                else ""
            )
            print(
                f"  {display(row['id'])} · {size(row['bytes'])} · {size(row['shared_bytes'])} shared{note}"
            )
        print(f"{count} eligible · {size(estimate)} estimated reclaimable")
    if clear:
        result.update(removed=0, dry_run=args.dry_run)
        if args.dry_run:
            if not args.json:
                print("Dry run · nothing removed.")
        elif count:
            if not args.yes:
                if not sys.stdin.isatty():
                    raise ValueError(
                        "Use --dry-run to review or --yes to confirm."
                    )
                try:
                    answer = input(
                        f"Remove {count} workspaces including API keys, state and logs? [y/N] "
                    )
                except EOFError:
                    answer = ""
                if answer.strip().lower() not in ("y", "yes"):
                    print("Cancelled. Nothing removed.")
                    return 0
            with launch_lock():
                check_idle()
                if inventory(root, target) != (rows, plan):
                    raise ValueError(
                        "Workspaces changed. Review the preview again."
                    )
                remove_reviewed(plan)
            result["removed"] = count
            if not args.json:
                print(
                    f"Removed {count} workspaces · {size(estimate)} estimated space reclaimed"
                )
    if args.json:
        print(json.dumps(result))
    return int(clear and count != len(rows))
