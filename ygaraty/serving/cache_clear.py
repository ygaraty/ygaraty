"""Plan bulk cache cleanup before asking for confirmation."""

import json
import re
import subprocess
import sys

from . import cache_peer, daemon, remotes


def inspect_host(name, confirm=None):
    try:
        # A reconnecting worker may appear idle to its own process table.
        for row in daemon.load_sessions(prune=False).values():
            if daemon._is_alive(row.get("pid")) and (
                name is None or name in (row.get("remote") or "").split(",")
            ):
                return {"skipped": "Active managed session. Check ygaraty ps."}
        if name is None:
            return cache_peer.clean(confirm)
        proc = subprocess.run(
            remotes.ssh(remotes.lookup(name), cleanup=True),
            input=json.dumps({"confirm": confirm}),
            capture_output=True,
            check=True,
            text=True,
            timeout=120 if confirm else 30,
        )
        result = json.loads(proc.stdout)
        if not isinstance(result, dict):
            raise ValueError
        if result.get("skipped"):
            return {
                "skipped": "Worker busy or cache changed. Check ygaraty remote list."
            }
        if not re.fullmatch("[a-f0-9]{64}", result["token"]) or not isinstance(
            result["groups"], dict
        ):
            raise ValueError
        for group in [result, *result["groups"].values()]:
            if not all(
                type(group[key]) is int and group[key] >= 0
                for key in ("bytes", "files")
            ):
                raise ValueError
        if confirm and (
            result["token"] != confirm
            or not all(
                type(result[key]) is int and result[key] >= 0
                for key in ("removed", "removed_bytes")
            )
        ):
            raise ValueError
        return result
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        subprocess.SubprocessError,
    ):
        if confirm:
            return {
                "error": "Could not verify removal. Preview again before retrying."
            }
        return {
            "skipped": "Cannot verify cache or running jobs. Check SSH and permissions."
        }


def size(n):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


def label(name):
    return "Local" if name is None else f"Remote {name}"


def display(value):
    return "".join(c if c.isprintable() else "?" for c in str(value))


def files(count):
    return f"{count} file" if count == 1 else f"{count} files"


def preview(name, row):
    title = display(label(name))
    if "files" in row:
        title += f" · {size(row['bytes'])} · {files(row['files'])}"
    print(title)
    if row.get("skipped"):
        print("  Skipped · " + display(row["skipped"]))
        return
    for group, item in row["groups"].items():
        print(
            f"  {size(item['bytes']):>12}  {display(group)} · {files(item['files'])}"
        )
    for note in row.get("notes", []):
        print(f"  Skipped · {display(note)}")
    if not row["files"]:
        print("  No eligible cache files.")


def run(args):
    if args.resume:
        raise ValueError("Choose cache --resume or cache clear separately.")
    if args.json and not (args.dry_run or args.yes):
        raise ValueError("Use --dry-run or --yes with cache clear --json.")
    if args.remote is not None:
        remotes.lookup(args.remote)
    names = [args.remote]
    if args.all:
        names.extend(sorted(remotes.profiles()))
    rows = {name: inspect_host(name) for name in names}
    total = sum(row.get("bytes", 0) for row in rows.values())
    count = sum(row.get("files", 0) for row in rows.values())
    if not args.json:
        print("Cache cleanup · preview")
        for name, row in rows.items():
            preview(name, row)
        print(f"Estimated space · {size(total)} across {files(count)}")
        print(
            "Kept · workspaces, keys, profiles, history and shared Hugging Face cache"
        )
    if not args.dry_run and count:
        if not args.yes:
            if not sys.stdin.isatty():
                raise ValueError(
                    "Nothing removed. Use --dry-run to review or --yes to confirm."
                )
            try:
                answer = input(
                    f"Remove {files(count)} from the listed caches? [y/N] "
                )
            except EOFError:
                answer = ""
            if answer.strip().lower() not in ("y", "yes"):
                print("Cancelled. Nothing removed.")
                return 0
        for name, row in rows.items():
            if not row.get("files"):
                continue
            result = inspect_host(name, row["token"])
            row.update(result)
            if not args.json:
                message = row.get("error") or row.get("skipped")
                print(
                    f"{display(label(name))} · removed {files(row.get('removed', 0))} · {size(row.get('removed_bytes', 0))}"
                )
                if message:
                    print("  " + display(message))
    removed = sum(row.get("removed", 0) for row in rows.values())
    removed_bytes = sum(row.get("removed_bytes", 0) for row in rows.values())
    if args.json:
        print(
            json.dumps(
                dict(
                    dry_run=args.dry_run,
                    files=count,
                    estimated_bytes=total,
                    removed=removed,
                    removed_bytes=removed_bytes,
                    hosts=[
                        dict(
                            remote=name,
                            **{k: v for k, v in row.items() if k != "token"},
                        )
                        for name, row in rows.items()
                    ],
                ),
                indent=2,
            )
        )
    elif args.dry_run:
        print("Dry run · nothing removed.")
    else:
        print(
            f"Removed {files(removed)} · {size(removed_bytes)} estimated space reclaimed"
        )
    return int(
        any(row.get("skipped") or row.get("error") for row in rows.values())
    )
