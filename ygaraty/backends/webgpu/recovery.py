"""Replay managed launches or ask a live SSH supervisor to repair links."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from . import daemon


def fingerprint(profiles):
    return hashlib.sha256(
        json.dumps(profiles, sort_keys=True).encode()
    ).hexdigest()


def recipe(argv, job):
    # Never persist inline credentials, signed downloads or private invites.
    if not argv or argv[0] not in ("run", "launch"):
        return None
    if any(
        re.search(
            r"(?i)://|[?#&](key|owner)=|"
            r"--[^=]*(password|secret|credential|api-key|access-token)",
            arg,
        )
        for arg in argv
    ):
        return None
    profiles = (job.get("profiles") or [job["profile"]]) if job else []
    return dict(
        argv=list(argv), cwd=os.getcwd(), profiles=fingerprint(profiles)
    )


def resolve(active, target):
    if (
        target
        and target not in active
        and not any(
            target in (str(row.get("port")), str(row.get("pid")))
            for row in active.values()
        )
    ):
        failed = daemon.failed_sessions()
        if target in failed:
            return failed[target]
        matches = [
            row for row in failed.values() if str(row["port"]) == target
        ]
        if matches:
            return max(matches, key=lambda row: row.get("started_at", 0))
    return daemon._resolve_target(active, target)


def requested():
    state = os.environ.get("YGARATY_BACKGROUND_STATE")
    if state:
        try:
            Path(state).with_suffix(".reconnect").unlink()
            return True
        except FileNotFoundError:
            pass
    return False


def restart(entry, live):
    from . import remotes

    saved = entry.get("restart")
    if (
        not saved
        or not saved["argv"]
        or saved["argv"][0] not in ("run", "launch")
    ):
        raise ValueError("No safe launch recipe. Rerun the original command.")
    names = entry["remote"].split(",") if entry.get("remote") else []
    profiles = [remotes.lookup(name) for name in names]
    if fingerprint(profiles) != saved["profiles"]:
        raise ValueError(
            "SSH profile changed. Review it and rerun the original command."
        )
    if not Path(saved["cwd"]).is_dir():
        raise ValueError("Original working directory is missing.")
    for profile in profiles:
        report = remotes.probe(profile)
        remotes.check_runtime(
            report,
            "run" if entry.get("coordinator") == "remote" else "join",
            split=len(names) > 1,
        )
        if not report["native"]:
            raise ValueError("Remote native toolchain unavailable.")
    env = os.environ.copy()
    if len(names) > 1:
        env["YGARATY_SPLIT_RESTART"] = entry["workspace"]
        stages = daemon.current_session(entry).get("stages", [])
        if len(stages) == len(names) and all(stage.get("layers") for stage in stages):
            env["YGARATY_SPLIT_RANGES"] = json.dumps([stage["layers"] for stage in stages])
    if live:
        if not entry.get("identity"):
            raise ValueError(
                "Cannot verify the original process. Stop and launch manually."
            )
        daemon._stop_entry(entry)
        daemon.unregister_session(entry["id"])
    print(f"Restarting {entry['id']}", flush=True)
    result = subprocess.run(
        [sys.executable, "-m", "ygaraty", *saved["argv"]],
        cwd=saved["cwd"],
        env=env,
    )
    if result.returncode:
        daemon.record_failure(entry)
        raise ValueError("Relaunch failed. Check the launch error and retry.")


def run(args):
    active = daemon.load_sessions()
    if getattr(args, "all", False):
        entries = list(active.values())
        if not entries:
            print("No running background sessions.")
    else:
        entries = [resolve(active, args.target)]
    failed = False
    for entry in entries:
        live = entry["id"] in active
        try:
            if args.command == "reconnect":
                if not entry.get("remote"):
                    raise ValueError(
                        "Only SSH sessions can reconnect. Use ygaraty restart."
                    )
                if live:
                    if not entry.get("restart") or not entry.get("state_file"):
                        raise ValueError(
                            "Relaunch this session to enable reconnect."
                        )
                    Path(entry["state_file"]).with_suffix(".reconnect").touch(
                        mode=0o600
                    )
                    print(
                        f"Requested. Check ygaraty status {entry['id']}"
                    )
                    continue
            restart(entry, live)
        except (OSError, ValueError) as error:
            print(f"{entry['id']}: {error}", file=sys.stderr)
            failed = True
    return int(failed)
