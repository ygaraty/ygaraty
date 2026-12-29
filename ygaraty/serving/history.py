"""Private run ledger. Store typed counters and profile fields, never argv or responses."""

import json
import math
import os
import re
import sqlite3
import sys
import time
import uuid
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

from . import daemon, profiles


def add_parser(commands):
    parser = commands.add_parser(
        "history", help="Inspect or repeat previous model runs"
    )
    parser.add_argument(
        "action",
        choices=("list", "show", "rerun", "clear"),
        nargs="?",
        default="list",
    )
    parser.add_argument("run_id", nargs="?", metavar="RUN_ID")
    parser.add_argument("--model", help="Filter by model")
    parser.add_argument("--remote", help="Filter by SSH worker name")
    parser.add_argument(
        "--json", action="store_true", help="Print list or details as JSON"
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm clearing completed run records",
    )
    parser.add_argument(
        "--terminal-chat",
        action="store_true",
        help="Chat with a rerun on SSH workers",
    )


def path():
    state = os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state"
    return Path(state) / "ygaraty" / "runs.sqlite3"


@contextmanager
def database():
    file = path()
    file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(
        file, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600
    )
    os.close(fd)
    with closing(sqlite3.connect(file, timeout=1)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS runs (
            id TEXT PRIMARY KEY, started REAL NOT NULL, ended REAL,
            state TEXT NOT NULL, pid INTEGER NOT NULL, settings TEXT NOT NULL,
            replay INTEGER NOT NULL, metrics TEXT NOT NULL DEFAULT '{}')""")
        yield db


def safe_settings(args):
    values = profiles.settings(args)
    if getattr(args, "planned_quant", None):
        values["quant"] = args.planned_quant
    model = values.get("model", "")
    # Keep registry names and HF identifiers, never local paths or signed URLs.
    custom = any(
        getattr(args, k, None)
        for k in ("checkpoint", "bundle", "bundle_url", "remote_model")
    )
    if (
        not isinstance(model, str)
        or not re.fullmatch(
            r"[\w][\w.+-]*(?:/[\w][\w.+-]*)?(?::[\w.+-]+)?", model
        )
        or model.lower().endswith(".gguf")
    ):
        values["model"] = "custom"
        custom = True
    if isinstance(model, str) and model and Path(model.split(":")[0]).exists():
        values["model"] = "custom"
        custom = True
    for key in (
        "quant",
        "backend",
        "coordinator",
        "mode",
        "vision_placement",
        "splits",
    ):
        value = values.get(key)
        if value is not None and not re.fullmatch(r"[\w.,+-]+", str(value)):
            del values[key]
            custom = True
    if any(not profiles.NAME.fullmatch(n) for n in values.get("remote", [])):
        values.pop("remote")
        custom = True
    replay = (
        not custom
        and getattr(args, "command", None) == "run"
        and getattr(args, "contributors", 1) == 1
        and getattr(args, "gguf", "model.gguf") == "model.gguf"
    )
    return values, replay


def begin(args, pid, run_id=None):
    if os.getenv("YGARATY_NO_HISTORY"):
        return None
    run_id = run_id or uuid.uuid4().hex[:12]
    try:
        values, replay = safe_settings(args)
        backends = getattr(args, "planned_backends", [])
        initial = (
            {"backends": backends}
            if backends and all(b in BACKENDS for b in backends)
            else {}
        )
        with database() as db:
            db.execute(
                "INSERT INTO runs(id,started,state,pid,settings,replay,metrics) VALUES(?,?,?,?,?,?,?)",
                (
                    run_id,
                    time.time(),
                    "starting",
                    pid,
                    json.dumps(values),
                    replay,
                    json.dumps(initial),
                ),
            )
        return run_id
    except (OSError, sqlite3.Error, ValueError, TypeError):
        print(
            "Run history unavailable. Check the local state directory.",
            file=sys.stderr,
        )
        return None


def finish(run_id, reason):
    if not run_id:
        return
    try:
        with database() as db:
            db.execute(
                "UPDATE runs SET state=?, ended=? WHERE id=? AND ended IS NULL",
                (reason, time.time(), run_id),
            )
    except (OSError, sqlite3.Error):
        print("Could not finalize run history.", file=sys.stderr)


@contextmanager
def foreground(args):
    if (
        getattr(args, "prepare_only", False)
        or os.getenv("YGARATY_BACKGROUND_STATE")
        or os.getenv("YGARATY_DISCOVERY_STATE")
    ):
        yield
        return
    args.history_id = begin(args, os.getpid())
    reason = "failed"
    try:
        yield
        reason = "stopped"
    except KeyboardInterrupt:
        reason = "interrupted"
        raise
    finally:
        finish(args.history_id, reason)


BACKENDS = ("metal", "vulkan", "webgpu", "cuda", "cpu", "opencl", "deno")


def metrics(details):
    stats = details.get("stats") or {}
    fields = {
        "tokens": stats.get("total_tokens"),
        "prompt_tokens": stats.get("prompt_tokens"),
        "generated_tokens": stats.get("generated_tokens"),
        "ttft_s": (stats.get("ttft_s") or {}).get("average"),
        "tokens_per_s": (stats.get("tokens_per_s") or {}).get("average"),
        "context": details.get("context_tokens"),
        "generate": details.get("max_output_tokens"),
    }
    result = {
        k: v
        for k, v in fields.items()
        if type(v) in (float, int) and math.isfinite(v) and v >= 0
    }
    workers = details.get("workers")
    if isinstance(workers, list):
        peaks = []
        backends = []
        for worker in workers:
            peak = worker.get("gpuPeakBytes") or worker.get("gpu_peak_bytes")
            if type(peak) is int and peak > 0:
                peaks.append(peak)
            labels = re.findall(
                "[a-z]+", str(worker.get("backend", "")).lower()
            )
            backend = next((name for name in labels if name in BACKENDS), None)
            if backend:
                backends.append(backend)
            allocated = worker.get("allocated_bytes")
            if type(allocated) is int and allocated > 0:
                result["allocated_bytes"] = (
                    result.get("allocated_bytes", 0) + allocated
                )
        if peaks:
            result["peak_gpu_bytes"] = max(peaks)
        if backends:
            result["backends"] = backends
    return result


class Monitor:
    """Reuse the supervisor's status poll and only write changed samples."""

    def __init__(self, args=None, *, run_id=None):
        self.id = (
            run_id
            or getattr(args, "history_id", None)
            or os.getenv("YGARATY_RUN_ID")
        )
        self.last = None
        self.quant = getattr(args, "planned_quant", None) or getattr(
            args, "quant", None
        )

    def update(self, info):
        if not self.id:
            return
        try:
            values = metrics(info.get("details") or info)
            if isinstance(self.quant, str) and re.fullmatch(
                r"[\w.+-]+", self.quant
            ):
                values["quant"] = self.quant
            state = info.get("state")
            if state not in (
                "ready",
                "loading",
                "reconnecting",
                "unavailable",
            ):
                state = "loading"
            if self.last == (state, values):
                return
            sample = (state, values.copy())
            with database() as db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute(
                    "SELECT metrics FROM runs WHERE id=? AND ended IS NULL",
                    (self.id,),
                ).fetchone()
                if not row:
                    return
                old = json.loads(row[0])
                if "peak_gpu_bytes" in old:
                    values["peak_gpu_bytes"] = max(
                        old["peak_gpu_bytes"], values.get("peak_gpu_bytes", 0)
                    )
                db.execute(
                    "UPDATE runs SET state=?, metrics=? WHERE id=? AND ended IS NULL",
                    (state, json.dumps(old | values), self.id),
                )
            self.last = sample
        except (
            OSError,
            sqlite3.Error,
            ValueError,
            AttributeError,
            TypeError,
            OverflowError,
        ):
            return


def entries(args):
    if not path().exists():
        return []
    with database() as db:
        rows = db.execute(
            "SELECT * FROM runs ORDER BY started DESC"
            if not args.run_id
            else "SELECT * FROM runs WHERE id=?",
            () if not args.run_id else (args.run_id,),
        ).fetchall()
        result = []
        for row in rows:
            settings = json.loads(row["settings"])
            if args.model and settings["model"].lower() != args.model.lower():
                continue
            if args.remote and args.remote not in settings.get("remote", []):
                continue
            end = row["ended"]
            state = row["state"]
            if end is None and not daemon._is_alive(row["pid"]):
                state = "unexpected_exit"
                end = time.time()
                db.execute(
                    "UPDATE runs SET state=?, ended=? WHERE id=? AND ended IS NULL",
                    (state, end, row["id"]),
                )
            result.append(
                dict(
                    id=row["id"],
                    started_at=row["started"],
                    ended_at=end,
                    duration_s=round(
                        max(0, (end or time.time()) - row["started"]), 2
                    ),
                    state=state,
                    settings=settings,
                    metrics=json.loads(row["metrics"]),
                    rerunnable=bool(row["replay"]),
                )
            )
        return result


def line(item):
    settings = item["settings"]
    data = item["metrics"]
    workers = "+".join(settings.get("remote", [])) or "local"
    start = datetime.fromtimestamp(item["started_at"]).strftime(
        "%Y-%m-%d %H:%M"
    )
    quant = data.get("quant") or settings.get("quant")
    model = settings["model"] + (" " + quant if quant else "")
    return (
        f"{item['id']}  {start}  {model}  {workers}  "
        f"{item['state']}  {item['duration_s']:g}s  {data.get('tokens', '–')} tokens"
    )


def show(item):
    data = item["settings"] | item["metrics"]

    def field(label, value):
        print(f"  {label:<18} {value}")

    if item["ended_at"]:
        field(
            "Ended",
            datetime.fromtimestamp(item["ended_at"]).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
        )
    for key in (
        "coordinator",
        "context",
        "generate",
        "slots",
        "mode",
        "vision_placement",
        "splits",
    ):
        if key in data:
            field(key.replace("_", " ").capitalize(), data[key])
    field(
        "Backend",
        " → ".join(data.get("backends", [])) or data.get("backend", "auto"),
    )
    if "prompt_tokens" in data and "generated_tokens" in data:
        field(
            "Tokens",
            f"{data['prompt_tokens']:,} prompt · {data['generated_tokens']:,} generated",
        )
    if "ttft_s" in data:
        field("Avg first token", f"{data['ttft_s']:.3f} s")
    if "tokens_per_s" in data:
        field("Avg decode", f"{data['tokens_per_s']:.1f} tok/s")
    for key, label in (
        ("allocated_bytes", "Worker allocation"),
        ("peak_gpu_bytes", "Peak per worker"),
    ):
        if key in data:
            field(label, f"{data[key] / 2**30:.2f} GiB")
    field("Rerunnable", "yes" if item["rerunnable"] else "no")


def run(args, parser):
    action = args.action
    if (action in ("show", "rerun")) != bool(args.run_id):
        raise ValueError("Use history show RUN_ID or history rerun RUN_ID.")
    if (args.remote or args.model) and action != "list":
        raise ValueError("Filters only apply to history list.")
    if (
        (args.yes and action != "clear")
        or (args.terminal_chat and action != "rerun")
        or (args.json and action not in ("show", "list"))
    ):
        raise ValueError("Check ygaraty history --help for valid options.")
    try:
        rows = entries(args)
        if action == "clear":
            if not args.yes and (
                not sys.stdin.isatty()
                or input("Clear all finished run records? [y/N] ")
                .strip()
                .lower()
                not in ("y", "yes")
            ):
                print("History unchanged. Use history clear --yes to confirm.")
                return 0
            with database() as db:
                deleted = db.execute(
                    "DELETE FROM runs WHERE ended IS NOT NULL"
                ).rowcount
            print(f"Cleared {deleted} finished runs.")
            return 0
    except sqlite3.Error as error:
        raise ValueError("Cannot read the run history database.") from error
    if args.run_id and not rows:
        raise ValueError("Unknown run ID. Use ygaraty history.")
    if action == "rerun":
        from . import cli

        item = rows[0]
        if not item["rerunnable"]:
            raise ValueError(
                "Custom sources and launch sessions require a new explicit command."
            )
        settings = item["settings"]
        profiles.check_fields(settings, parser)
        if (
            not re.fullmatch(
                r"[\w][\w.+-]*(?:/[\w][\w.+-]*)?(?::[\w.+-]+)?",
                settings["model"],
            )
            or Path(settings["model"].split(":")[0]).exists()
        ):
            raise ValueError(
                "A local path shadows this model. Use an explicit run command."
            )
        for field in ("quant", "context", "generate"):
            if field not in settings and item["metrics"].get(field):
                settings[field] = item["metrics"][field]
        profiles.check_fields(settings, parser)
        argv = [
            "run",
            "--model=" + settings["model"],
            *profiles.options(settings),
        ]
        if args.terminal_chat:
            argv.append("--terminal-chat")
        return cli.main(argv)
    if args.json:
        print(json.dumps(rows[0] if args.run_id else rows, indent=2))
    elif not rows:
        print("No matching runs.")
    else:
        for item in rows:
            print(line(item))
            if args.run_id:
                show(item)
    return 0
