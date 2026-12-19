"""Startup milestones go to stderr, leaving stdout for CLI results."""

import os
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_compact = ContextVar("compact_run", default=False)


class _Spinner:
    """One writer for the entire terminal startup line, including transfers."""

    def __init__(self, label):
        self.label = label
        self.text = f"Loading {label}…"
        self.stop = threading.Event()
        self.thread = None

    def animate(self):
        started = time.monotonic()
        frames = "◜◝◞◟"
        tick = 0
        while not self.stop.is_set():
            elapsed = int(time.monotonic() - started)
            _line(
                f"✳ Ygaraty {frames[tick % len(frames)]} {self.text} · {elapsed}s"
            )
            tick += 1
            self.stop.wait(0.13)


def interactive():
    return sys.stderr.isatty() and os.environ.get("TERM") != "dumb"


@contextmanager
def run_progress(model):
    spinner = _Spinner(model)
    token = _compact.set(spinner)
    try:
        if interactive():
            spinner.thread = threading.Thread(
                target=spinner.animate, daemon=True
            )
            spinner.thread.start()
        else:
            _line(spinner.text)
        yield
    finally:
        finish_progress()
        _compact.reset(token)


def _line(text):
    if interactive():
        width = max(1, shutil.get_terminal_size().columns - 3)
        print("\r\033[K  " + text[:width], end="", file=sys.stderr, flush=True)
    else:
        print("  " + text, file=sys.stderr, flush=True)


def finish_progress():
    active = _compact.get()
    if active and not active.stop.is_set():
        active.stop.set()
        if active.thread:
            active.thread.join()
            print("\r\033[K", end="", file=sys.stderr, flush=True)


def finish_transfer():
    if interactive() and not _compact.get():
        print(file=sys.stderr, flush=True)


def _publish(label):
    """Only send public milestones and numeric transfer progress to the waiting CLI."""
    state = os.environ.get("YGARATY_BACKGROUND_STATE")
    if state:
        path = Path(state).with_suffix(".progress")
        try:
            path.write_text(label)
        except OSError:
            pass  # An optional progress display cannot block model loading.


def stage(name, detail, *, quiet=False, download=False):
    if quiet:
        return
    if name in {"Model", "Source", "Weights", "Workspace", "Server", "Worker"}:
        _publish(
            {
                "Workspace": "preparing workspace",
                "Worker": "waiting for worker and warmup",
                "Server": "starting server",
            }.get(name, "resolving weights")
        )
    active = _compact.get()
    if active and interactive():
        active.text = f"{active.label} · {detail}"
    elif download or not active:
        print(f"  {name} · {detail}", file=sys.stderr, flush=True)


def transfer(done, total, rate):
    """Update a single terminal line. Redirected logs get completion only."""
    if not sys.stderr.isatty():
        if total and os.environ.get("YGARATY_BACKGROUND_STATE"):
            percent = min(100, int(100 * done / total))
            if getattr(transfer, "percent", None) != percent:
                transfer.percent = percent
                _publish(f"download {percent}% · {rate:.1f} MB/s")
        return
    if total:
        fraction = min(done / total, 1)
        filled = int(16 * fraction)
        bar = "#" * filled + "-" * (16 - filled)
        eta = (
            f" · {max(0, total - done) / rate / 1e6:.0f}s left" if rate else ""
        )
        line = (
            f"[{bar}] {fraction:4.0%} · {done / 1e9:.2f}/{total / 1e9:.2f} GB"
        )
    else:
        line, eta = f"{done / 1e9:.2f} GB", ""
    width = max(1, shutil.get_terminal_size().columns - 1)
    text = f"  {line} · {rate:.1f} MB/s{eta}"
    active = _compact.get()
    if active:
        active.text = text.strip()
        return
    print(
        "\r" + text[:width].ljust(width), end="", file=sys.stderr, flush=True
    )
