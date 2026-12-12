"""Startup milestones go to stderr, leaving stdout for CLI results."""

import shutil
import sys
from contextlib import contextmanager
from contextvars import ContextVar

_compact = ContextVar("compact_run", default=False)


@contextmanager
def run_progress(model):
    """Keep downloads visible, but omit routine startup milestones."""
    token = _compact.set([model])
    _line(f"Loading {model}…")
    try:
        yield
    finally:
        finish_progress()
        _compact.reset(token)


def _line(text):
    if sys.stderr.isatty():
        width = max(1, shutil.get_terminal_size().columns - 3)
        print("\r\033[K  " + text[:width], end="", file=sys.stderr, flush=True)
    else:
        print("  " + text, file=sys.stderr, flush=True)


def finish_progress():
    active = _compact.get()
    if active:
        if sys.stderr.isatty():
            print("\r\033[K", end="", file=sys.stderr, flush=True)
        active.clear()


def finish_transfer():
    if sys.stderr.isatty() and not _compact.get():
        print(file=sys.stderr, flush=True)


def stage(name, detail, *, quiet=False, download=False):
    active = _compact.get()
    if not quiet and active and sys.stderr.isatty():
        label = "Starting model" if name == "Server" else detail
        _line(f"{active[0]} · {label}")
    elif not quiet and (download or not active):
        print(f"  {name} · {detail}", file=sys.stderr, flush=True)


def transfer(done, total, rate):
    """Update a single terminal line. Redirected logs get completion only."""
    if not sys.stderr.isatty():
        return
    if total:
        fraction = min(done / total, 1)
        filled = int(16 * fraction)
        bar = "#" * filled + "-" * (16 - filled)
        eta = f" · {max(0, total - done) / rate / 1e6:.0f}s left" if rate else ""
        line = f"[{bar}] {fraction:4.0%} · {done/1e9:.2f}/{total/1e9:.2f} GB"
    else:
        line, eta = f"{done/1e9:.2f} GB", ""
    width = max(1, shutil.get_terminal_size().columns - 1)
    text = f"  {line} · {rate:.1f} MB/s{eta}"
    print("\r" + text[:width].ljust(width), end="", file=sys.stderr, flush=True)
