"""Startup milestones go to stderr, leaving stdout for CLI results."""

import shutil
import sys


def stage(name, detail, *, quiet=False):
    if not quiet:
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
