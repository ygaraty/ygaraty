"""Presentation and local conversation files for the terminal client."""

import json
import os
import re
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
TOKEN = re.compile(
    r"""(?P<string>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')"""
    r"|(?P<comment>#.*|//.*)"
    r"|(?P<number>\b\d+(?:\.\d+)?\b)"
    r"|(?P<keyword>\b(?:as|async|await|break|case|class|const|continue|def|else|elif|except|export|false|False|for|from|function|if|import|in|let|new|None|null|print|return|struct|true|True|try|var|while|with|yield)\b)"
)
COLORS = {"comment": "2", "string": "32", "number": "33", "keyword": "35"}


def paint(text, code):
    return f"\033[{code}m{text}\033[0m"


class Markdown:
    """Stream prose and buffer ambiguous prefixes and code lines."""

    def __init__(self):
        self.code = False
        self.pending = ""
        self.start = True
        self.style = self.inline = ""

    def feed(self, chunk, final=False):
        self.pending += CONTROL.sub("", chunk)
        output = []
        while self.pending:
            line, newline, rest = self.pending.partition("\n")
            complete = final or newline
            if self.start:
                if not complete and re.fullmatch(r"`{1,2}|#{1,6}|[-*]", line):
                    break
                if line.startswith("```"):
                    if not complete:
                        break
                    self.code = not self.code
                    label = line[3:].strip()
                    output.append(
                        paint(
                            "─ " + (label or "code") if self.code else "─",
                            "2;36",
                        )
                    )
                    output.append(newline)
                    self.pending = rest
                    continue
                if self.code:
                    if not complete and len(line) < 4096:
                        break
                    output.append(
                        TOKEN.sub(
                            lambda m: paint(m[0], COLORS[m.lastgroup]), line
                        )
                    )
                    output.append(newline)
                    self.pending = rest
                    continue
                heading = re.match(r"^#{1,6} ", line)
                if heading:
                    self.style = "1;36"
                    line = line[heading.end() :]
                elif line.startswith(("- ", "* ")):
                    line = "• " + line[2:]
                self.start = False
            hold = ""
            if not complete and line.endswith("*") and not line.endswith("**"):
                line, hold = line[:-1], "*"
            for part in re.split(r"(`|\*\*)", line):
                if not part:
                    continue
                if part in ("`", "**") and self.inline in ("", part):
                    self.inline = "" if self.inline else part
                else:
                    style = {"`": "36", "**": "1"}.get(self.inline, self.style)
                    output.append(paint(part, style) if style else part)
            self.pending = hold + rest
            if not newline:
                break
            output.append(newline)
            self.start = True
            self.style = self.inline = ""
        return "".join(output)


def context_text(stats, limit):
    if not stats or stats.get("prompt_tokens") is None or not limit:
        return ""
    used = stats["prompt_tokens"] + stats["tokens"]
    return f"context {used:,}/{limit:,} · {max(0, limit - used):,} left"


def read_message(read, prompt):
    first = read(prompt)
    if first.strip() != "/multi":
        return first, False
    lines = []
    while True:
        line = read("… ")
        if line == "/send":
            return "\n".join(lines), True
        if line == "/cancel":
            return "", True
        lines.append(line)


def save_markdown(messages, filename):
    if not messages:
        raise ValueError("No conversation to save.")
    path = Path(filename or f"chat-{uuid.uuid4().hex[:8]}.md").expanduser()
    with os.fdopen(
        os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600),
        "w",
        encoding="utf-8",
    ) as out:
        for message in messages:
            label = "You" if message["role"] == "user" else "Ygaraty"
            out.write(f"## {label}\n\n{message['content']}\n\n")
    return path


class History:
    """Only store completed exchanges after explicit opt-in."""

    def __init__(self):
        state = os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state"
        self.root = Path(state) / "ygaraty" / "chats"
        self.enabled = False
        self.thread = None

    def files(self):
        paths = [
            p
            for p in self.root.glob("*.json")
            if re.fullmatch("[0-9a-f]{12}", p.stem)
            and not p.is_symlink()
            and p.is_file()
        ]
        return sorted(paths, key=lambda p: p.stat().st_mtime_ns, reverse=True)

    def listing(self):
        lines = [
            "History "
            + ("on" if self.enabled else "off")
            + " · /history on|off · /resume ID"
        ]
        for path in self.files():
            date = datetime.fromtimestamp(path.stat().st_mtime)
            lines.append(f"  {path.stem} · {date:%Y-%m-%d %H:%M}")
        return "\n".join(lines)

    def resume(self, identifier):
        path = next(
            (
                p
                for p in self.files()
                if not identifier or p.stem == identifier
            ),
            None,
        )
        if not path:
            raise ValueError(
                "No matching saved chat. Use /history to list chats."
            )
        messages = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(messages, list)
            or not messages
            or len(messages) % 2
            or any(
                not isinstance(m, dict)
                or set(m) != {"role", "content"}
                or m["role"] != ("user", "assistant")[i % 2]
                or not isinstance(m["content"], str)
                for i, m in enumerate(messages)
            )
        ):
            raise ValueError("Invalid saved chat.")
        # A resumed conversation branches on its next save.
        self.thread = None
        return messages

    def sync(self, messages, write):
        if not self.enabled or not messages:
            return
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.thread = self.thread or uuid.uuid4().hex[:12]
            with tempfile.NamedTemporaryFile(
                dir=self.root, mode="w", delete=False
            ) as out:
                tmp = Path(out.name)
                try:
                    json.dump(messages, out)
                    out.close()
                    tmp.replace(self.root / (self.thread + ".json"))
                finally:
                    tmp.unlink(missing_ok=True)
        except OSError as error:
            self.enabled = False
            write(f"History disabled. {error}")
