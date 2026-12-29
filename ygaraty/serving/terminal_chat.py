"""Interactive chat in the launch terminal through this server's local API.

It uses the same OpenAI-compatible endpoint and owner key as the browser chat
page, so admission, queuing and errors behave identically. Blocking reads and
requests run in daemon threads. Ctrl-C interrupts an active reply and stops
the server when the prompt is waiting for input.
"""

import asyncio
import json
import os
import signal
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import daemon
from .session_view import worker_status, workers_text
from .terminal_tools import (
    CONTROL,
    History,
    Markdown,
    context_text,
    read_message,
    save_markdown,
)

HELP = """Type a message and press Enter. Commands:
  /multi   enter multiple lines, then /send or /cancel on its own line
  /model   show the current model and context
  /switch  list running sessions, /switch TARGET or /switch home starts fresh
  /copy    copy the last reply
  /save    export Markdown to a new file (optional path)
  /history list saved chats, /history on or off toggles local autosave
  /resume  restore the latest chat or /resume ID to choose one
  /new     start a new conversation (also /reset or /clear)
  /undo    remove the last exchange from this conversation
  /retry   resend the last failed or interrupted message
  /last    show detailed timing and token counts for the last answer
  /metrics toggle the summary after each answer
  /links   show the private web chat link and API details
  /stats   show this session's tokens, speed and chats
  /net     show the links between workers (WebRTC or relay)
  /quit    stop the original server (also /exit)
  Ctrl-C   interrupt a reply, or stop the server at the prompt
  /help    show this list
  Ctrl-D   close only this prompt; the server keeps running"""
ROUTES = {
    "relay": "relay",
    "direct": "WebRTC",
    "private": "WebRTC, TURN only",
}


def local_base(host, port, *, secure=False):
    """Loopback URL for this server, even when it listens on all addresses."""
    if host in {"", "0.0.0.0", "::"}:
        host = "127.0.0.1"
    if ":" in host:
        host = f"[{host}]"
    return f"{'https' if secure else 'http'}://{host}:{port}"


def own_server_opener():
    """urlopen for this process's own loopback HTTPS server (--lan).

    Its certificate is self-signed; the request never leaves this machine.
    """
    import ssl

    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE

    def opener(request, timeout):
        return urlopen(request, timeout=timeout, context=context)

    return opener


def stream_reply(
    base,
    key,
    messages,
    conversation,
    on_text,
    opener=urlopen,
    clock=None,
    *,
    include_usage=False,
):
    """Send one chat request, pass streamed text to on_text, time it.

    Returns the answer and stats: time to first token, completion tokens
    (the server's usage count when present), total seconds and the decode
    rate after the first token.
    """
    clock = clock or time.perf_counter
    request = Request(
        base + "/v1/chat/completions",
        data=json.dumps(
            {
                "messages": messages,
                "conversation_id": conversation,
                "stream": True,
                **(
                    {"stream_options": {"include_usage": True}}
                    if include_usage
                    else {}
                ),
            }
        ).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
    )
    answer, finished, chunks, usage = [], False, 0, None
    started = clock()
    first = None
    with opener(request, timeout=600) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            if not data:
                continue
            chunk = json.loads(data)
            if chunk.get("error"):
                raise ValueError(
                    chunk["error"].get("message") or "Request failed"
                )
            usage = chunk.get("usage") or usage
            choice = (chunk.get("choices") or [{}])[0]
            text = (choice.get("delta") or {}).get("content") or ""
            if text:
                if first is None:
                    first = clock()
                chunks += 1
                answer.append(text)
                on_text(text)
            if choice.get("finish_reason"):
                finished = True
    if not finished:
        raise ValueError("Response interrupted")
    ended = clock()
    tokens = (usage or {}).get("completion_tokens") or chunks
    return "".join(answer), {
        "ttft": None if first is None else first - started,
        "tokens": tokens,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "seconds": ended - started,
        # Decode rate after the first token, so TTFT does not dilute it.
        "rate": (tokens - 1) / (ended - first)
        if first is not None and tokens > 1 and ended > first
        else None,
    }


def in_daemon_thread(function, *args):
    """Run a blocking call without holding up interpreter shutdown."""
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def settle(result, error):
        if future.done():
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(result)

    def target():
        try:
            result = function(*args)
        except BaseException as error:  # delivered to the awaiting task
            outcome = (None, error)
        else:
            outcome = (result, None)
        try:
            loop.call_soon_threadsafe(settle, *outcome)
        except RuntimeError:
            if not loop.is_closed():
                raise

    threading.Thread(target=target, daemon=True).start()
    return future


def format_stats(stats):
    parts = []
    if stats.get("ttft") is not None:
        parts.append(f"TTFT {stats['ttft']:.2f} s")
    count = stats["tokens"]
    parts.append(f"{count} token" + ("" if count == 1 else "s"))
    if stats.get("rate"):
        parts.append(f"{stats['rate']:.1f} tok/s")
    return " · ".join(parts)


def stage_links(status):
    """One entry per worker link (A→B, …), deduplicated across both ends."""
    stages = (status or {}).get("stages") or []
    names = [s.get("stage", str(i)) for i, s in enumerate(stages)]
    seen, links = set(), []
    for index, stage in enumerate(stages):
        for link in stage.get("links") or []:
            peer = link.get("peer")
            if not isinstance(peer, int) or not 0 <= peer < len(names):
                continue
            pair = tuple(sorted((index, peer)))
            if pair in seen:
                continue
            seen.add(pair)
            links.append((f"{names[pair[0]]}→{names[pair[1]]}", link))
    return links


def link_text(name, link, detail=False):
    text = (
        f"{name} {link.get('state') or ('open' if link.get('open') else '?')}"
    )
    if link.get("local") or link.get("remote"):
        text += f" {link.get('local', '?')}/{link.get('remote', '?')}"
    if link.get("protocol"):
        text += f" {link['protocol']}"
    if link.get("rttMs") is not None:
        text += f" rtt {link['rttMs']:g} ms"
    if detail:
        for key, label in (
            ("relayProtocol", "TURN via"),
            ("openedMs", "opened in ms"),
            ("relinks", "relinks"),
            ("bytesSent", "bytes sent"),
            ("bytesReceived", "bytes received"),
            ("dropped", "dropped"),
        ):
            if link.get(key) is not None:
                text += f", {label} {link[key]}"
    return text


def network_summary(status, detail=False):
    """Route and WebRTC link state from the session status, or None."""
    if not status:
        return None
    if (status.get("roster") or {}).get("required") == 1:
        # One worker runs every layer: nothing travels between workers.
        return "Route: one worker, no links to report" if detail else None
    route = ROUTES.get(status.get("network"), status.get("network") or "?")
    links = stage_links(status)
    if not links:
        if status.get("network") not in (None, "relay"):
            route += ": no links reported yet" if detail else ", links pending"
        return f"Route: {route}" if detail else route
    texts = [link_text(name, link, detail) for name, link in links]
    if detail:
        return "\n".join([f"Route: {route}", *(f"  {t}" for t in texts)])
    return f"{route}: " + "; ".join(texts)


def session_details(base, key, opener=urlopen):
    """This server's session status (state plus `details`), or None."""
    request = Request(
        base + "/v1/session", headers={"Authorization": f"Bearer {key}"}
    )
    try:
        with opener(request, timeout=5) as response:
            data = json.loads(response.read() or b"{}")
    except (HTTPError, URLError, OSError, ValueError):
        return None
    details = data.get("details") if isinstance(data, dict) else None
    return details if isinstance(details, dict) else None


def _number(value):
    return "–" if value is None else f"{value:,}"


def _connectivity(details):
    if details.get("network"):
        return details["network"]
    return {
        "relay": "relay",
        "direct": "WebRTC",
        "private_turn": "WebRTC (TURN only)",
    }.get(details.get("route"), details.get("route") or "–")


def bar_text(details):
    """One status line: state, tokens, speed, TTFT, context, chats, network."""
    if not details:
        return "Ygaraty · server unavailable"
    stats = details.get("stats") or {}
    state = details.get("state")
    if state == "ready":
        state_text = "ready"
    else:
        need = details.get("workers_required")
        state_text = (
            f"waiting for workers ({details.get('workers_ready') or 0}/{need})"
            if need
            else str(state or "?")
        )
    rate = (stats.get("tokens_per_s") or {}).get("average")
    ttft = (stats.get("ttft_s") or {}).get("average")
    parts = [
        f"Ygaraty {details.get('model') or ''}".rstrip(),
        state_text,
        f"{_number(stats.get('total_tokens'))} tokens",
        "avg " + ("–" if rate is None else f"{rate:.1f} tok/s"),
        "TTFT " + ("–" if ttft is None else f"{ttft:.2f} s"),
        f"context {_number(details.get('context_tokens'))}",
        f"{_number(stats.get('active_requests'))}/"
        f"{_number(details.get('slots'))} chats",
    ]
    rows = details.get("workers")
    workers = str(rows) if isinstance(rows, int) else workers_text(rows)
    if workers:
        parts.append(f"workers {workers}")
    parts.append(_connectivity(details))
    return " · ".join(parts)


def stats_text(details):
    """The /stats answer: several lines, for any output."""
    if not details:
        return "Session status unavailable."
    stats = details.get("stats") or {}
    requests = stats.get("requests") or {}
    rate = stats.get("tokens_per_s") or {}
    ttft = stats.get("ttft_s") or {}

    def seconds(value):
        return "–" if value is None else f"{value:.2f} s"

    def speed(value):
        return "–" if value is None else f"{value:.1f} tok/s"

    lines = [
        bar_text(details),
        f"  Tokens: {_number(stats.get('prompt_tokens'))} prompt + "
        f"{_number(stats.get('generated_tokens'))} generated",
        f"  Decode speed: average {speed(rate.get('average'))}, "
        f"best {speed(rate.get('best'))}; last minute "
        f"{stats.get('throughput_tokens_per_s', 0):g} tok/s",
        f"  Time to first token: average {seconds(ttft.get('average'))}, "
        f"best {seconds(ttft.get('best'))}",
        f"  Answers: {requests.get('completed', 0)} completed, "
        f"{requests.get('failed', 0)} failed, "
        f"{requests.get('cancelled', 0)} cancelled; "
        f"most chats at once {stats.get('peak_active_requests', 0)}",
    ]
    if isinstance(details.get("workers"), list):
        for worker in details["workers"]:
            lines.append("  " + worker_line(worker))
    return "\n".join(lines)


def worker_line(worker):
    """'Worker B: downloading 45%; coordinator connected; A: direct udp'."""
    stage, state = worker_status(worker)
    if state == "downloading":
        state += f" {worker.get('percent', 0):.0f}%"
    elif state == "waiting":
        state = "waiting for someone to open the link"
    text = f"Worker {stage}: {state}"
    peak = worker.get("gpuPeakBytes") or worker.get("gpu_peak_bytes")
    budget = worker.get("memory_budget_bytes")
    if peak:
        text += f" · {peak / 2**30:.2f} GiB peak GPU allocation"
    elif worker.get("allocated_bytes"):
        text += (
            f" · {worker['allocated_bytes'] / 2**30:.2f} GiB allocated at load"
        )
    elif budget:
        text += f" · {budget / 2**30:.2f} GiB worker budget"
    if worker.get("coordinator") == "late":
        text += (
            "; coordinator late (last heard "
            f"{worker.get('heartbeat_age_s', 0):.0f} s ago)"
        )
    elif worker.get("coordinator"):
        text += "; coordinator connected"
    links = worker.get("links")
    if links:
        described = []
        for link in links:
            words = [link.get("path") or link.get("state") or "?"]
            if link.get("protocol"):
                words.append(link["protocol"])
            if link.get("rtt_ms") is not None:
                words.append(f"{link['rtt_ms']:g} ms")
            described.append(f"{link.get('peer') or '?'}: {' '.join(words)}")
        text += "; links " + ", ".join(described)
    elif links is not None and worker.get("route"):
        text += f"; {worker['route']}"
    return text


class StatusBar:
    """A status line pinned to the top row of a terminal.

    The rest of the screen scrolls below it (a scroll region from row 2), so
    the prompt and answers never overwrite it. Every write saves and restores
    the cursor, so typing and streaming continue where they were. stop()
    gives the whole screen back.
    """

    def __init__(self, out=None, size=None):
        import shutil

        self.out = out or sys.stdout
        self.size = size or shutil.get_terminal_size
        self.active = False
        self.text = ""

    def start(self):
        rows = self.size().lines
        if rows < 4:
            return False
        # Make room so the region change does not cover the last line.
        self.out.write("\n\0337" + f"\033[2;{rows}r" + "\0338")
        self.out.flush()
        self.active = True
        if self.text:
            self.draw(self.text, force=True)
        return True

    def resize(self):
        if self.active:
            rows = self.size().lines
            self.out.write("\0337" + f"\033[2;{rows}r" + "\0338")
            self.draw(self.text, force=True)

    def draw(self, text, force=False):
        changed = text != self.text
        self.text = text
        if not self.active or not text or not (changed or force):
            return
        columns = max(10, self.size().columns)
        line = text if len(text) <= columns - 1 else text[: columns - 2] + "…"
        self.out.write(
            "\0337\033[1;1H\033[2K\033[7m " + line + " \033[0m\0338"
        )
        self.out.flush()

    def stop(self):
        if not self.active:
            return
        self.active = False
        self.out.write("\0337\033[r\033[1;1H\033[2K\0338")
        self.out.flush()


def wants_status_bar(out=None):
    out = out or sys.stdout
    if (
        os.environ.get("TERM") == "dumb"
        or os.environ.get("NO_COLOR")
        or os.environ.get("YGARATY_NO_STATUS_BAR")
    ):
        return False
    try:
        return out.isatty()
    except (AttributeError, ValueError):
        return False


async def keep_status_bar(bar, fetch, interval=2.0):
    """Redraw the bar from fetch() (run in a thread) until cancelled."""
    loop = asyncio.get_running_loop()
    resized = False
    try:
        import signal

        loop.add_signal_handler(signal.SIGWINCH, bar.resize)
        resized = True
    except (
        ImportError,
        AttributeError,
        NotImplementedError,
        RuntimeError,
        ValueError,
    ):
        pass
    try:
        while True:
            bar.draw(bar_text(await in_daemon_thread(fetch)))
            await asyncio.sleep(interval)
    finally:
        if resized:
            import signal

            loop.remove_signal_handler(signal.SIGWINCH)


def error_text(error):
    if isinstance(error, HTTPError):
        try:
            detail = json.loads(error.read() or b"{}").get("detail")
        except ValueError:
            detail = None
        return f"HTTP {error.code}: {detail or error.reason}"
    if isinstance(error, URLError):
        return f"Server not reachable: {error.reason}"
    return str(error)


@dataclass
class Target:
    base: str
    key: str = field(repr=False)
    opener: object = field(repr=False)
    status: object = None
    links: str | None = field(default=None, repr=False)
    model: str | None = None
    context: int | None = None

    def details(self):
        return session_details(self.base, self.key, self.opener)

    @classmethod
    def managed(cls, name):
        return cls.from_entry(daemon._resolve_target(daemon.load_sessions(), name))

    @classmethod
    def from_entry(cls, entry):
        from urllib.parse import parse_qs, urlsplit
        from urllib.request import (
            HTTPRedirectHandler,
            ProxyHandler,
            build_opener,
        )

        class NoRedirect(HTTPRedirectHandler):
            def redirect_request(self, *args):
                return None

        row = daemon.current_session(entry)
        if not daemon.local_chat(row):
            raise ValueError("Choose a ready, authenticated loopback session.")
        link = daemon.chat_link(row)
        url = urlsplit(link)
        key = parse_qs(url.fragment).get("key", [""])[0]
        if not key:
            raise ValueError("Session key unavailable.")
        base = "http://" + url.netloc
        target = cls(
            base,
            key,
            build_opener(ProxyHandler({}), NoRedirect()).open,
            links=f"Private chat  {link}\nAPI  {base}/v1",
        )
        details = target.details()
        if not details:
            raise ValueError("Session unavailable. Check ygaraty status.")
        target.model = details.get("model") or row["model"]
        target.context = details.get("context_tokens")
        return target


@dataclass
class ChatSession:
    active: Target


async def terminal_chat(
    base,
    key,
    *,
    read=input,
    write=print,
    opener=urlopen,
    status=None,
    status_bar=None,
    links=None,
    model=None,
    context=None,
):
    """Prompt, send each line, stream the answer; keep one conversation.

    Returns "quit" after /quit (the caller stops the server) and None after
    Ctrl-D.

    After each answer a stats line shows time to first token, tokens and
    decode rate, and the route with any WebRTC links (status: a callable
    returning the session status, or None).
    """
    interactive = write is print and sys.stdout.isatty()
    session = ChatSession(
        Target(base, key, opener, status, links, model, context)
    )
    if status_bar is None:
        status_bar = write is print and wants_status_bar()
    bar = keeper = None
    if status_bar:
        bar = StatusBar()
        if bar.start():
            keeper = asyncio.create_task(
                keep_status_bar(bar, lambda: session.active.details())
            )
    try:
        return await _chat_loop(session, read, write, interactive)
    finally:
        if keeper is not None:
            keeper.cancel()
            await asyncio.gather(keeper, return_exceptions=True)
        if bar is not None:
            bar.stop()


async def _reply(
    base,
    key,
    pending,
    conversation,
    write,
    opener,
    interactive,
    *,
    include_usage=False,
):
    """Own SIGINT only during an interactive turn. Never print late chunks."""
    loop = asyncio.get_running_loop()
    stopped = threading.Event()
    waiting = interactive and os.environ.get("TERM") != "dumb"

    renderer = Markdown() if waiting and not os.getenv("NO_COLOR") else None
    timer = None

    def thinking(index=0):
        nonlocal timer
        if not waiting or stopped.is_set():
            return
        frame = "✳✴✷✴"[index % 4]
        write(
            f"\r{frame} Ygaraty · Thinking…  Ctrl-C to interrupt",
            end="",
            flush=True,
        )
        timer = loop.call_later(0.16, thinking, index + 1)

    def display(part):
        nonlocal waiting
        if stopped.is_set():
            return
        if waiting:
            write("\r\033[2K", end="", flush=True)
            waiting = False
        part = renderer.feed(part) if renderer else CONTROL.sub("", part)
        if part:
            write(part, end="", flush=True)

    def receive(part):
        if stopped.is_set():
            raise InterruptedError("Stopped by user")
        loop.call_soon_threadsafe(display, part)

    if waiting:
        thinking()
    request_id = None

    def track_request(request, timeout):
        nonlocal request_id
        response = opener(request, timeout=timeout)
        request_id = getattr(response, "headers", {}).get("X-Request-ID")
        return response

    def cancel_request(identifier):
        from urllib.parse import quote

        request = Request(
            f"{base}/v1/requests/{quote(identifier, safe='')}/cancel",
            method="POST",
            headers={"Authorization": f"Bearer {key}"},
        )
        try:
            with opener(request, timeout=2):
                pass
        except OSError:
            pass  # The request may already have finished.

    job = in_daemon_thread(
        lambda: stream_reply(
            base,
            key,
            pending,
            conversation,
            receive,
            track_request,
            include_usage=include_usage,
        )
    )
    previous = None
    if interactive and threading.current_thread() is threading.main_thread():

        def interrupt(signum, frame):
            loop.call_soon_threadsafe(job.cancel)

        previous = signal.signal(signal.SIGINT, interrupt)
    try:
        return await job
    except asyncio.CancelledError:
        stopped.set()
        if request_id:
            threading.Thread(
                target=cancel_request, args=(request_id,), daemon=True
            ).start()
        if asyncio.current_task().cancelling():
            raise
        return None
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
        stopped.set()
        if timer:
            timer.cancel()
        if renderer:
            tail = renderer.feed("", final=True)
            if tail:
                write(tail, end="", flush=True)
        if waiting:
            write("\r\033[2K", end="", flush=True)


async def _chat_loop(session, read, write, interactive):
    home = active = session.active
    history = History()
    dim = (
        interactive
        and os.getenv("TERM") != "dumb"
        and not os.getenv("NO_COLOR")
    )
    messages, conversation = [], str(uuid.uuid4())
    started = time.monotonic()
    replies = generated = 0

    def exit_summary():
        elapsed = int(time.monotonic() - started)
        noun = "reply" if replies == 1 else "replies"
        return (
            f"{replies} {noun} · {generated:,} tokens · "
            f"{elapsed // 60}m {elapsed % 60}s"
        )

    retry = last = None
    metrics = True
    while True:
        try:
            line, literal = await in_daemon_thread(
                read_message, read, "\n› " if dim else "> "
            )
        except EOFError:
            write(
                "\n"
                + exit_summary()
                + " · Terminal chat closed; the server keeps running."
            )
            return
        text = line if literal else line.strip()
        command = "" if literal else text
        if not text.strip():
            continue
        verb, _, argument = command.partition(" ")
        argument = argument.strip()
        try:
            if command == "/model":
                write(
                    f"{active.model or active.base} · "
                    f"context {_number(active.context)}"
                )
                continue
            if verb == "/switch":
                if not argument:
                    write("home · original server")
                    for sid, row in daemon.load_sessions().items():
                        current = daemon.current_session(row)
                        if daemon.local_chat(current):
                            write(
                                f"{sid} · {current['model']} · "
                                f"{current['port']}"
                            )
                    continue
                target = (
                    home
                    if argument == "home"
                    else await in_daemon_thread(Target.managed, argument)
                )
                active = session.active = target
                command = "/new"
                write(
                    f"Using {active.model or active.base}. "
                    "/quit stops the original server."
                )
            if command == "/copy":
                if not messages:
                    raise ValueError("No reply to copy.")
                await in_daemon_thread(
                    daemon.copy_to_clipboard,
                    messages[-1]["content"],
                    "Use /save to export instead.",
                )
                write("Reply copied.")
                continue
            if verb == "/save":
                write(f"Saved {save_markdown(messages, argument)}")
                continue
            if verb == "/history":
                if argument in ("on", "off"):
                    history.enabled = argument == "on"
                    if not history.enabled:
                        history.thread = None
                    history.sync(messages, write)
                write(history.listing())
                continue
            if verb == "/resume":
                messages = history.resume(argument)
                conversation = str(uuid.uuid4())
                retry = last = None
                write(
                    f"Resumed {len(messages) // 2} exchanges. "
                    "Next prompt sends this chat to "
                    f"{active.model or active.base}."
                )
                write(CONTROL.sub("", messages[-1]["content"]))
                continue
        except (ValueError, OSError, KeyError) as error:
            write(f"[error] {error}")
            continue
        if command in ("/help", "/?"):
            write(HELP)
            continue
        if command == "/links":
            write(active.links or "Session links unavailable.")
            continue
        if command == "/metrics":
            metrics = not metrics
            write("Reply summaries " + ("on." if metrics else "off."))
            continue
        if command == "/last":
            if last is None:
                write("No completed reply yet.")
            else:
                details = [
                    format_stats(last),
                    f"{last['seconds']:.2f} s total",
                ]
                if last.get("prompt_tokens") is not None:
                    details.append(f"{last['prompt_tokens']} prompt tokens")
                if usage := context_text(last, active.context):
                    details.append(usage)
                write(" · ".join(details))
            continue
        if command == "/undo":
            if not messages:
                write("No exchange to undo.")
                continue
            messages = messages[:-2]
            conversation = str(uuid.uuid4())
            retry = last = None
            history.sync(messages, write)
            write("Removed the last exchange.")
            continue
        if command in ("/reset", "/new", "/clear"):
            retry = last = None
            messages, conversation = [], str(uuid.uuid4())
            history.thread = None
            write("New conversation.")
            continue
        if command in ("/quit", "/exit"):
            write(exit_summary() + " · Stopping the server…")
            return "quit"
        if command == "/stats":
            write(stats_text(await in_daemon_thread(active.details)))
            if usage := context_text(last, active.context):
                write(usage)
            continue
        if command == "/net":
            write(
                network_summary(
                    active.status() if active.status else None, detail=True
                )
                or "Network status unavailable."
            )
            continue
        if command == "/retry":
            if retry is None:
                write("No failed message to retry.")
                continue
            text = retry
        pending = [*messages, {"role": "user", "content": text}]
        retry = text
        try:
            result = await _reply(
                active.base,
                active.key,
                pending,
                conversation,
                write,
                active.opener,
                interactive,
                include_usage=active.model in ("qwen4", "qwen4-35b-a3b"),
            )
        except (HTTPError, URLError, ValueError, OSError) as error:
            write(f"\n[error] {error_text(error)}\nUse /retry to try again.")
            continue
        if result is None:
            conversation = str(uuid.uuid4())
            write("\nReply interrupted. Use /retry to try again.")
            continue
        answer, stats = result
        replies += 1
        generated += stats.get("tokens") or 0
        last, retry = stats, None
        messages = [*pending, {"role": "assistant", "content": answer}]
        history.sync(messages, write)
        if not metrics:
            if not answer.endswith("\n"):
                write("")
            continue
        line = format_stats(stats)
        if usage := context_text(stats, active.context):
            line += f" · {usage}"
        network = network_summary(active.status() if active.status else None)
        if network:
            line += f" · {network}"
        prefix = "" if answer.endswith("\n") else "\n"
        summary = f"\033[2m[{line}]\033[0m" if dim else f"[{line}]"
        write(prefix + summary)
