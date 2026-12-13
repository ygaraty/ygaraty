"""`ygaraty status [URL]`: a running server's state, workers and statistics.

Exit codes: 0 ready, 3 reachable but not ready (waiting for workers,
draining or closed), 1 error (unreachable, key refused), 2 usage error.
"""

import json
import os
import ssl
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

NOT_READY = 3


def add_parser(commands):
    parser = commands.add_parser(
        "status", help="Show a running server's state, workers and stats"
    )
    parser.add_argument(
        "url",
        nargs="?",
        help="Server origin or session ID (default: discover a local session)",
    )
    keys = parser.add_mutually_exclusive_group()
    keys.add_argument("--key", help="Owner or contributor key")
    keys.add_argument(
        "--key-file", type=Path, help="File holding the owner key"
    )
    keys.add_argument(
        "--workspace",
        type=Path,
        help="Read WORKSPACE/keys/owner.key (the launch or serve workspace)",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Accept a self-signed certificate (servers started with --lan)",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print /v1/status as JSON"
    )
    return parser


def resolve_key(args):
    """--key, --key-file, --workspace, then $YGARATY_KEY; None for an open
    status page."""
    if args.key:
        return args.key
    if args.key_file:
        return args.key_file.read_text().strip()
    if args.workspace:
        return (args.workspace / "keys" / "owner.key").read_text().strip()
    return os.environ.get("YGARATY_KEY") or None


def fetch_status(
    url, key=None, insecure=False, opener=urlopen, *, session=False
):
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Give the server origin, e.g. http://127.0.0.1:8765")
    request = Request(
        url.rstrip("/") + ("/v1/session" if session else "/v1/status"),
        headers={"Authorization": f"Bearer {key}"} if key else {},
    )
    options = {}
    if insecure and parsed.scheme == "https":
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        options["context"] = context
    try:
        with opener(request, timeout=10, **options) as response:
            return json.loads(response.read())
    except HTTPError as error:
        if error.code == 401:
            raise ValueError(
                "The server needs the owner or contributor key: --key, "
                "--key-file, --workspace or YGARATY_KEY"
            ) from None
        raise ValueError(f"HTTP {error.code} from {url}") from None
    except URLError as error:
        raise ValueError(
            f"Server not reachable: {error.reason}. Check the URL and port, "
            "or run 'ygaraty ps' to find background sessions."
        ) from None


def print_stages(stages):
    for stage in stages:
        layers = stage.get("layers")
        span = f" · layers {layers[0]}–{layers[1] - 1}" if layers else ""
        print(f"  {stage['name']}{span} · {stage['state']}")


def run(args, opener=urlopen):
    from . import daemon, recovery
    from .session_view import worker_status
    from .terminal_chat import stats_text, worker_line

    stages = []
    url, key = args.url, resolve_key(args)
    sessions = daemon.load_sessions() if not url or "://" not in url else {}
    if (url and "://" not in url) or (sessions and not key):
        entry = daemon.current_session(recovery.resolve(sessions, url))
        stages = entry.get("stages", [])
        if not entry.get("api_url") or entry.get("state") in {
            "reconnecting",
            "failed",
        }:
            data = {
                "state": entry.get("state", "starting"),
                "model": entry["model"],
            }
            if stages:
                data["stages"] = stages
            if args.json:
                print(json.dumps(data))
            else:
                print(f"{entry['id']} · {data['state']}")
                print_stages(stages)
                if data["state"] == "failed":
                    print(
                        f"Run ygaraty logs {entry['id']} to inspect the failure."
                    )
                elif data["state"] == "reconnecting":
                    print(
                        "SSH recovery in progress. Follow it with ygaraty ps --watch."
                    )
            return 1 if data["state"] == "failed" else NOT_READY
        url = entry["api_url"].removesuffix("/v1")
        if not key and not entry.get("no_auth"):
            key = (
                (Path(entry["workspace"]) / "keys/owner.key")
                .read_text()
                .strip()
            )
    url = url or "http://127.0.0.1:8765"
    status = fetch_status(url, key, args.insecure, opener=opener)
    workers = status.get("workers") or []
    legacy = (
        not status.get("state")
        and workers
        and all("ready" in w for w in workers)
    )
    warming = False
    ready = status.get("state") == "ready"
    if legacy:
        ready = all(worker_status(w)[1] == "ready" for w in workers)
        if ready and status.get("model") == "qwen4":
            session = fetch_status(
                url, key, args.insecure, opener=opener, session=True
            )
            warming = session.get("details", {}).get("warmed") is False
            ready = session.get("state") == "ready" and not warming
    if stages:
        status["stages"] = stages
    if args.json:
        print(json.dumps(status, indent=2))
    else:
        if legacy:
            state = (
                "warming up"
                if warming
                else "workers ready"
                if ready
                else "workers not ready"
            )
            print(f"Ygaraty {status.get('model', '')} · {state}")
            for worker in workers:
                print("  " + worker_line(worker))
        else:
            print(stats_text(status))
        print_stages(stages)
    return 0 if ready else NOT_READY
