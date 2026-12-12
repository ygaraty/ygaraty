"""macOS desktop handoff. Session records contain key paths, never key contents."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

RECORD = ".toba-session.json"
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
NO_AUTH_KEY = "no-auth"


def latest_record():
    return Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "ygaraty/toba-session.json"


def _write_private(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".toba-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(value, out)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def record_session(args, api_url):
    """Announced launch/serve sessions become discoverable without scanning keys."""
    workspace = getattr(args, "workspace", None)
    if workspace is None:
        return
    # Prefer loopback for a local desktop, avoiding an unnecessary public tunnel.
    if not getattr(args, "tls", None) and args.host in {"127.0.0.1", "localhost", "0.0.0.0", "::", "::1"}:
        host = "[::1]" if args.host in {"::", "::1"} else "127.0.0.1"
        api_url = f"http://{host}:{args.port}/v1"
    no_auth = bool(getattr(args, "no_auth", False))
    keys_dir = getattr(args, "keys", None)
    key_file = None if no_auth or keys_dir is None else str((Path(keys_dir) / "owner.key").resolve())
    value = dict(
        version=1,
        url=api_url,
        workspace=str(Path(workspace).resolve()),
        key_file=key_file,
        no_auth=no_auth,
        announced_at=time.time(),
    )
    _write_private(Path(workspace) / RECORD, value)
    _write_private(latest_record(), value)


def resolve_session(workspace=None, url=None, key_file=None, no_auth=False):
    if url is not None:
        if not no_auth and key_file is None:
            if workspace is None:
                raise ValueError("--url requires --key-file, --workspace, or --no-auth")
            key_file = Path(workspace) / "keys/owner.key"
    else:
        record = Path(workspace) / RECORD if workspace else Path.cwd() / RECORD
        if not record.is_file() and workspace is None:
            record = latest_record()
        if not record.is_file():
            raise ValueError("No announced session found. Start ygaraty launch, or pass --url and --key-file (or --no-auth).")
        value = json.loads(record.read_text())
        if value.get("version") != 1:
            raise ValueError("Unsupported desktop session record")
        url = value["url"]
        if value.get("no_auth"):
            no_auth = True
        if not no_auth:
            key_file = key_file or value.get("key_file")
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Use a server/API URL without credentials, query or fragment")
    if parsed.scheme == "http" and parsed.hostname not in LOOPBACK_HOSTS:
        raise ValueError("Remote sessions require HTTPS")
    if no_auth and parsed.hostname not in LOOPBACK_HOSTS:
        raise ValueError("--no-auth is only allowed on loopback (127.0.0.1 / localhost)")
    url = url.rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    if no_auth:
        return url, None
    if key_file is None:
        raise ValueError("Session record is missing key_file; pass --key-file or --no-auth")
    key = Path(key_file).read_text().strip()
    if not key or "\n" in key or "\r" in key:
        raise ValueError("The owner key must be a nonempty single line")
    return url, key


def find_app(explicit=None):
    if explicit:
        candidates = [Path(explicit).expanduser()]
    elif os.environ.get("YGARATY_TOBA_APP"):
        candidates = [Path(os.environ["YGARATY_TOBA_APP"]).expanduser()]
    else:
        candidates = [Path("/Applications/Toba.app"), Path.home() / "Applications/Toba.app",
                      Path(__file__).resolve().parents[2] / "toba/dist/Toba.app"]
    for path in candidates:
        if (path / "Contents/MacOS/Toba").is_file():
            return path
    raise ValueError("Tobá is not installed. Build/install Toba.app or pass --app /path/to/Toba.app.")


def open_session(url, key=None, app=None, probe=True):
    if sys.platform != "darwin":
        raise ValueError("Tobá currently requires macOS")
    application = find_app(app)
    if probe:
        try:
            headers = {"Authorization": "Bearer " + key} if key else {}
            request = Request(url + "/models", headers=headers)
            with urlopen(request, timeout=5) as response:
                data = json.loads(response.read(1 << 20))
                if not data.get("data"):
                    raise ValueError("empty model list")
        except Exception:
            if key:
                raise ValueError("Session is unreachable or rejected its owner key. Check that the selected coordinator is running.") from None
            raise ValueError("Session is unreachable or requires authentication. Check that the coordinator is running with --no-auth.") from None
    # The key never appears in argv, stdout or a URL. Tobá consumes this file.
    # For loopback --no-auth sessions, pass a non-empty placeholder key so existing
    # Toba.app builds connect cleanly without requiring an owner key.
    fd, name = tempfile.mkstemp(prefix="toba-handoff-", suffix=".toba-session")
    try:
        with os.fdopen(fd, "w") as out:
            payload = dict(
                version=1,
                url=url,
                key=key or NO_AUTH_KEY,
                no_auth=not bool(key),
                expires_at=time.time() + 120,
            )
            json.dump(payload, out)
        subprocess.run(["/usr/bin/open", "-a", str(application), name], check=True)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return Path(name)


def build_parser():
    parser = argparse.ArgumentParser(prog="ygaraty toba", description="Open Tobá attached to a running Ygaraty session.")
    parser.add_argument("--workspace", type=Path, help="Workspace from launch/serve; otherwise current directory, then latest announced session")
    parser.add_argument("--url", help="Explicit server or /v1 URL (requires --key-file, --workspace, or --no-auth)")
    parser.add_argument("--key-file", type=Path, help="Owner key file; never pass the key itself")
    parser.add_argument("--no-auth", action="store_true", help="Connect to a loopback --no-auth session without an owner key")
    parser.add_argument("--app", type=Path, help="Path to Toba.app")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        url, key = resolve_session(args.workspace, args.url, args.key_file, no_auth=args.no_auth)
        open_session(url, key, args.app)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"ygaraty toba: {error}\n")
    print("Opened Tobá with the selected session.")
    return 0
