"""Run the real libcurl sender through a full mailbox and an interrupted acknowledgement."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from ygaraty.backends.webgpu._legacy.qwen_protocol import SessionProtocol, BoundedMailbox, SendBusy


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("pkg-config"), reason="Metal C build tools")
def test_c_numbered_send_retries(tmp_path):
    agent = Path(__file__).resolve().parents[3] / "ygaraty/backends/native/agent"
    flags = subprocess.run(["pkg-config", "--cflags", "--libs", "json-c", "libcrypto", "libcurl"],
                           capture_output=True, text=True)
    if flags.returncode:
        pytest.skip("C contributor build dependencies unavailable")
    binary = tmp_path / "send-driver"
    subprocess.run(["clang", "-O2", "-pthread", "-fobjc-arc", "-DYGARATY_DIRECT_METAL", "-I", str(agent),
                    str(Path(__file__).with_name("send_driver.c")), str(agent/"metal_device.m"),
                    *(str(agent.parent/"legacy"/(name+".m")) for name in ("attention_layer","delta_layer","qwen_model")),
                    "-framework", "Foundation", "-framework", "Metal", *flags.stdout.split(), "-o", binary], check=True)
    session = SessionProtocol.__new__(SessionProtocol)
    session.lock = threading.RLock()
    session.epoch = 0
    session.contributors = {"a": {"stage": 0}}
    route = {"output": "hidden", "next": 0}
    session.stages = [{"fixture": {"plan_route": route}}]
    session.inbox = [BoundedMailbox(max_items=1)]
    session.inbox[0].put(("hidden", {}, b"previous"))
    session.hop_bytes = [0]
    session.contributor_roster = lambda: SimpleNamespace(touch=lambda cid: None)
    session.args = SimpleNamespace(chat=True, route="relay")
    tokens = []
    session.concurrent_chat = SimpleNamespace(token=lambda meta, token, forward: tokens.append(token))
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            query = parse_qs(urlsplit(self.path).query)
            n, kind = int(query["n"][0]), query["kind"][0]
            data = self.rfile.read(int(self.headers["Content-Length"]))
            calls.append((n, self.path, data))
            try:
                session.send("a", kind, json.loads(query["meta"][0]), data, n)
            except SendBusy:
                session.inbox[0].get_nowait()
                self.send_response(429)
                self.send_header("Retry-After", "0")
                self.end_headers()
                return
            if len(calls) in (3, 5):  # Lose the first acknowledgement for both a continuing and a final token.
                self.close_connection = True
                return
            if kind == "hidden":
                route["output"] = "token"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"continue": len(tokens) < 2}).encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            subprocess.run([binary, f"http://127.0.0.1:{server.server_port}/#key=test"], check=True, timeout=25)
        finally:
            server.shutdown()
            thread.join()
    assert [n for n, _, _ in calls] == [0, 0, 1, 1, 2, 2]
    assert calls[0] == calls[1] and calls[2] == calls[3] and calls[4] == calls[5]
    assert session.inbox[0].get_nowait()[2] == bytes((0, 42, 255))
    assert session.hop_bytes == [3] and tokens == [41, 42]
