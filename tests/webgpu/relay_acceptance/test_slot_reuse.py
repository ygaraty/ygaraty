"""Opt-in, real-GPU acceptance test. See docs/relay-wire.md for setup."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pytest

PROMPT = "Write a long story about a lighthouse keeper."
CANCEL_PROMPT = "Explain how to build a hash table in detail."
MODEL = "qwen3.5-0.8b"


def until(check, processes, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert all(p.poll() is None for p in processes), "Coordinator or worker exited"
        if check():
            return
        time.sleep(.05)
    pytest.fail("Timed out waiting for " + check.__name__)


@pytest.mark.parametrize("runtime", ["chrome", "c"])
def test_slot_reuse(runtime, tmp_path):
    if not os.getenv("RELAY_TEST_BUNDLE"):
        pytest.skip("Set RELAY_TEST_BUNDLE for the real-GPU relay acceptance test")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    processes = []
    env = dict(os.environ, RELAY_TEST_DIR=str(tmp_path))
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[3]), env.get("PYTHONPATH", "")])

    def api(path, body=None, *, contributor=False):
        name = "contributor" if contributor else "owner"
        key = (tmp_path / "keys" / (name + ".key")).read_text().strip()
        headers = {"X-Key": key} if contributor else {"Authorization": "Bearer " + key}
        headers["Content-Type"] = "application/json"
        payload = body if isinstance(body, bytes) else json.dumps(body).encode() if body is not None else None
        return urlopen(Request(origin + path, data=payload, headers=headers), timeout=60)

    def ready(count):
        try:
            with api("/v1/status") as response:
                return json.load(response)["workers_ready"] == count
        except OSError:
            return False

    def chat(cancel=False):
        body = dict(model=MODEL, messages=[dict(role="user", content=CANCEL_PROMPT if cancel else PROMPT)],
                    temperature=0, stream=True, max_tokens=96 if cancel else 16)
        pieces, terminal, receipt = [], None, None
        with api("/v1/chat/completions", body) as response:
            for line in response:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    terminal = event["error"]["code"]
                    continue
                choice = event["choices"][0]
                if piece := choice["delta"].get("content"):
                    pieces.append(piece)
                if choice["finish_reason"]:
                    terminal = choice["finish_reason"]
                if cancel and len(pieces) >= 2 and receipt is None:
                    with api("/v1/requests/" + event["id"] + "/cancel", {}) as answer:
                        receipt = json.load(answer)["status"]
        assert terminal == ("cancelled" if cancel else "length")
        assert not cancel or receipt
        return "".join(pieces)

    with ExitStack() as stack:
        def start(name, args):
            log = stack.enter_context((tmp_path / (name + ".log")).open("w"))
            proc = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
            processes.append(proc)
            def close():
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            stack.callback(close)
            return proc

        start("host", [sys.executable, str(Path(__file__).with_name("observe.py")), "launch",
                       "--model", MODEL, "--bundle", os.environ["RELAY_TEST_BUNDLE"], "--workspace", str(tmp_path),
                       "--num-workers", "1", "--slots", "1", "--context", "256", "--route", "relay",
                       "--port", str(port), "--no-status-bar", "--no-terminal-chat"])
        until(lambda: ready(0), processes, 180)
        invite = origin + "/#key=" + (tmp_path / "keys/contributor.key").read_text().strip()
        def worker(label):
            if runtime == "c":
                return start(label, [sys.executable, "-m", "ygaraty", "contribute", "--runtime", "c", invite])
            chrome = os.getenv("CHROMIUM", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
            profile = stack.enter_context(TemporaryDirectory(dir=tmp_path, prefix=label + "-profile-"))
            return start(label, [chrome, "--headless=new", "--enable-logging=stderr", "--no-first-run",
                                 "--user-data-dir=" + profile, invite + "&autostart=1"])

        oversized = tmp_path / "oversized-context"
        oversized.touch()
        rejected = worker("incompatible")
        # The C agent can already have exited after the refusal.
        until((tmp_path / "rejection").exists, processes[:1], 30)
        refusal = json.loads((tmp_path / "rejection").read_text())
        assert refusal["profile"] == ("image" if runtime == "c" else "webgpu")
        assert refusal["accepted"] is False
        positions = 2**31 - 1
        if runtime == "c":
            assert refusal["image_capacity"] == 256
            expected = f"This image supports 256 positions; the session requires {positions}"
        else:
            # One FP16 K or V buffer, two KV heads of width 256 in dense 0.8B.
            required_bytes = positions * 2 * 256 * 2
            assert 0 < refusal["buffer_bytes"] < required_bytes
            expected = f"The worker supports {refusal['buffer_bytes']}-byte buffers; the KV cache requires {required_bytes}"
        assert refusal["reason"] == expected
        assert refusal["preparing"] == refusal["workers"] == 0
        if runtime == "c":
            assert rejected.wait(timeout=10) != 0
        else:
            rejected.terminate()
            rejected.wait(timeout=10)
        processes.remove(rejected)
        oversized.unlink()
        if runtime == "c":
            # Keep every geometry field compatible and change only a local weight digest.
            original = env["YGARATY_AGENT_IMAGE"]
            image = json.loads(Path(original).read_text())
            next(iter(image["files"].values()))["sha256"] = "0" * 64
            wrong = tmp_path / "wrong-image.json"
            wrong.write_text(json.dumps(image))
            env["YGARATY_AGENT_IMAGE"] = str(wrong)
            mismatch = worker("wrong-image")
            assert mismatch.wait(timeout=30) != 0
            assert "assignment tensor mismatch" in (tmp_path / "wrong-image.log").read_text()
            processes.remove(mismatch)
            with api("/api/status", contributor=True) as response:
                roster = json.load(response)["roster"]
            assert roster["preparing"] == roster["active"] == 0 and not roster["contributors"]
            env["YGARATY_AGENT_IMAGE"] = original
        worker("worker")
        until(lambda: ready(1), processes, 300)
        control = chat()
        (tmp_path / "capture").touch()
        chat(cancel=True)
        path, kind, meta = json.loads((tmp_path / "packet").read_text())
        old = dict(meta, **meta["items"][0]) if kind == "tokens" else meta
        (tmp_path / "old-generation").write_text(json.dumps(old["generation"]))
        (tmp_path / "hold").touch()
        with ThreadPoolExecutor(max_workers=1) as pool:
            recovery = pool.submit(chat)
            try:
                until((tmp_path / "held").exists, processes, 30)
                slot, generation, epoch = json.loads((tmp_path / "held").read_text())
                assert slot == old.get("conv", 0) == 0 and generation > old["generation"] and epoch == old["epoch"]
                # Omit optional n so duplicate-sequence suppression cannot mask a broken generation fence.
                with api(path + "?" + urlencode(dict(kind=kind, meta=json.dumps(meta))), b"", contributor=True) as r:
                    ack = json.load(r)
                assert ack == ({"continue": False} if meta.get("local_feedback") else {})
                before_release = (tmp_path / "accepted").read_text()
                assert all(json.loads(line)[0] != generation for line in before_release.splitlines())
            finally:
                (tmp_path / "release").touch()
            assert recovery.result(timeout=60) == control
        accepted = [json.loads(line) for line in (tmp_path / "accepted").read_text().splitlines()]
        baseline = [t for g, t in accepted if g == accepted[0][0]]
        assert len(baseline) == 16 and baseline == [t for g, t in accepted if g == generation]
        assert control
        assert old["generation"] in {g for g, _ in accepted} - {generation, accepted[0][0]}
        log = (tmp_path / "worker.log").read_text()
        assert ("standalone C direct Metal" in log if runtime == "c" else "fallback=false" in log)
        print(json.dumps(dict(runtime=runtime, old_generation=old["generation"], generation=generation,
                              slot=slot, epoch=epoch, rejection=refusal, stale_reply=ack, control_and_recovery_ids=baseline)))
