"""End-to-end tests for recipe-agnostic HTTP DiLoCo (browser JS + native contributors)."""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from ygaraty.backends.native.training.executor import (
    NativeTrainingExecutor,
    is_native_training_available,
)
from ygaraty.spec import (
    Activation,
    AdamW,
    CrossEntropy,
    Input,
    Linear,
    MSE,
    ModelSpec,
    SGD,
)
from ygaraty.training import tensor_transport
from ygaraty.training.lan_diloco_transformer import load_recipe_training_data
from ygaraty.training.native_client import contribute_native
from ygaraty.training.recipe_loader import load_recipe_file
from ygaraty.training.server import create_app
from ygaraty.training.session import (
    GenericDatasetAdapter,
    TrainingConfig,
    TrainingSession,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES_DIR = REPO_ROOT / "recipes"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _HttpSessionServer:
    """Run FastAPI TrainingSession on an ephemeral loopback port in a background thread."""

    def __init__(self, session: TrainingSession):
        import uvicorn

        self.session = session
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self._server = uvicorn.Server(
            uvicorn.Config(
                create_app(session),
                host="127.0.0.1",
                port=self.port,
                access_log=False,
                log_level="error",
            )
        )
        self._thread = threading.Thread(
            target=lambda: asyncio.run(self._server.serve()), daemon=True
        )

    def __enter__(self):
        self._thread.start()
        deadline = 10.0
        step = 0.02
        waited = 0.0
        while not self._server.started and waited < deadline:
            threading.Event().wait(step)
            waited += step
        if not self._server.started:
            raise RuntimeError("HTTP training server failed to start")
        return self

    def __exit__(self, *_exc):
        self._server.should_exit = True
        self._thread.join(5.0)


def _run_http_session_with_native_workers(
    session: TrainingSession,
    *,
    num_workers: int,
    backend: str = "cpu",
) -> list[dict]:
    reports: list[dict] = []
    errors: list[Exception] = []
    threads: list[threading.Thread] = []
    with _HttpSessionServer(session) as srv:
        for i in range(num_workers):
            def _run(idx=i):
                try:
                    rep = contribute_native(
                        srv.url,
                        session.join_token,
                        client_id=f"native-worker-{idx:012d}",
                        mixed_precision=False,
                        backend=backend,
                    )
                    reports.append(rep)
                except Exception as exc:
                    errors.append(exc)

            t = threading.Thread(target=_run, daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join(60.0)
    if errors:
        raise errors[0]
    return reports


class GenericHttpDiLoCoTests(unittest.TestCase):
    def _make_session(
        self,
        recipe_path: Path,
        run_dir: Path,
        *,
        num_workers: int = 2,
        rounds: int = 2,
        local_steps: int = 2,
        data_path: Path | None = None,
        synthetic: bool = True,
        precision: str = "float64",
        resume: bool = False,
    ) -> TrainingSession:
        loaded = load_recipe_file(recipe_path)
        bundle = loaded.to_diloco_bundle()
        resolved = load_recipe_training_data(
            bundle,
            data_path=data_path,
            synthetic=synthetic if data_path is None else False,
            seed=2026,
        )
        dataset = GenericDatasetAdapter(bundle, resolved, seed=2026)
        cfg = TrainingConfig(
            num_workers=num_workers,
            rounds=rounds,
            local_steps=local_steps,
            batch_size=int(bundle.batch_size),
            learning_rate=float((bundle.optimizer_spec or {}).get("lr", 1e-3)),
            optimizer=str((bundle.optimizer_spec or {}).get("kind", "adam")),
            eval_examples=max(4, int(bundle.batch_size)),
            eval_interval=1,
            precision=precision,
            recipe_path=str(loaded.source),
        )
        return TrainingSession(
            cfg,
            dataset,
            run_dir,
            resume=resume,
            recipe_bundle=bundle,
        )

    def test_http_diloco_across_convnet_llama_and_translation(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("recipes/ directory not present")
        for rel in (
            "convnet_fashion_mnist.json",
            "llama_tiny.py",
            "transformer_translation.json",
        ):
            with self.subTest(recipe=rel), tempfile.TemporaryDirectory() as tmp:
                session = self._make_session(
                    RECIPES_DIR / rel,
                    Path(tmp) / "run",
                    num_workers=2,
                    rounds=2,
                    local_steps=2,
                )
                reports = _run_http_session_with_native_workers(
                    session, num_workers=2, backend="cpu"
                )
                self.assertEqual(len(reports), 2)
                self.assertEqual(session.status()["state"], "complete")
                self.assertEqual(session.coordinator.version, 2)
                # Initial eval + 2 committed round metrics
                self.assertEqual(len(session.metrics), 3)
                for m in session.metrics:
                    self.assertTrue(np.isfinite(m["evaluation"]["loss"]))

    def test_http_diloco_mse_npz_sgd_multi_loss_and_resume(self):
        rng = np.random.default_rng(77)
        x_all = rng.normal(0.0, 1.0, size=(64, 6)).astype(np.float32)
        w_true = rng.normal(0.0, 0.8, size=(6, 2)).astype(np.float32)
        y_all = (np.maximum(x_all, 0.0) @ w_true + 0.1).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. MSE MLP with .npz data + resume
            mse_recipe = tmp_path / "mse.json"
            mse_recipe.write_text(
                json.dumps(
                    ModelSpec(
                        name="http-mse-mlp",
                        inputs={"x": Input((8, 6)), "targets": Input((8, 2))},
                        layers=[
                            Linear(16, bias=True, name="fc1"),
                            Activation("relu"),
                            Linear(2, bias=True, name="fc2"),
                        ],
                        loss=MSE(targets="targets"),
                        optimizer=AdamW(lr=0.03),
                    ).to_dict()
                ),
                encoding="utf-8",
            )
            npz_path = tmp_path / "data.npz"
            np.savez(
                npz_path,
                **{
                    "train/x": x_all[:48],
                    "train/targets": y_all[:48],
                    "val/x": x_all[48:],
                    "val/targets": y_all[48:],
                },
            )
            run_dir = tmp_path / "run-mse"
            session = self._make_session(
                mse_recipe,
                run_dir,
                num_workers=2,
                rounds=2,
                local_steps=3,
                data_path=npz_path,
            )
            _run_http_session_with_native_workers(session, num_workers=2, backend="cpu")
            self.assertEqual(session.status()["state"], "complete")
            loss0 = session.metrics[0]["evaluation"]["loss"]
            loss2 = session.metrics[-1]["evaluation"]["loss"]
            self.assertLess(loss2, loss0)

            # Resume checkpoint verification (same config, verify version 2 restored)
            resumed = self._make_session(
                mse_recipe,
                run_dir,
                num_workers=2,
                rounds=2,
                local_steps=3,
                data_path=npz_path,
                resume=True,
            )
            self.assertEqual(resumed.coordinator.version, 2)
            self.assertEqual(resumed.status()["state"], "complete")

            # 2. SGD (zero optimizer moments) + Multi-loss DAG
            sgd_recipe = tmp_path / "multi_sgd.json"
            sgd_recipe.write_text(
                json.dumps(
                    ModelSpec(
                        name="http-multi-sgd",
                        inputs={
                            "x": Input((4, 6)),
                            "cls_targets": Input((4,), dtype="int32"),
                            "reg_targets": Input((4, 2)),
                        },
                        layers=[
                            Linear(10, bias=True, name="trunk"),
                            Activation("relu", wire_out="h"),
                            Linear(3, bias=True, wire_in="h", name="cls", wire_out="cls_out"),
                            Linear(2, bias=True, wire_in="h", name="reg", wire_out="reg_out"),
                        ],
                        loss=[
                            CrossEntropy(targets="cls_targets", input="cls_out"),
                            MSE(targets="reg_targets", input="reg_out", weight=0.5),
                        ],
                        optimizer=SGD(lr=0.05),
                    ).to_dict()
                ),
                encoding="utf-8",
            )
            sgd_session = self._make_session(
                sgd_recipe,
                tmp_path / "run-sgd",
                num_workers=2,
                rounds=2,
                local_steps=2,
            )
            _run_http_session_with_native_workers(sgd_session, num_workers=2, backend="cpu")
            self.assertEqual(sgd_session.status()["state"], "complete")
            self.assertEqual(sgd_session.recipe.moment_names(), {"m": [], "v": []})

    def test_mixed_browser_js_and_native_worker_in_same_http_session(self):
        if shutil.which("node") is None:
            self.skipTest("node not installed")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            recipe_path = tmp_path / "mixed_mlp.json"
            recipe_path.write_text(
                json.dumps(
                    ModelSpec(
                        name="mixed-http-mlp",
                        inputs={"x": Input((4, 6)), "targets": Input((4, 2))},
                        layers=[
                            Linear(8, bias=True, name="fc1"),
                            Activation("relu"),
                            Linear(2, bias=True, name="fc2"),
                        ],
                        loss=MSE(targets="targets"),
                        optimizer=AdamW(lr=0.02),
                    ).to_dict()
                ),
                encoding="utf-8",
            )
            session = self._make_session(
                recipe_path,
                tmp_path / "run-mixed",
                num_workers=2,
                rounds=2,
                local_steps=2,
                precision="float64",
            )
            client_mjs = (
                REPO_ROOT
                / "ygaraty"
                / "backends"
                / "webgpu"
                / "browser"
                / "training_client.mjs"
            )
            native_err: list[Exception] = []
            native_rep: list[dict] = []
            with _HttpSessionServer(session) as srv:
                def _run_native():
                    try:
                        native_rep.append(
                            contribute_native(
                                srv.url,
                                session.join_token,
                                client_id="native-mixed-worker-0001",
                                backend="cpu",
                            )
                        )
                    except Exception as exc:
                        native_err.append(exc)

                t = threading.Thread(target=_run_native, daemon=True)
                t.start()
                js_code = (
                    f"import {{contribute}} from {json.dumps(client_mjs.as_uri())};\n"
                    f"const out = await contribute({{baseURL: {json.dumps(srv.url)}, "
                    f"joinToken: {json.dumps(session.join_token)}, "
                    f"clientId: 'browser-mixed-worker-0002'}});\n"
                    "console.log(JSON.stringify(out));\n"
                )
                proc = subprocess.run(
                    ["node", "--input-type=module", "-e", js_code],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                t.join(30.0)
            if native_err:
                raise native_err[0]
            self.assertEqual(
                proc.returncode,
                0,
                f"Node browser contributor failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            js_out = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(js_out["state"], "complete")
            self.assertEqual(native_rep[0]["rounds"], 2)
            self.assertEqual(session.coordinator.version, 2)

    def test_python_node_chunked_stream_and_f16le_interop(self):
        if shutil.which("node") is None:
            self.skipTest("node not installed")
        transport_mjs = (
            REPO_ROOT
            / "ygaraty"
            / "backends"
            / "webgpu"
            / "browser"
            / "tensor_transport.mjs"
        )
        rng = np.random.default_rng(1234)
        meta = {"state": "assignment", "version": 5, "kind": "interop"}
        tensors = {
            "w/a": rng.normal(0.0, 1.0, size=(8, 16)).astype(np.float64),
            "w/b": rng.normal(0.0, 1.0, size=(8, 16)).astype(np.float32),
            "w/c": rng.normal(0.0, 0.5, size=(8, 16)).astype(np.float32),
        }
        dtypes = {"w/a": "f64le", "w/b": "f32le", "w/c": "f16le"}
        stream_bytes = tensor_transport.encode_stream(
            meta, tensors, dtypes=dtypes, max_chunk_bytes=900
        )
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "py_to_js.stream"
            out_path = Path(tmp) / "js_to_py.stream"
            in_path.write_bytes(stream_bytes)
            js_code = (
                "import fs from 'node:fs';\n"
                f"import {{decodeStream, encodeStream}} from {json.dumps(transport_mjs.as_uri())};\n"
                f"const raw = fs.readFileSync({json.dumps(str(in_path))});\n"
                "const {metadata, tensors} = await decodeStream(new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength));\n"
                "if (metadata.version !== 5 || Object.keys(tensors).length !== 3) throw new Error('Bad decode');\n"
                f"const re = await encodeStream(metadata, tensors, {json.dumps(dtypes)}, 900);\n"
                f"fs.writeFileSync({json.dumps(str(out_path))}, Buffer.from(re));\n"
                "console.log(JSON.stringify({ok: true, bytes: re.byteLength}));\n"
            )
            proc = subprocess.run(
                ["node", "--input-type=module", "-e", js_code],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Node stream interop failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            py_meta, py_tensors = tensor_transport.decode_stream(out_path.read_bytes())
            self.assertEqual(py_meta, meta)
            np.testing.assert_allclose(py_tensors["w/a"], tensors["w/a"], rtol=0, atol=0)
            np.testing.assert_allclose(py_tensors["w/b"], tensors["w/b"], rtol=0, atol=1e-7)
            np.testing.assert_allclose(py_tensors["w/c"], tensors["w/c"], rtol=2e-3, atol=2e-3)

    def test_live_http_chunked_stream_mixed_native_and_browser_workers(self):
        if shutil.which("node") is None:
            self.skipTest("node not installed")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            recipe_path = tmp_path / "stream_mlp.json"
            recipe_path.write_text(
                json.dumps(
                    ModelSpec(
                        name="stream-http-mlp",
                        inputs={"x": Input((4, 8)), "targets": Input((4, 2))},
                        layers=[
                            Linear(16, bias=True, name="fc1"),
                            Activation("relu"),
                            Linear(2, bias=True, name="fc2"),
                        ],
                        loss=MSE(targets="targets"),
                        optimizer=AdamW(lr=0.02),
                    ).to_dict()
                ),
                encoding="utf-8",
            )
            session = self._make_session(
                recipe_path,
                tmp_path / "run-stream",
                num_workers=2,
                rounds=2,
                local_steps=2,
                precision="float64",
            )
            client_mjs = (
                REPO_ROOT
                / "ygaraty"
                / "backends"
                / "webgpu"
                / "browser"
                / "training_client.mjs"
            )
            orig_encode_http = tensor_transport.encode_http
            seen_stream_out = 0

            def _forced_stream_encode_http(metadata, tensors, *, dtypes=None, max_chunk_bytes=None):
                nonlocal seen_stream_out
                seen_stream_out += 1
                return (
                    tensor_transport.CONTENT_TYPE_STREAM,
                    tensor_transport.encode_stream(
                        metadata, tensors, dtypes=dtypes, max_chunk_bytes=1200
                    ),
                )

            native_err: list[Exception] = []
            native_rep: list[dict] = []
            tensor_transport.encode_http = _forced_stream_encode_http
            try:
                with _HttpSessionServer(session) as srv:
                    def _run_native():
                        try:
                            native_rep.append(
                                contribute_native(
                                    srv.url,
                                    session.join_token,
                                    client_id="native-stream-worker-001",
                                    backend="cpu",
                                )
                            )
                        except Exception as exc:
                            native_err.append(exc)

                    t = threading.Thread(target=_run_native, daemon=True)
                    t.start()
                    js_code = (
                        f"import {{contribute}} from {json.dumps(client_mjs.as_uri())};\n"
                        f"const out = await contribute({{baseURL: {json.dumps(srv.url)}, "
                        f"joinToken: {json.dumps(session.join_token)}, "
                        f"clientId: 'browser-stream-worker-002'}});\n"
                        "console.log(JSON.stringify(out));\n"
                    )
                    proc = subprocess.run(
                        ["node", "--input-type=module", "-e", js_code],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    t.join(30.0)
            finally:
                tensor_transport.encode_http = orig_encode_http
            if native_err:
                raise native_err[0]
            self.assertEqual(
                proc.returncode,
                0,
                f"Node chunked-stream worker failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertGreaterEqual(seen_stream_out, 4)
            self.assertEqual(session.status()["state"], "complete")
            self.assertEqual(session.coordinator.version, 2)

    def test_mixed_browser_js_and_native_worker_on_llama_and_translation_recipes(self):
        if shutil.which("node") is None or not RECIPES_DIR.is_dir():
            self.skipTest("node or recipes/ not available")
        client_mjs = (
            REPO_ROOT
            / "ygaraty"
            / "backends"
            / "webgpu"
            / "browser"
            / "training_client.mjs"
        )
        for rel in ("llama_tiny.py", "transformer_translation.json"):
            with self.subTest(recipe=rel), tempfile.TemporaryDirectory() as tmp:
                session = self._make_session(
                    RECIPES_DIR / rel,
                    Path(tmp) / "run-mixed-tf",
                    num_workers=2,
                    rounds=2,
                    local_steps=2,
                    precision="float64",
                )
                native_err: list[Exception] = []
                native_rep: list[dict] = []
                with _HttpSessionServer(session) as srv:
                    def _run_native():
                        try:
                            native_rep.append(
                                contribute_native(
                                    srv.url,
                                    session.join_token,
                                    client_id="native-tf-worker-0001",
                                    backend="cpu",
                                )
                            )
                        except Exception as exc:
                            native_err.append(exc)

                    t = threading.Thread(target=_run_native, daemon=True)
                    t.start()
                    js_code = (
                        f"import {{contribute}} from {json.dumps(client_mjs.as_uri())};\n"
                        f"const out = await contribute({{baseURL: {json.dumps(srv.url)}, "
                        f"joinToken: {json.dumps(session.join_token)}, "
                        f"clientId: 'browser-tf-worker-0002'}});\n"
                        "console.log(JSON.stringify(out));\n"
                    )
                    proc = subprocess.run(
                        ["node", "--input-type=module", "-e", js_code],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    t.join(60.0)
                if native_err:
                    raise native_err[0]
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Node browser worker failed on {rel}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                )
                js_out = json.loads(proc.stdout.strip().splitlines()[-1])
                self.assertEqual(js_out["state"], "complete")
                self.assertEqual(native_rep[0]["rounds"], 2)
                self.assertEqual(session.status()["state"], "complete")
                self.assertEqual(session.coordinator.version, 2)
                for m in session.metrics:
                    self.assertTrue(np.isfinite(m["evaluation"]["loss"]))

    def test_http_diloco_native_gpu_contributors_when_available(self):
        if not RECIPES_DIR.is_dir() or not is_native_training_available():
            self.skipTest("Native GPU runtime not available")
        try:
            probe = NativeTrainingExecutor(mixed_precision=False)
            probe.close()
        except Exception as exc:
            self.skipTest(f"Native GPU context unavailable: {exc}")

        for rel in ("convnet_fashion_mnist.json", "llama_tiny.py"):
            with self.subTest(recipe=rel), tempfile.TemporaryDirectory() as tmp:
                session = self._make_session(
                    RECIPES_DIR / rel,
                    Path(tmp) / "run-gpu",
                    num_workers=2,
                    rounds=2,
                    local_steps=2,
                    precision="webgpu",
                )
                reports = _run_http_session_with_native_workers(
                    session, num_workers=2, backend="auto"
                )
                self.assertEqual(len(reports), 2)
                self.assertNotEqual(reports[0]["backend"], "cpu")
                self.assertEqual(session.status()["state"], "complete")

    def test_real_webgpu_browser_client_and_native_worker_http_diloco(self):
        if shutil.which("deno") is None or not RECIPES_DIR.is_dir():
            self.skipTest("deno or recipes/ not available")
        probe = subprocess.run(
            ["deno", "eval", "const a = await navigator.gpu.requestAdapter(); Deno.exit(a ? 0 : 2);"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if probe.returncode != 0:
            self.skipTest("Deno WebGPU adapter unavailable")
        client_mjs = (
            REPO_ROOT
            / "ygaraty"
            / "backends"
            / "webgpu"
            / "browser"
            / "training_client.mjs"
        )
        for rel in ("llama_tiny.py", "transformer_translation.json", "convnet_fashion_mnist.json"):
            with self.subTest(recipe=rel), tempfile.TemporaryDirectory() as tmp:
                session = self._make_session(
                    RECIPES_DIR / rel,
                    Path(tmp) / "run-webgpu",
                    num_workers=2,
                    rounds=2,
                    local_steps=2,
                    precision="webgpu",
                )
                native_err: list[Exception] = []
                native_rep: list[dict] = []
                with _HttpSessionServer(session) as srv:
                    def _run_native():
                        try:
                            native_rep.append(
                                contribute_native(
                                    srv.url,
                                    session.join_token,
                                    client_id="native-webgpu-peer-0001",
                                    backend="auto",
                                )
                            )
                        except Exception as exc:
                            native_err.append(exc)

                    t = threading.Thread(target=_run_native, daemon=True)
                    t.start()
                    js_code = (
                        f"import {{contribute}} from {json.dumps(client_mjs.as_uri())};\n"
                        f"const out = await contribute({{baseURL: {json.dumps(srv.url)}, "
                        f"joinToken: {json.dumps(session.join_token)}, "
                        f"clientId: 'webgpu-browser-peer-0002'}});\n"
                        "console.log(JSON.stringify(out));\n"
                    )
                    proc = subprocess.run(
                        ["deno", "eval", js_code],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    t.join(60.0)
                if native_err:
                    raise native_err[0]
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Deno WebGPU worker failed on {rel}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                )
                self.assertEqual(session.status()["state"], "complete")
                self.assertEqual(session.coordinator.version, 2)
                # Confirm the WebGPU worker actually ran GPU-resident with 0 CPU tasks!
                last_stats = session.metrics[-1]["worker_stats"]
                webgpu_stats = [
                    s for s in last_stats.values() if s.get("precision") == "webgpu"
                ]
                self.assertEqual(len(webgpu_stats), 1)
                self.assertEqual(webgpu_stats[0]["cpu_tasks"], 0)
                self.assertGreater(webgpu_stats[0]["gpu_tasks"], 0)
                self.assertEqual(webgpu_stats[0]["resident_rounds"], 1)


if __name__ == "__main__":
    unittest.main()
