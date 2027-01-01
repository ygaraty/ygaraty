"""End-to-end tests for generic ShapeTape-driven 1F1B Pipeline Parallelism."""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from ygaraty.backends.native.training.executor import (
    NativeTrainingExecutor,
    is_native_training_available,
)
from ygaraty.compiler.planners.partition import partition_compiled_tape_for_pipeline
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
from ygaraty.training.collectives import P2PChannel
from ygaraty.training.lan_1f1b_transformer import (
    _direct_endpoint_sum_tensors,
    load_pipeline_checkpoint,
    open_pipeline_channels_rendezvous,
    run_recipe_pipeline_stage,
)
from ygaraty.training.lan_diloco_transformer import load_recipe_training_data
from ygaraty.training.recipe_loader import load_recipe_file

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES_DIR = REPO_ROOT / "recipes"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _open_stage_channels(num_stages: int) -> list[tuple[P2PChannel | None, P2PChannel | None]]:
    """Open S-1 loopback TCP P2PChannels connecting stage s -> s+1."""
    if num_stages <= 1:
        return [(None, None)]
    ports = [_free_port() for _ in range(num_stages - 1)]
    prev_chans: list[P2PChannel | None] = [None] * num_stages
    next_chans: list[P2PChannel | None] = [None] * num_stages
    errors: list[Exception] = []

    def _listen(link_idx: int):
        try:
            prev_chans[link_idx + 1] = P2PChannel.listen_accept(
                "127.0.0.1", ports[link_idx], timeout=15.0
            )
        except Exception as exc:
            errors.append(exc)

    def _connect(link_idx: int):
        try:
            next_chans[link_idx] = P2PChannel.connect(
                "127.0.0.1", ports[link_idx], timeout=15.0
            )
        except Exception as exc:
            errors.append(exc)

    threads: list[threading.Thread] = []
    for i in range(num_stages - 1):
        t_l = threading.Thread(target=_listen, args=(i,), daemon=True)
        t_c = threading.Thread(target=_connect, args=(i,), daemon=True)
        t_l.start()
        t_c.start()
        threads.extend([t_l, t_c])
    for t in threads:
        t.join(15.0)
    if errors:
        raise errors[0]
    return [(prev_chans[s], next_chans[s]) for s in range(num_stages)]


def _run_multistage(
    recipe_path: Path,
    *,
    num_stages: int,
    steps: int = 3,
    num_microbatches: int = 4,
    backend: str = "cpu",
    mixed_precision: bool = False,
    wire_dtype: str = "f32le",
    async_p2p: bool = True,
    seed: int = 2026,
    layer_split: list[int] | None = None,
    stage_capacities: list[float] | None = None,
    data_path: Path | None = None,
    checkpoint_dir: Path | None = None,
    resume_dir: Path | None = None,
    eval_interval: int = 0,
) -> list[dict]:
    loaded = load_recipe_file(recipe_path)
    bundle = loaded.to_diloco_bundle()
    data_bundle = load_recipe_training_data(
        bundle,
        data_path=data_path,
        synthetic=(data_path is None),
        seed=seed,
    )
    chans = _open_stage_channels(num_stages)
    results: list[dict | None] = [None] * num_stages
    errors: list[Exception] = []

    def _run_stage(s: int):
        try:
            # Each stage gets its own forward ShapeTape copy.
            st_compiled = loaded.to_shape_tape(backward=False)
            resume_p = (
                Path(resume_dir) / f"stage_{s}.npz"
                if resume_dir is not None
                else None
            )
            results[s] = run_recipe_pipeline_stage(
                compiled=st_compiled,
                recipe_bundle=bundle,
                stage_id=s,
                num_stages=num_stages,
                steps=steps,
                num_microbatches=num_microbatches,
                data_bundle=data_bundle,
                prev_chan=chans[s][0],
                next_chan=chans[s][1],
                seed=seed,
                mixed_precision=mixed_precision,
                backend=backend,
                layer_split=layer_split,
                stage_capacities=stage_capacities,
                wire_dtype=wire_dtype,
                async_p2p=async_p2p,
                checkpoint_dir=checkpoint_dir,
                resume_from=resume_p,
                eval_interval=eval_interval,
                eval_batches=2,
                return_weights=True,
            )
        except Exception as exc:
            errors.append(exc)

    try:
        if num_stages == 1:
            _run_stage(0)
        else:
            threads = [
                threading.Thread(target=_run_stage, args=(s,), daemon=True)
                for s in range(num_stages)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(90.0)
        if errors:
            raise errors[0]
        return [r for r in results if r is not None]
    finally:
        for p, n in chans:
            if p is not None:
                p.close()
            if n is not None:
                n.close()


class Generic1F1BPipelineTests(unittest.TestCase):
    def test_partition_handles_multihop_skip_tied_weights_and_capacities(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("recipes/ directory not present")
        loaded = load_recipe_file(RECIPES_DIR / "transformer_translation.json")
        compiled = loaded.to_shape_tape(backward=False)
        part = partition_compiled_tape_for_pipeline(compiled, num_stages=3)
        stages = part["stages"]
        self.assertEqual(len(stages), 3)
        # Adjacent boundaries must match identically in order and names.
        for s in range(2):
            self.assertEqual(
                stages[s]["boundary_outputs"], stages[s + 1]["boundary_inputs"]
            )
            self.assertGreaterEqual(len(stages[s]["boundary_outputs"]), 1)
        # Encoder-decoder translation ties tok_emb across encoder, decoder, and lm_head.
        self.assertIn("tok_emb", part["tied_parameters"])
        self.assertGreaterEqual(len(part["tied_parameters"]["tok_emb"]), 2)

        # Uneven heterogeneous capacities via cost.py on Llama recipe.
        llama = load_recipe_file(RECIPES_DIR / "llama_tiny.py").to_shape_tape(
            backward=False
        )
        part_llama = partition_compiled_tape_for_pipeline(
            llama, num_stages=2, stage_capacities=[3.0, 1.0]
        )
        self.assertEqual(len(part_llama["stages"]), 2)
        self.assertEqual(
            part_llama["stages"][0]["boundary_outputs"],
            part_llama["stages"][1]["boundary_inputs"],
        )

    def test_exact_parity_3stage_1f1b_vs_1stage_across_recipes_and_optimizers(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("recipes/ directory not present")

        # 1. Bundled recipes: Llama (Muon), Encoder-Decoder (tied tok_emb + cross-attn), ConvNet (Muon)
        for rel in (
            "llama_tiny.py",
            "transformer_translation.json",
            "convnet_fashion_mnist.json",
        ):
            with self.subTest(recipe=rel):
                ref = _run_multistage(
                    RECIPES_DIR / rel,
                    num_stages=1,
                    steps=2,
                    num_microbatches=4,
                    backend="cpu",
                )[0]
                pipe = _run_multistage(
                    RECIPES_DIR / rel,
                    num_stages=3,
                    steps=2,
                    num_microbatches=4,
                    backend="cpu",
                    wire_dtype="f32le",
                    async_p2p=True,
                )
                np.testing.assert_allclose(
                    pipe[-1]["losses"], ref["losses"], rtol=1e-4, atol=1e-4
                )
                # Verify every stage parameter matches single-stage training!
                seen_params: dict[str, np.ndarray] = {}
                for st in pipe:
                    for k, w in st["weights"].items():
                        np.testing.assert_allclose(
                            w, ref["weights"][k], rtol=1e-4, atol=1e-4
                        )
                        if k in seen_params:
                            # Tied parameters across stages stay synchronized!
                            np.testing.assert_allclose(
                                w, seen_params[k], rtol=1e-6, atol=1e-6
                            )
                        seen_params[k] = w
                self.assertEqual(set(seen_params), set(ref["weights"]))

    def test_global_grad_clipping_weight_decay_cosine_lr_and_sgd_multiloss_parity(self):
        rng = np.random.default_rng(99)
        x_all = rng.normal(0.0, 1.0, size=(64, 8)).astype(np.float32)
        w_true = rng.normal(0.0, 0.7, size=(8, 3)).astype(np.float32)
        y_all = (np.maximum(x_all, 0.0) @ w_true).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            npz_path = tmp_path / "reg.npz"
            np.savez(
                npz_path,
                **{
                    "train/x": x_all[:48],
                    "train/targets": y_all[:48],
                    "val/x": x_all[48:],
                    "val/targets": y_all[48:],
                },
            )
            # 1. MSE MLP with AdamW + weight_decay + true global clip_norm + cosine LR
            mlp_dict = ModelSpec(
                name="pipe-clip-adamw",
                inputs={"x": Input((4, 8)), "targets": Input((4, 3))},
                layers=[
                    Linear(16, bias=True, name="fc1"),
                    Activation("relu"),
                    Linear(16, bias=True, name="fc2"),
                    Activation("relu"),
                    Linear(3, bias=True, name="fc3"),
                ],
                loss=MSE(targets="targets"),
                optimizer=AdamW(lr=0.05, weight_decay=0.05, clip_norm=0.25),
            ).to_dict()
            mlp_dict["optimizer"]["lr_schedule"] = "cosine"
            mlp_dict["optimizer"]["warmup_steps"] = 1
            mlp_dict["optimizer"]["total_steps"] = 4
            mlp_path = tmp_path / "mlp.json"
            mlp_path.write_text(json.dumps(mlp_dict), encoding="utf-8")

            ref = _run_multistage(
                mlp_path,
                num_stages=1,
                steps=3,
                num_microbatches=4,
                backend="cpu",
                data_path=npz_path,
                eval_interval=1,
            )[0]
            pipe = _run_multistage(
                mlp_path,
                num_stages=3,
                steps=3,
                num_microbatches=4,
                backend="cpu",
                data_path=npz_path,
                eval_interval=1,
            )
            np.testing.assert_allclose(
                pipe[-1]["losses"], ref["losses"], rtol=1e-4, atol=1e-4
            )
            self.assertEqual(len(pipe[-1]["val_losses"]), 3)
            np.testing.assert_allclose(
                [v["loss"] for v in pipe[-1]["val_losses"]],
                [v["loss"] for v in ref["val_losses"]],
                rtol=1e-4,
                atol=1e-4,
            )
            for st in pipe:
                for k, w in st["weights"].items():
                    np.testing.assert_allclose(
                        w, ref["weights"][k], rtol=1e-4, atol=1e-4
                    )

            # 2. Multi-loss DAG with stateless SGD (zero optimizer moments)
            sgd_path = tmp_path / "multi_sgd.json"
            sgd_path.write_text(
                json.dumps(
                    ModelSpec(
                        name="pipe-multi-sgd",
                        inputs={
                            "x": Input((4, 8)),
                            "cls_targets": Input((4,), dtype="int32"),
                            "reg_targets": Input((4, 3)),
                        },
                        layers=[
                            Linear(12, bias=True, name="trunk1"),
                            Activation("relu"),
                            Linear(10, bias=True, name="trunk2"),
                            Activation("relu", wire_out="h"),
                            Linear(4, bias=True, wire_in="h", name="cls", wire_out="cls_out"),
                            Linear(3, bias=True, wire_in="h", name="reg", wire_out="reg_out"),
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
            ref_sgd = _run_multistage(
                sgd_path, num_stages=1, steps=2, num_microbatches=4, backend="cpu"
            )[0]
            pipe_sgd = _run_multistage(
                sgd_path, num_stages=2, steps=2, num_microbatches=4, backend="cpu"
            )
            np.testing.assert_allclose(
                pipe_sgd[-1]["losses"], ref_sgd["losses"], rtol=1e-4, atol=1e-4
            )
            for st in pipe_sgd:
                for k, w in st["weights"].items():
                    np.testing.assert_allclose(
                        w, ref_sgd["weights"][k], rtol=1e-4, atol=1e-4
                    )

    def test_checkpoint_save_and_resume_matches_uninterrupted_training(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("recipes/ directory not present")
        recipe_path = RECIPES_DIR / "llama_tiny.py"
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "ckpt"
            full = _run_multistage(
                recipe_path,
                num_stages=2,
                steps=4,
                num_microbatches=4,
                backend="cpu",
                eval_interval=2,
            )
            part1 = _run_multistage(
                recipe_path,
                num_stages=2,
                steps=2,
                num_microbatches=4,
                backend="cpu",
                checkpoint_dir=ckpt_dir,
                eval_interval=2,
            )
            for s in range(2):
                p = ckpt_dir / f"stage_{s}.npz"
                self.assertTrue(p.is_file())
                w, m, meta = load_pipeline_checkpoint(p)
                self.assertEqual(meta["step"], 2)
                self.assertEqual(meta["stage_id"], s)
                self.assertEqual(len(w), len(part1[s]["weights"]))

            part2 = _run_multistage(
                recipe_path,
                num_stages=2,
                steps=2,
                num_microbatches=4,
                backend="cpu",
                resume_dir=ckpt_dir,
                eval_interval=2,
            )
            combined_losses = part1[-1]["losses"] + part2[-1]["losses"]
            np.testing.assert_allclose(
                combined_losses, full[-1]["losses"], rtol=1e-5, atol=1e-5
            )
            for s in range(2):
                for k, w in part2[s]["weights"].items():
                    np.testing.assert_allclose(
                        w, full[s]["weights"][k], rtol=1e-5, atol=1e-5
                    )

    def test_native_gpu_3stage_1f1b_matches_1stage_when_available(self):
        if not RECIPES_DIR.is_dir() or not is_native_training_available():
            self.skipTest("Native GPU runtime not available")
        try:
            probe = NativeTrainingExecutor(mixed_precision=False)
            probe.close()
        except Exception as exc:
            self.skipTest(f"Native GPU context unavailable: {exc}")

        for rel in ("llama_tiny.py", "transformer_translation.json"):
            with self.subTest(recipe=rel):
                ref = _run_multistage(
                    RECIPES_DIR / rel,
                    num_stages=1,
                    steps=2,
                    num_microbatches=4,
                    backend="auto",
                    mixed_precision=False,
                )[0]
                pipe = _run_multistage(
                    RECIPES_DIR / rel,
                    num_stages=3,
                    steps=2,
                    num_microbatches=4,
                    backend="auto",
                    mixed_precision=False,
                    wire_dtype="f32le",
                    async_p2p=True,
                )
                self.assertNotEqual(pipe[0]["backend"], "cpu")
                np.testing.assert_allclose(
                    pipe[-1]["losses"], ref["losses"], rtol=2e-3, atol=2e-3
                )
                for st in pipe:
                    for k, w in st["weights"].items():
                        np.testing.assert_allclose(
                            w, ref["weights"][k], rtol=2e-3, atol=2e-3
                        )

    def test_rendezvous_auto_wires_3stage_pipeline_with_capacities(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("recipes/ directory not present")
        recipe_path = RECIPES_DIR / "llama_tiny.py"
        loaded = load_recipe_file(recipe_path)
        bundle = loaded.to_diloco_bundle()
        data_bundle = load_recipe_training_data(bundle, synthetic=True, seed=2026)
        r_port = _free_port()
        caps_in = [3.0, 2.0, 1.0]
        results: list[dict | None] = [None, None, None]
        seen_caps: list[list[float] | None] = [None, None, None]
        errors: list[Exception] = []

        def _worker(s: int):
            p_ch = n_ch = None
            try:
                p_ch, n_ch, gathered_caps = open_pipeline_channels_rendezvous(
                    stage_id=s,
                    num_stages=3,
                    rendezvous_host="127.0.0.1",
                    rendezvous_port=r_port,
                    capacity=caps_in[s],
                    advertise_host="127.0.0.1",
                    timeout=15.0,
                )
                seen_caps[s] = gathered_caps
                st_compiled = loaded.to_shape_tape(backward=False)
                results[s] = run_recipe_pipeline_stage(
                    compiled=st_compiled,
                    recipe_bundle=bundle,
                    stage_id=s,
                    num_stages=3,
                    steps=2,
                    num_microbatches=4,
                    data_bundle=data_bundle,
                    prev_chan=p_ch,
                    next_chan=n_ch,
                    seed=2026,
                    mixed_precision=False,
                    backend="cpu",
                    stage_capacities=gathered_caps,
                    wire_dtype="f32le",
                    async_p2p=True,
                )
            except Exception as exc:
                errors.append(exc)
            finally:
                if p_ch is not None:
                    p_ch.close()
                if n_ch is not None:
                    n_ch.close()

        threads = [threading.Thread(target=_worker, args=(s,), daemon=True) for s in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30.0)
        if errors:
            raise errors[0]
        for s in range(3):
            self.assertEqual(seen_caps[s], caps_in)
            self.assertIsNotNone(results[s])
        self.assertEqual(len(results[2]["losses"]), 2)
        self.assertTrue(all(np.isfinite(x) for x in results[2]["losses"]))

    def test_sparse_tied_embedding_sync_and_1hop_shortcut_exact_parity(self):
        # Verify sparse active-row packing cuts wire bytes drastically while preserving exact sum.
        rng = np.random.default_rng(42)
        vocab, dim = 4096, 64
        g_sparse = np.zeros((vocab, dim), dtype=np.float32)
        active = np.array([3, 17, 105, 512, 2048, 3999], dtype=np.int64)
        g_sparse[active] = rng.normal(0.0, 1.0, size=(len(active), dim)).astype(np.float32)
        g_dense = rng.normal(0.0, 0.2, size=(vocab, dim)).astype(np.float32)

        chans = _open_stage_channels(2)
        c0 = chans[0][1]
        c1 = chans[1][0]
        assert c0 is not None and c1 is not None
        out0: dict[str, np.ndarray] = {}
        out1: dict[str, np.ndarray] = {}
        errs: list[Exception] = []

        def _s0():
            try:
                out0.update(
                    _direct_endpoint_sum_tensors(
                        0, 3, c0, {"tok_emb": g_sparse}, tag=30500, dtype="f32le"
                    )
                )
            except Exception as exc:
                errs.append(exc)

        def _s2():
            try:
                out1.update(
                    _direct_endpoint_sum_tensors(
                        2, 3, c1, {"tok_emb": g_dense}, tag=30500, dtype="f32le"
                    )
                )
            except Exception as exc:
                errs.append(exc)

        t0 = threading.Thread(target=_s0, daemon=True)
        t1 = threading.Thread(target=_s2, daemon=True)
        t0.start()
        t1.start()
        t0.join(15.0)
        t1.join(15.0)
        c0.close()
        c1.close()
        if errs:
            raise errs[0]

        expected = g_sparse + g_dense
        np.testing.assert_allclose(out0["tok_emb"], expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out1["tok_emb"], expected, rtol=1e-6, atol=1e-6)
        # Stage 0 sent only 6 active rows (~1.6 KB) instead of 4096 rows (~1.05 MB)!
        self.assertLess(c0.bytes_sent, 16 * 1024)
        self.assertGreater(c1.bytes_sent, 900 * 1024)

        # End-to-end 3-stage rendezvous with include_tied_shortcut=True on a real-text tied-embedding recipe (vocab=512)
        docs_dir = RECIPES_DIR.parent / "docs"
        with tempfile.TemporaryDirectory() as tmp:
            sparse_recipe = Path(tmp) / "tied_sparse_lm.json"
            sparse_recipe.write_text(
                json.dumps(
                    {
                        "name": "tied-sparse-lm-512",
                        "inputs": {
                            "tokens": {"dtype": "int32", "shape": [2, 8]},
                            "targets": {"dtype": "int32", "shape": [2, 8]},
                        },
                        "layers": [
                            {"op": "embedding", "input": "tokens", "vocab": 512, "dim": 16, "name": "tok_emb"},
                            {"op": "rope", "heads": 2, "theta": 10000.0},
                            {
                                "repeat": 3,
                                "prefix": "l",
                                "layers": [
                                    {
                                        "op": "residual",
                                        "layers": [
                                            {"op": "layer_norm", "eps": 1e-5, "name": "ln1"},
                                            {"op": "mha_causal", "heads": 2, "name": "attn"},
                                        ],
                                    },
                                    {
                                        "op": "residual",
                                        "layers": [
                                            {"op": "layer_norm", "eps": 1e-5, "name": "ln2"},
                                            {"op": "linear", "out": 32, "bias": False, "name": "ffn_up"},
                                            {"op": "relu"},
                                            {"op": "linear", "out": 16, "bias": False, "name": "ffn_down"},
                                        ],
                                    },
                                ],
                            },
                            {"op": "layer_norm", "eps": 1e-5, "name": "ln_f"},
                            {"op": "linear", "out": 512, "bias": False, "tie": "tok_emb", "name": "lm_head"},
                        ],
                        "loss": {"op": "cross_entropy", "targets": "targets"},
                        "optimizer": {"kind": "adam", "lr": 0.002},
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_recipe_file(sparse_recipe)
            bundle = loaded.to_diloco_bundle()
            data_bundle = load_recipe_training_data(
                bundle,
                corpus_root=docs_dir if docs_dir.is_dir() else None,
                synthetic=not docs_dir.is_dir(),
                seed=2026,
            )
            if docs_dir.is_dir():
                self.assertIsNotNone(data_bundle["train_tokens"])
                self.assertGreater(len(data_bundle["train_tokens"]), 1000)
            r_port = _free_port()
            pipe_res: list[dict | None] = [None, None, None]
            errs2: list[Exception] = []

            def _run_ep(s: int):
                p_ch = n_ch = t_ch = None
                try:
                    p_ch, n_ch, _, t_ch = open_pipeline_channels_rendezvous(
                        stage_id=s,
                        num_stages=3,
                        rendezvous_host="127.0.0.1",
                        rendezvous_port=r_port,
                        advertise_host="127.0.0.1",
                        timeout=15.0,
                        include_tied_shortcut=True,
                    )
                    pipe_res[s] = run_recipe_pipeline_stage(
                        compiled=loaded.to_shape_tape(backward=False),
                        recipe_bundle=bundle,
                        stage_id=s,
                        num_stages=3,
                        steps=2,
                        num_microbatches=4,
                        data_bundle=data_bundle,
                        prev_chan=p_ch,
                        next_chan=n_ch,
                        tied_chan=t_ch,
                        tied_shortcut_enabled=True,
                        seed=2026,
                        mixed_precision=False,
                        backend="cpu",
                        wire_dtype="f32le",
                        return_weights=True,
                    )
                except Exception as exc:
                    errs2.append(exc)
                finally:
                    for ch in (p_ch, n_ch, t_ch):
                        if ch is not None:
                            ch.close()

            threads = [threading.Thread(target=_run_ep, args=(s,), daemon=True) for s in range(3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(30.0)
            if errs2:
                raise errs2[0]
            ref = run_recipe_pipeline_stage(
                compiled=loaded.to_shape_tape(backward=False),
                recipe_bundle=bundle,
                stage_id=0,
                num_stages=1,
                steps=2,
                num_microbatches=4,
                data_bundle=data_bundle,
                prev_chan=None,
                next_chan=None,
                seed=2026,
                mixed_precision=False,
                backend="cpu",
                wire_dtype="f32le",
                return_weights=True,
            )
            np.testing.assert_allclose(pipe_res[2]["losses"], ref["losses"], rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(
                pipe_res[0]["weights"]["tok_emb"],
                pipe_res[2]["weights"]["tok_emb"],
                rtol=1e-6,
                atol=1e-6,
            )
            # Stage 1 bypassed tied-embedding sync completely (no tied_sync_stats on Stage 1)
            self.assertNotIn("tied_sync_stats", pipe_res[1])
            self.assertIn("tied_sync_stats", pipe_res[0])
            # Sparse active-row packing fired on Stage 0 (<= 64 active tokens out of 512 vocab!)
            self.assertEqual(pipe_res[0]["tied_sync_stats"]["sparse_tensors"], 2)
            self.assertLess(pipe_res[0]["tied_sync_stats"]["density_pct"], 25.0)


if __name__ == "__main__":
    unittest.main()
