"""Parity tests for the native Apple Metal resident training executor."""

import unittest

import numpy as np

from ygaraty.backends.native.metal_training import (
    MetalTrainingExecutor,
    is_metal_available,
)
from ygaraty.training.convnet_webgpu import ConvBatch, ConvNetRecipe
from ygaraty.training.coordinator import Assignment
from ygaraty.training.trainer import Trainer


@unittest.skipUnless(is_metal_available(), "Requires Apple Silicon Metal")
class MetalTrainingParityTests(unittest.TestCase):
    def _check_parity(self, optimizer_kind, *, steps=4, batch_size=4, tol=5e-5):
        rng = np.random.default_rng(2026)
        batches = [
            ConvBatch(
                rng.integers(0, 256, (batch_size, 1, 28, 28), dtype=np.uint8),
                rng.integers(0, 10, (batch_size,), dtype=np.int64),
            )
            for _ in range(steps)
        ]
        recipe = ConvNetRecipe(
            dict(
                in_channels=1,
                height=28,
                width=28,
                channels=[4, 8, 8],
                residual=True,
            ),
            optimizer_kind=optimizer_kind,
        )
        w0 = recipe.initial_weights(2026)
        mnames = recipe.moment_names()
        m0 = {
            k: {n: np.zeros_like(w0[n]) for n in mnames[k]}
            for k in ("m", "v")
        }
        plans = [recipe.compile(b, i + 1) for i, b in enumerate(batches)]

        ref_trainer = Trainer("w0", recipe)
        ref_res = ref_trainer.run_round(
            Assignment("r0", 0, "w0", steps, w0), batches
        )

        ex = MetalTrainingExecutor(mixed_precision=False)
        try:
            mw, mm, losses, stats = ex.run_round(plans, w0, m0)
        finally:
            ex.close()

        self.assertGreater(stats["gpu_tasks"], 0)
        for name, expected in ref_trainer.weights.items():
            np.testing.assert_allclose(mw[name], expected, rtol=tol, atol=tol)
        for a, b in zip(losses, ref_res.losses):
            self.assertAlmostEqual(a, b, delta=tol)

    def test_convnet_adam_parity(self):
        self._check_parity("adam", tol=5e-6)

    def test_convnet_muon_parity(self):
        self._check_parity("muon", tol=5e-5)


if __name__ == "__main__":
    unittest.main()
