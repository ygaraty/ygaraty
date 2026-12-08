"""PLE history, bounded disk IO, and chunk-independent residual math."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from ygaraty.backends.webgpu.checkpoints.gguf_remote import TensorInfo
from ygaraty.backends.webgpu.checkpoints.qwen4_ple import (
    DiskRows,
    NgramConfig,
    NgramHistory,
    hc_combine,
    hc_mix,
    ple_forward,
)


class NgramTests(unittest.TestCase):
    def config(self):
        return NgramConfig(
            (23703573157769, 20109073645365, 8052911324071),
            (0, 10000019),
            (10000019, 10000079),
            1,
            248044,
        )

    def test_hash_unsigned_wrap_and_eos_reset(self):
        c = self.config()
        tokens = [19, 248044, 10, 248044, 10, 2147483647]
        rows = NgramHistory(c).rows(tokens)
        # Independent whole-history definition, with uint64 arithmetic
        # represented as low eight bytes (including multiplication overflow).
        expected = []
        for i, current in enumerate(tokens):
            context = [current]
            for j in (1, 2):
                previous = tokens[i - j] if i >= j else c.eos
                context.append(c.eos if c.eos in context[1:] else previous)
            products = [
                int.from_bytes((v * m).to_bytes(16, "little")[:8], "little")
                for v, m in zip(context, c.multipliers)
            ]
            expected.append(
                [
                    (products[0] ^ products[1]) % c.sizes[0],
                    (products[0] ^ products[1] ^ products[2]) % c.sizes[1]
                    + c.offsets[1],
                ]
            )
        np.testing.assert_array_equal(rows, expected)
        np.testing.assert_array_equal(rows[2], rows[4])

    def test_chunking_reset_and_independent_conversations(self):
        c = self.config()
        tokens = [1, 2, 3, 248044, 6, 8, 9]
        h = NgramHistory(c)
        got = np.concatenate(
            [h.rows(tokens[:2]), h.rows(tokens[2:5]), h.rows(tokens[5:])]
        )
        np.testing.assert_array_equal(got, NgramHistory(c).rows(tokens))
        h.reset()
        np.testing.assert_array_equal(h.rows(tokens), got)
        with self.assertRaises(ValueError):
            h.rows([-1])
        with self.assertRaises(ValueError):
            NgramConfig((1.0, 2), (0,), (10,), 1, 0)


class DiskTests(unittest.TestCase):
    def test_reads_only_requested_rows_and_evicts(self):
        data = np.arange(64 * 32, dtype="<f4").reshape(64, 32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table.gguf"
            path.write_bytes(b"header00" + data.tobytes())
            info = TensorInfo(
                "per_layer_token_embd.weight",
                "F32",
                data.shape,
                8,
                data.nbytes,
            )
            with DiskRows(path, info, cache_bytes=256) as store:
                np.testing.assert_array_equal(
                    store.read([2, 2, 5]), data[[2, 2, 5]]
                )
                self.assertEqual(store.bytes_read, 256)
                store.read([6])
                self.assertEqual(len(store.cache), 2)
                self.assertNotIn(2, store.cache)
                with self.assertRaises(ValueError):
                    store.read([64])
                with self.assertRaises(ValueError):
                    store.read([1.5])
            with self.assertRaises(ValueError):
                store.read([0])


class ResidualTests(unittest.TestCase):
    def test_zero_gates_mean_norm_and_plain_residual_add(self):
        x = np.arange(24, dtype=np.float32).reshape(2, 3, 4) + 1
        mixed, injection = hc_mix(
            x,
            np.ones((3, 4)),
            np.zeros((2, 12)),
            np.zeros((12, 2)),
            np.zeros((3, 12)),
        )
        expected = (x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)).mean(
            1
        ) / 2
        np.testing.assert_allclose(mixed, expected, rtol=1e-6)
        np.testing.assert_allclose(
            hc_combine(x, mixed, injection), x + mixed[:, None, :]
        )

    def test_ple_prefill_matches_incremental_with_dilation(self):
        rng = np.random.default_rng(42)

        def rand(shape):
            return rng.normal(0, 0.1, shape).astype(np.float32)

        x, emb = rand((11, 4, 8)), rand((11, 8))
        weights = {
            "key": rand((32, 8)),
            "value": rand((8, 8)),
            "norm_key": rand((4, 8)),
            "norm_query": rand((4, 8)),
            "norm_conv": rand((4, 8)),
            "conv": rand((32, 4)),
        }
        history = np.zeros((9, 32), np.float32)
        full, final = ple_forward(x, emb, weights, history)
        chunks = []
        for a, b in [(0, 1), (1, 4), (4, 8), (8, 11)]:
            out, history = ple_forward(x[a:b], emb[a:b], weights, history)
            chunks.append(out)
        np.testing.assert_allclose(
            np.concatenate(chunks), full, rtol=1e-5, atol=1e-7
        )
        np.testing.assert_allclose(history, final, rtol=1e-5, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
