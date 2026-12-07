"""Bounded-memory Qwen4 GGUF numerical reference (text, no MTP).

This is the independent CPU oracle for the experimental GPU stage, not a production
backend. Context is capped at the QSA budget: every visible pool is then
selected, so causal dense attention is equivalent to sparse selection. Longer
contexts are rejected, not silently approximated. Four residual streams cross
layer boundaries. The PLE table stays on disk with a bounded decoded-row cache.
"""

from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import math
import os

import numpy as np

from . import gguf_remote
from .moe_gguf import rms_norm, rope_halves, grouped_attention
from .qwen35_gguf import Tensor
from .qwen4_ple import (
    DiskRows,
    NgramConfig,
    NgramHistory,
    hc_mix,
    hc_combine,
    ple_forward,
    sigmoid,
)


class Model:
    """Read packed slices only; never dequantize an entire stacked expert table."""

    family = "qwen4"

    def __init__(self, path, *, cache_bytes=256 << 20):
        path = Path(path)
        expected = [
            path.with_name(n) for n in gguf_remote.split_names(path.name)
        ]
        ngram_env = os.getenv("YGARATY_QWEN4_NGRAM_GGUF")
        if all(p.is_file() for p in expected) and not ngram_env:
            self.paths = expected
            self.header = gguf_remote.read_split_headers(self.paths)
        else:
            # Support single-shard quantized GGUF paired with a separate n-gram GGUF
            # (e.g. ISTA-DASLab GSQ-RCO 00001-of-00002 + ngram-Q8_0 / existing IQ4_NL shard).
            self.paths = [path]
            self.header = gguf_remote.read_header(path)
            if "per_layer_token_embd.weight" not in self.header.tensors:
                candidates = []
                if ngram_env:
                    candidates.append(Path(ngram_env).expanduser())
                for name in (
                    "Qwen4-35B-A3B-ngram-Q8_0.gguf",
                    "Qwen4-35B-A3B-ngram-BF16.gguf",
                ):
                    candidates.append(path.with_name(name))
                    candidates.append(path.parent / "ngram" / name)
                ngram_path = next((p for p in candidates if p.is_file()), None)
                if ngram_path is None:
                    raise FileNotFoundError(
                        "Missing n-gram shard for Qwen4 GGUF; place shard 2 alongside "
                        "shard 1 or set YGARATY_QWEN4_NGRAM_GGUF"
                    )
                ng_header = gguf_remote.read_header(ngram_path)
                if "per_layer_token_embd.weight" not in ng_header.tensors:
                    raise ValueError(
                        f"N-gram GGUF {ngram_path} does not contain per_layer_token_embd.weight"
                    )
                self.paths.append(ngram_path)
                ple_t = ng_header.tensors["per_layer_token_embd.weight"]
                ple_t.shard = 1
                self.header.tensors["per_layer_token_embd.weight"] = ple_t
        h = self.header
        if h.architecture() != "qwen4exp":
            raise ValueError("Expected a Qwen4 qwen4exp GGUF")
        if cache_bytes < 0:
            raise ValueError("Negative tensor cache budget")
        self.cache_limit, self.cache_size = cache_bytes, 0
        self.cache = OrderedDict()
        self.fds = []
        self.ple = None
        try:
            for p in self.paths:
                self.fds.append(os.open(p, os.O_RDONLY))
            for t in h.tensors.values():
                if (
                    t.offset < 0
                    or t.offset + t.nbytes
                    > os.fstat(self.fds[t.shard]).st_size
                ):
                    raise ValueError(f"Truncated tensor: {t.name}")
            nextn = int(h.get("nextn_predict_layers") or 0)
            total_blocks = int(h.get("block_count"))
            trunk_layers = total_blocks - nextn if nextn > 0 and total_blocks > nextn else total_blocks
            self.config = SimpleNamespace(
                layers=trunk_layers,
                hidden=int(h.get("embedding_length")),
                hc=int(h.get("hyper_connection.count")),
                eps=float(h.get("attention.layer_norm_rms_epsilon")),
                heads=int(h.get("attention.head_count")),
                kv_heads=int(h.get("attention.head_count_kv")),
                head_dim=int(h.get("attention.key_length")),
                rope_dims=int(h.get("rope.dimension_count")),
                rope_theta=float(h.get("rope.freq_base")),
                kh=int(h.get("ssm.group_count")),
                vh=int(h.get("ssm.time_step_rank")),
                dh=int(h.get("ssm.state_size")),
                kernel=int(h.get("ssm.conv_kernel")),
                top_k=int(h.get("expert_used_count")),
                experts=int(h.get("expert_count")),
                context=int(h.get("attention.indexer.top_k")),
                recurrent=tuple(h.get("attention.recurrent_layers"))[:trunk_layers],
                ple_layers=tuple(h.get("ple.layers")),
                ple_kernel=int(h.get("ple.conv_kernel")),
            )
            c = self.config
            if (
                c.layers != len(c.recurrent)
                or c.layers < 1
                or c.hc < 1
                or c.kh < 1
                or c.vh < 1
                or c.kv_heads < 1
                or c.heads < 1
                or c.vh % c.kh
                or c.heads % c.kv_heads
                or not 1 <= c.top_k <= c.experts
                or c.kernel < 2
                or c.context < 1
            ):
                raise ValueError("Unsupported Qwen4 geometry")
            if (
                len(c.ple_layers) != 1
                or not 0 <= c.ple_layers[0] < c.layers
                or not c.recurrent[c.ple_layers[0]]
            ):
                raise ValueError(
                    "Expected one PLE layer before a recurrent mixer"
                )
            self.ngram = NgramConfig.from_header(h)
            t = h.tensors["per_layer_token_embd.weight"]
            if (
                t.kind not in ("IQ4_NL", "Q8_0", "BF16")
                or max(
                    o + s for o, s in zip(self.ngram.offsets, self.ngram.sizes)
                )
                > t.shape[0]
            ):
                raise ValueError("Expected a complete IQ4_NL, Q8_0 or BF16 PLE table")
            self.ple = DiskRows(self.paths[t.shard], t)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.ple is not None:
            self.ple.close()
        for fd in self.fds:
            os.close(fd)
        self.fds = []
        self.cache.clear()
        self.cache_size = 0

    def manifest(self):
        """Private local-file manifest for the native WebGPU stage.

        Paths identify existing local shards; the result contains no weights.
        Hash multipliers are strings to preserve uint64 precision in JavaScript.
        """
        return {
            "paths": [str(p.resolve()) for p in self.paths],
            "config": vars(self.config).copy(),
            "tensors": {
                name: {**asdict(t), "row_bytes": t.row_bytes}
                for name, t in self.header.tensors.items()
            },
            "ngram": {
                **asdict(self.ngram),
                "multipliers": [str(v) for v in self.ngram.multipliers],
            },
        }

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def weight(self, name, *, expert=None, start=None, count=None):
        if name == "per_layer_token_embd.weight":
            raise ValueError(
                "Use bounded PLE row lookup, not whole-table loading"
            )
        key = (name, expert, start, count)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        t = self.header.tensors[name]
        shape, offset, size = t.shape, t.offset, t.nbytes
        if expert is not None:
            if len(shape) != 3 or not 0 <= expert < shape[0]:
                raise ValueError("Expert index outside stacked tensor")
            size //= shape[0]
            offset += expert * size
            shape = shape[1:]
        elif len(shape) == 3 and "_exps." in name:
            raise ValueError("Select one expert before dequantization")
        if start is not None:
            if (
                len(shape) != 2
                or count is None
                or start < 0
                or count < 0
                or start + count > shape[0]
            ):
                raise ValueError("Matrix row slice outside tensor")
            offset += start * t.row_bytes
            size = count * t.row_bytes
            shape = (count, shape[1])
        raw = os.pread(self.fds[t.shard], size, offset)
        if len(raw) != size:
            raise ValueError("Truncated tensor read")
        value = Tensor(
            name, t.kind, shape, np.frombuffer(raw, np.uint8)
        ).dequantize()
        if value.nbytes <= self.cache_limit:
            while (
                self.cache
                and self.cache_size + value.nbytes > self.cache_limit
            ):
                self.cache_size -= self.cache.popitem(last=False)[1].nbytes
            self.cache[key] = value
            self.cache_size += value.nbytes
        return value

    def project(self, name, x, *, expert=None):
        t = self.header.tensors[name]
        rows = t.shape[-2]
        if rows > 16384 and expert is None:
            return np.concatenate(
                [
                    x @ self.weight(name, start=i, count=min(2048, rows - i)).T
                    for i in range(0, rows, 2048)
                ],
                axis=-1,
            )
        return x @ self.weight(name, expert=expert).T

    def embed(self, tokens):
        t = self.header.tensors["token_embd.weight"]
        if any(
            not isinstance(i, (int, np.integer)) or not 0 <= i < t.shape[0]
            for i in tokens
        ):
            raise ValueError("Token outside vocabulary")
        x = np.concatenate(
            [self.weight(t.name, start=int(i), count=1) for i in tokens]
        )
        return np.repeat(x[:, None, :], self.config.hc, axis=1)

    def mix(self, prefix, x, head=False):
        c = self.config
        w = lambda suffix: self.weight(prefix + suffix + ".weight")
        norm = w("_norm").reshape(c.hc, c.hidden)
        merged = prefix + "_down_inject.weight"
        if merged in self.header.tensors:
            down_inject = self.weight(merged)
            down, inject = down_inject[: -c.hc], down_inject[-c.hc :]
        else:
            down, inject = w("_down"), None if head else w("_inject")
        return hc_mix(x, norm, down, w("_up"), inject, eps=c.eps)

    def logits(self, hidden):
        mixed, _ = self.mix("output_hc", hidden, head=True)
        name = (
            "output.weight"
            if "output.weight" in self.header.tensors
            else "token_embd.weight"
        )
        return self.project(name, mixed)


class StageReference:
    """Stateful contiguous layer range. Pass token IDs at every stage for PLE.

    No MTP, images, prefix-cache mutation or contexts beyond the QSA budget.
    A fresh instance is required for each conversation. CPU float32 execution.
    """

    def __init__(self, model, first=0, last=None):
        self.model, self.c = model, model.config
        self.first, self.last = (
            first,
            model.config.layers if last is None else last,
        )
        if not 0 <= self.first < self.last <= self.c.layers:
            raise ValueError("Invalid layer range")
        self.position = 0
        self.history = NgramHistory(model.ngram)
        self.states = {}

    def __call__(self, tokens, hidden=None, trace=None):
        m, c = self.model, self.c
        if not len(tokens) or self.position + len(tokens) > c.context:
            raise ValueError(
                f"Qwen4 reference supports 1..{c.context} total tokens"
            )
        if hidden is None and self.first != 0:
            raise ValueError(
                "A later stage requires all four residual streams"
            )
        x = (
            m.embed(tokens)
            if hidden is None
            else np.asarray(hidden, np.float32)
        )
        if (
            x.shape != (len(tokens), c.hc, c.hidden)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid Qwen4 stage boundary")
        rows = self.history.rows(tokens)
        for i in range(self.first, self.last):
            prefix = f"blk.{i}."
            state = self.states.setdefault(i, {})
            if i in c.ple_layers:
                w = {
                    k: m.weight(prefix + "ple_" + k + ".weight")
                    for k in (
                        "key",
                        "value",
                        "norm_key",
                        "norm_query",
                        "norm_conv",
                    )
                }
                for k in ("norm_key", "norm_query", "norm_conv"):
                    w[k] = w[k].reshape(c.hc, c.hidden)
                w["conv"] = m.weight(prefix + "ple_conv1d.weight")
                dilation = len(m.ngram.multipliers)
                hist = state.get(
                    "ple",
                    np.zeros(
                        ((c.ple_kernel - 1) * dilation, c.hc * c.hidden),
                        np.float32,
                    ),
                )
                embeddings = m.ple.read(rows).reshape(len(tokens), -1)
                x, state["ple"] = ple_forward(
                    x, embeddings, w, hist, dilation=dilation, eps=c.eps
                )
            h, injection = m.mix(prefix + "hc_attn", x)
            out = (
                self.linear(prefix, h, state)
                if c.recurrent[i]
                else self.attention(prefix, h, state)
            )
            x = hc_combine(x, out, injection)
            h, injection = m.mix(prefix + "hc_ffn", x)
            x = hc_combine(x, self.moe(prefix, h), injection).astype(
                np.float32
            )
            if trace is not None:
                trace(i, x)
        self.position += len(tokens)
        return x

    def linear(self, p, x, s):
        m, c = self.model, self.c
        w = lambda n: m.weight(p + n)
        mm = lambda n: m.project(p + n + ".weight", x)
        channels = (2 * c.kh + c.vh) * c.dh
        if p + "attn_qkv_gate.weight" in m.header.tensors:
            both = mm("attn_qkv_gate")
            raw, z = both[:, :channels], both[:, channels:]
        else:
            raw, z = mm("attn_qkv"), mm("attn_gate")
        if p + "ssm_beta_alpha.weight" in m.header.tensors:
            ba = mm("ssm_beta_alpha")
            beta, alpha = ba[:, : c.vh], ba[:, c.vh :]
        else:
            beta, alpha = mm("ssm_beta"), mm("ssm_alpha")
        hist = np.concatenate(
            (
                s.get("conv", np.zeros((c.kernel - 1, channels), np.float32)),
                raw,
            )
        )
        conv_w = w("ssm_conv1d.weight")
        conv = sum(
            hist[j : j + len(x)] * conv_w[:, j] for j in range(c.kernel)
        )
        s["conv"] = hist[-(c.kernel - 1) :].copy()
        conv *= sigmoid(conv)
        q = conv[:, : c.kh * c.dh].reshape(-1, c.kh, c.dh)
        k = conv[:, c.kh * c.dh : 2 * c.kh * c.dh].reshape(-1, c.kh, c.dh)
        v = conv[:, 2 * c.kh * c.dh :].reshape(-1, c.vh, c.dh)
        # GGUF conversion tiles value heads; head j reads key head j % Kh.
        q = np.tile(
            q / np.sqrt(np.sum(q * q, -1, keepdims=True) + c.eps),
            (1, c.vh // c.kh, 1),
        ) / math.sqrt(c.dh)
        k = np.tile(
            k / np.sqrt(np.sum(k * k, -1, keepdims=True) + c.eps),
            (1, c.vh // c.kh, 1),
        )
        beta = sigmoid(beta)
        decay = np.exp(
            w("ssm_a") * np.logaddexp(0.0, alpha + w("ssm_dt.bias"))
        )
        memory = s.get("memory", np.zeros((c.vh, c.dh, c.dh), np.float32))
        out = np.empty_like(v)
        for t in range(len(x)):
            memory *= decay[t, :, None, None]
            delta = (v[t] - np.einsum("hkv,hk->hv", memory, k[t])) * beta[
                t, :, None
            ]
            memory += k[t, :, :, None] * delta[:, None, :]
            out[t] = np.einsum("hkv,hk->hv", memory, q[t])
        s["memory"] = memory
        z = z.reshape(out.shape)
        # Qwen4 differs from Qwen3.5 here: sigmoid(z), not SiLU(z).
        out = rms_norm(out, w("ssm_norm.weight"), c.eps) * sigmoid(z)
        return m.project(p + "ssm_out.weight", out.reshape(len(x), -1))

    def attention(self, p, x, s):
        m, c = self.model, self.c
        mm = lambda n: m.project(p + n + ".weight", x)
        qg = mm("attn_q").reshape(-1, c.heads, 2 * c.head_dim)
        q = rms_norm(
            qg[..., : c.head_dim], m.weight(p + "attn_q_norm.weight"), c.eps
        )
        k = rms_norm(
            mm("attn_k").reshape(-1, c.kv_heads, c.head_dim),
            m.weight(p + "attn_k_norm.weight"),
            c.eps,
        )
        v = mm("attn_v").reshape(-1, c.kv_heads, c.head_dim)
        positions = np.arange(self.position, self.position + len(x))
        rope_halves(q[..., : c.rope_dims], positions, c.rope_theta)
        rope_halves(k[..., : c.rope_dims], positions, c.rope_theta)
        s.setdefault("k", []).append(k)
        s.setdefault("v", []).append(v)
        out = grouped_attention(
            c.heads,
            c.kv_heads,
            c.head_dim**-0.5,
            q,
            np.concatenate(s["k"]),
            np.concatenate(s["v"]),
            positions,
        )
        out *= sigmoid(qg[..., c.head_dim :])
        return m.project(p + "attn_output.weight", out.reshape(len(x), -1))

    def moe(self, p, x):
        m, c = self.model, self.c
        scores = m.project(p + "ffn_gate_inp.weight", x)
        ids = np.argsort(-scores, axis=-1, kind="stable")[:, : c.top_k]
        chosen = np.take_along_axis(scores, ids, axis=-1)
        prob = np.exp(chosen - chosen.max(-1, keepdims=True))
        prob /= prob.sum(-1, keepdims=True)
        out = np.zeros_like(x)
        for expert in np.unique(ids):
            ti, slots = np.where(ids == expert)
            h = x[ti]
            gate = m.project(p + "ffn_gate_exps.weight", h, expert=int(expert))
            up = m.project(p + "ffn_up_exps.weight", h, expert=int(expert))
            result = m.project(
                p + "ffn_down_exps.weight",
                gate * sigmoid(gate) * up,
                expert=int(expert),
            )
            out[ti] += prob[ti, slots, None] * result
        gate = m.project(p + "ffn_gate_shexp.weight", x)
        up = m.project(p + "ffn_up_shexp.weight", x)
        shared = m.project(
            p + "ffn_down_shexp.weight", gate * sigmoid(gate) * up
        )
        shared_gate = sigmoid(
            x @ m.weight(p + "ffn_gate_inp_shexp.weight").reshape(-1)
        )
        return out + shared * shared_gate[:, None]
