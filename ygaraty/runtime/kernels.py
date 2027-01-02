"""Allowlisted numerical operations; no executable code arrives over the
wire."""

import numpy as np

from ygaraty.runtime import convolution_kernels as convolution
from ygaraty.runtime import factorization_kernels as factorization
from ygaraty.runtime import sequence_kernels as sequence
from ygaraty.runtime import transformer_kernels as transformer

SEQUENCE_OPS = {
    "view",
    "concat_rows",
    "place",
    "place_block",
    "lstm",
    "lstm_backward",
    "bqk",
    "bpv",
    "bptq",
    "lstm_cell",
    "lstm_cell_backward",
    "lstm_cell_carry",
    "lstm_cell_grad",
    "lstm_state_grad",
    "lstm_chain",
    "lstm_chain_grad",
}


COLLECTIVE_OPS = {
    "all_reduce",
    "copy_to_parallel_region",
    "reduce_scatter",
    "all_gather",
    "p2p_send",
    "p2p_recv",
}


def _execute_collective(op, inputs, attrs, collective):
    a = inputs[0] if inputs else None
    if op == "copy_to_parallel_region":
        return np.array(a, copy=True)
    if op == "all_reduce":
        if collective is None:
            return np.array(a, copy=True)
        return np.asarray(
            collective.all_reduce(a, op=attrs.get("reduce_op", "sum"))
        )
    if op == "reduce_scatter":
        if collective is None:
            return np.array(a, copy=True)
        return np.asarray(
            collective.reduce_scatter(a, axis=int(attrs.get("axis", 0)))
        )
    if op == "all_gather":
        if collective is None:
            return np.array(a, copy=True)
        return np.asarray(
            collective.all_gather(a, axis=int(attrs.get("axis", 0)))
        )
    if op == "p2p_send":
        if collective is not None and hasattr(collective, "p2p_send"):
            collective.p2p_send(
                a, dst=attrs.get("dst"), tag=attrs.get("tag", "")
            )
        return np.array(a, copy=True)
    if op == "p2p_recv":
        if collective is not None and hasattr(collective, "p2p_recv"):
            return np.asarray(
                collective.p2p_recv(
                    src=attrs.get("src"),
                    shape=tuple(attrs["shape"]),
                    tag=attrs.get("tag", ""),
                )
            )
        if a is not None:
            return np.array(a, copy=True)
        return np.zeros(tuple(attrs["shape"]), dtype=np.float64)
    raise ValueError(f"Unsupported collective op {op!r}")


def execute(op, inputs, attrs, *, collective=None):
    a = inputs[0] if inputs else None
    if op in COLLECTIVE_OPS:
        result = _execute_collective(op, inputs, attrs, collective)
    elif op in convolution.OPS:
        result = convolution.execute(op, inputs, attrs)
    elif op in factorization.OPS:
        result = factorization.execute(op, inputs, attrs)
    elif op in transformer.OPS:
        result = transformer.execute(op, inputs, attrs)
    elif op in SEQUENCE_OPS:
        result = sequence.execute(op, inputs, attrs)
    elif op == "matmul":
        result = a @ inputs[1]
    elif op in ("add", "add_bias"):
        result = a + inputs[1]
    elif op == "mul":
        result = a * inputs[1]
    elif op == "embedding":
        ids = attrs.get("ids", attrs.get("src_ids"))
        result = a[ids]
    elif op == "embedding_backward":
        a = (
            np.concatenate(inputs, axis=0) if len(inputs) > 1 else a
        )  # row parts, in order
        result = np.zeros(attrs["shape"])
        ids = np.asarray(attrs.get("ids", attrs.get("src_ids")))
        valid = ids != attrs.get("padding_idx")
        rows = (
            a[valid] * attrs["factor"]
            if attrs.get("factor", 1.0) != 1.0
            else a[valid]
        )
        np.add.at(result, ids[valid], rows)
    elif op == "embed":
        # A token embedding, scaled, plus its position embedding (tape.embed).
        result = (
            a[attrs["ids"]] * attrs["factor"] + inputs[1][attrs["positions"]]
        )
    elif op == "embed_rows":
        # One tile of `embed`: n token rows then n position rows, each (1,
        # columns).
        n = attrs["rows"]
        result = np.concatenate(inputs[:n], axis=0) * attrs[
            "factor"
        ] + np.concatenate(inputs[n:], axis=0)
    elif op == "gather_rows":
        result = np.concatenate(inputs, axis=0)
    elif op == "scatter_rows":
        a = (
            np.concatenate(inputs, axis=0) if len(inputs) > 1 else a
        )  # row parts, in order
        result = np.zeros(attrs["shape"])
        ids = np.asarray(attrs["ids"])
        selected = (ids >= 0) & (ids < result.shape[0])
        rows = (
            a[selected] * attrs["factor"]
            if attrs.get("factor", 1.0) != 1.0
            else a[selected]
        )
        np.add.at(result, ids[selected], rows)
    elif op == "inverse_norm":
        result = 1.0 / (np.sqrt(a) + attrs["epsilon"])
    elif op == "sum_squares":
        result = np.array([[np.sum(a * a)]])
    elif op == "clip_gradient":
        norm = np.sqrt(inputs[1][0, 0])
        result = a * (min(1.0, attrs["clip_norm"] / norm) if norm else 1.0)
    elif op == "sgd":
        result = a - attrs["learning_rate"] * inputs[1]
    elif op == "adam_m":
        result = attrs["beta1"] * a + (1 - attrs["beta1"]) * inputs[1]
    elif op == "adam_v":
        result = attrs["beta2"] * a + (1 - attrs["beta2"]) * inputs[1] ** 2
    elif op == "adam_step":
        # Adam's moments and update in one task: [m'; v'; w'], the arithmetic
        # of adam_m, adam_v
        # and adam_update. Uploaded as three row bands (upload_rows), each
        # assembled by region.
        b1, b2, step = attrs["beta1"], attrs["beta2"], attrs["step"]
        m = b1 * inputs[1] + (1 - b1) * inputs[3]
        v = b2 * inputs[2] + (1 - b2) * inputs[3] ** 2
        w = a - attrs["learning_rate"] * (m / (1 - b1**step)) / (
            np.sqrt(v / (1 - b2**step)) + attrs["epsilon"]
        )
        result = np.concatenate([m, v, w], axis=0)
    elif op == "adam_update":
        m = inputs[1] / (1 - attrs["beta1"] ** attrs["step"])
        v = inputs[2] / (1 - attrs["beta2"] ** attrs["step"])
        wd = float(attrs.get("weight_decay", 0.0))
        lr = attrs["learning_rate"]
        decayed = a * (1.0 - lr * wd) if wd else a
        result = decayed - lr * m / (np.sqrt(v) + attrs["epsilon"])
    elif op == "sigmoid":
        result = np.exp(-np.logaddexp(0, -a))
    elif op == "tanh":
        result = np.tanh(a)
    elif op == "sigmoid_backward":
        result = inputs[1] * a * (1 - a)
    elif op == "tanh_backward":
        result = inputs[1] * (1 - a * a)
    elif op == "scale":
        result = a * attrs["factor"]
    elif op == "slice_columns":
        result = a[:, attrs["start"] : attrs["start"] + attrs["width"]]
    elif op == "slice_backward":
        result = np.zeros(attrs["shape"])
        result[:, attrs["start"] : attrs["start"] + attrs["width"]] = a
    elif op == "slice_block":
        result = np.zeros(attrs["shape"])
        if inputs:
            result[:, attrs["offset"] : attrs["offset"] + a.shape[1]] = a
    elif op == "concat_columns":
        result = np.concatenate(inputs, axis=1)
    elif op == "softmax":
        scores = np.where(
            attrs.get("mask", np.zeros_like(a, dtype=bool)), -np.inf, a
        )
        ex = np.exp(scores - scores.max(axis=1, keepdims=True))
        result = ex / ex.sum(axis=1, keepdims=True)
    elif op == "softmax_backward":
        result = a * (inputs[1] - (a * inputs[1]).sum(axis=1, keepdims=True))
    elif op in ("layer_norm", "layer_norm_backward"):
        centered = a - a.mean(axis=1, keepdims=True)
        inv = 1 / np.sqrt(
            np.mean(centered**2, axis=1, keepdims=True) + attrs["epsilon"]
        )
        normalized = centered * inv
        if op == "layer_norm":
            result = normalized * inputs[1] + inputs[2]
        elif attrs["index"] == 0:
            g = inputs[2] * inputs[1]
            result = inv * (
                g
                - g.mean(axis=1, keepdims=True)
                - normalized * (g * normalized).mean(axis=1, keepdims=True)
            )
        elif attrs["index"] == 1:
            result = (inputs[2] * normalized).sum(axis=0, keepdims=True)
        else:
            result = inputs[2].sum(axis=0, keepdims=True)
    elif op == "relu":
        result = np.maximum(a, 0)
    elif op == "relu_backward":
        result = inputs[1] * (a > 0)
    elif op == "sum":
        result = np.array([[a.sum()]])
    elif op == "silu":
        sig = 1.0 / (1.0 + np.exp(-a))
        result = a * sig
    elif op == "silu_backward":
        sig = 1.0 / (1.0 + np.exp(-a))
        result = inputs[1] * sig * (1.0 + a * (1.0 - sig))
    elif op == "rms_norm":
        eps = float(attrs.get("epsilon", 1e-5))
        inv = 1.0 / np.sqrt(np.mean(a * a, axis=1, keepdims=True) + eps)
        result = a * inv * inputs[1]
    elif op == "rms_norm_backward":
        eps = float(attrs.get("epsilon", 1e-5))
        w, dy = inputs[1], inputs[2]
        inv = 1.0 / np.sqrt(np.mean(a * a, axis=1, keepdims=True) + eps)
        if int(attrs.get("index", 0)) == 1:
            result = (dy * a * inv).sum(axis=0, keepdims=True)
        else:
            dot = np.mean(dy * w * a, axis=1, keepdims=True)
            result = (dy * w - a * dot * (inv * inv)) * inv
    elif op in ("rope", "rope_backward"):
        seq_len = int(attrs["seq_len"])
        head_dim = int(attrs["head_dim"])
        theta = float(attrs.get("theta", 10000.0))
        half = head_dim // 2
        rows, cols = a.shape
        n_heads = cols // head_dim
        pos = (np.arange(rows, dtype=np.float64) % seq_len)[:, None, None]
        freqs = np.exp(
            (-2.0 * np.arange(half, dtype=np.float64) / head_dim)
            * np.log(theta)
        )[None, None, :]
        angles = pos * freqs
        c, s = np.cos(angles), np.sin(angles)
        x = a.reshape(rows, n_heads, head_dim)
        x0, x1 = x[:, :, :half], x[:, :, half:]
        if op == "rope":
            y0 = x0 * c - x1 * s
            y1 = x0 * s + x1 * c
        else:
            y0 = x0 * c + x1 * s
            y1 = -x0 * s + x1 * c
        result = np.concatenate([y0, y1], axis=2).reshape(rows, cols)
    elif op == "dropout":
        prob = float(attrs.get("prob", 0.0))
        if prob <= 0.0:
            result = a.copy()
        else:
            gid = np.arange(a.size, dtype=np.uint32)
            seed = np.uint32(int(attrs.get("seed", 0)) & 0xFFFFFFFF)
            tag = np.uint32(int(attrs.get("tag", 0)) & 0xFFFFFFFF)
            h = (
                gid
                ^ np.uint32(np.uint64(seed) * np.uint64(2654435761))
                ^ np.uint32(np.uint64(tag) * np.uint64(2246822519))
            )
            h ^= h >> np.uint32(16)
            h = np.uint32((h.astype(np.uint64) * np.uint64(0x7FEB352D)) & 0xFFFFFFFF)
            h ^= h >> np.uint32(15)
            h = np.uint32((h.astype(np.uint64) * np.uint64(0x846CA68B)) & 0xFFFFFFFF)
            h ^= h >> np.uint32(16)
            u = (h & np.uint32(0x00FFFFFF)).astype(np.float64) / 16777216.0
            mask = (u >= prob).reshape(a.shape)
            result = np.where(mask, a / (1.0 - prob), 0.0)
    elif op in ("mha_causal_fwd", "mha_causal_bwd"):
        seq_len = int(attrs["seq_len"])
        head_dim = int(attrs["head_dim"])
        scale = float(attrs.get("scale", 1.0 / np.sqrt(head_dim)))
        bt, cols = a.shape
        if "kv_heads" in attrs and attrs["kv_heads"] is not None:
            kv_heads = int(attrs["kv_heads"])
            d_kv = kv_heads * head_dim
            d = cols - 2 * d_kv
        elif op == "mha_causal_bwd":
            d = int(inputs[1].shape[1])
            d_kv = (cols - d) // 2
            kv_heads = d_kv // head_dim
        else:
            d = cols // 3
            d_kv = d
            kv_heads = d // head_dim
        heads = d // head_dim
        group = heads // kv_heads
        batch = bt // seq_len
        q = a[:, :d].reshape(batch, seq_len, heads, head_dim).transpose(0, 2, 1, 3)
        k_kv = a[:, d : d + d_kv].reshape(batch, seq_len, kv_heads, head_dim).transpose(0, 2, 1, 3)
        v_kv = a[:, d + d_kv :].reshape(batch, seq_len, kv_heads, head_dim).transpose(0, 2, 1, 3)
        k = np.repeat(k_kv, group, axis=1) if group > 1 else k_kv
        v = np.repeat(v_kv, group, axis=1) if group > 1 else v_kv
        scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale
        causal = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scores = np.where(causal[None, None, :, :], -1e30, scores)
        scores -= scores.max(axis=-1, keepdims=True)
        ex = np.exp(scores)
        probs = ex / ex.sum(axis=-1, keepdims=True)
        if op == "mha_causal_fwd":
            ctx = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(bt, d)
            result = ctx
        else:
            d_ctx = inputs[1].reshape(batch, seq_len, heads, head_dim).transpose(0, 2, 1, 3)
            dv = np.matmul(probs.transpose(0, 1, 3, 2), d_ctx)
            dp = np.matmul(d_ctx, v.transpose(0, 1, 3, 2))
            ds = probs * (dp - (probs * dp).sum(axis=-1, keepdims=True)) * scale
            ds = np.where(causal[None, None, :, :], 0.0, ds)
            dq = np.matmul(ds, k)
            dk = np.matmul(ds.transpose(0, 1, 3, 2), q)
            if group > 1:
                dk = dk.reshape(batch, kv_heads, group, seq_len, head_dim).sum(axis=2)
                dv = dv.reshape(batch, kv_heads, group, seq_len, head_dim).sum(axis=2)
            dq_flat = dq.transpose(0, 2, 1, 3).reshape(bt, d)
            dk_flat = dk.transpose(0, 2, 1, 3).reshape(bt, d_kv)
            dv_flat = dv.transpose(0, 2, 1, 3).reshape(bt, d_kv)
            result = np.concatenate([dq_flat, dk_flat, dv_flat], axis=1)
    elif op in ("mha_cross_fwd", "mha_cross_bwd_q", "mha_cross_bwd_kv"):
        seq_len = int(attrs["seq_len"])
        kv_seq_len = int(attrs.get("kv_seq_len", attrs.get("src_seq_len", seq_len)))
        head_dim = int(attrs["head_dim"])
        scale = float(attrs.get("scale", 1.0 / np.sqrt(head_dim)))
        bt, d = a.shape
        kv_in = inputs[1]
        bs, kv_cols = kv_in.shape
        d_kv = kv_cols // 2
        heads = d // head_dim
        kv_heads = d_kv // head_dim
        group = heads // kv_heads
        batch = bt // seq_len
        q = a.reshape(batch, seq_len, heads, head_dim).transpose(0, 2, 1, 3)
        kv = kv_in.reshape(batch, kv_seq_len, 2, kv_heads, head_dim)
        k_kv = kv[:, :, 0].transpose(0, 2, 1, 3)
        v_kv = kv[:, :, 1].transpose(0, 2, 1, 3)
        k = np.repeat(k_kv, group, axis=1) if group > 1 else k_kv
        v = np.repeat(v_kv, group, axis=1) if group > 1 else v_kv
        scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale
        src_ids = attrs.get("src_ids")
        pad_mask = None
        if src_ids is not None:
            pad_mask = (np.asarray(src_ids, dtype=np.int64).reshape(batch, kv_seq_len) == 0)
            all_pad = pad_mask.all(axis=1, keepdims=True)
            pad_mask = np.where(all_pad, False, pad_mask)
            scores = np.where(pad_mask[:, None, None, :], -1e30, scores)
        scores -= scores.max(axis=-1, keepdims=True)
        ex = np.exp(scores)
        if pad_mask is not None:
            ex = np.where(pad_mask[:, None, None, :], 0.0, ex)
        probs = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-30)
        if op == "mha_cross_fwd":
            result = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(bt, d)
        else:
            d_ctx = inputs[2].reshape(batch, seq_len, heads, head_dim).transpose(0, 2, 1, 3)
            dp = np.matmul(d_ctx, v.transpose(0, 1, 3, 2))
            ds = probs * (dp - (probs * dp).sum(axis=-1, keepdims=True)) * scale
            if pad_mask is not None:
                ds = np.where(pad_mask[:, None, None, :], 0.0, ds)
            if op == "mha_cross_bwd_q":
                dq = np.matmul(ds, k).transpose(0, 2, 1, 3).reshape(bt, d)
                result = dq
            else:
                dk = np.matmul(ds.transpose(0, 1, 3, 2), q)
                dv = np.matmul(probs.transpose(0, 1, 3, 2), d_ctx)
                if group > 1:
                    dk = dk.reshape(batch, kv_heads, group, kv_seq_len, head_dim).sum(axis=2)
                    dv = dv.reshape(batch, kv_heads, group, kv_seq_len, head_dim).sum(axis=2)
                result = np.stack(
                    [dk.transpose(0, 2, 1, 3), dv.transpose(0, 2, 1, 3)],
                    axis=2,
                ).reshape(bs, 2 * d_kv)
    elif op == "transpose":
        result = a.T
    elif op == "reduce_rows":
        result = a.sum(axis=0, keepdims=True)
    elif op == "broadcast":
        result = np.broadcast_to(a, attrs["shape"])
    elif op in ("cross_entropy", "ce_backward"):
        shifted = a - a.max(axis=1, keepdims=True)
        ex = np.exp(shifted)
        total = ex.sum(axis=1, keepdims=True)
        target = np.asarray(attrs["targets"], dtype=np.int64)
        valid = target != attrs.get("ignore_index")
        # A row chunk of a longer cross-entropy divides by the whole batch's
        # count.
        count = attrs.get("count", np.count_nonzero(valid))
        smoothing = attrs.get("label_smoothing", 0.0)
        if op == "cross_entropy":
            nll = np.log(total[:, 0]) - shifted[np.arange(len(a)), target]
            smooth = np.log(total[:, 0]) - shifted.mean(axis=1)
            result = np.array(
                [
                    [
                        (
                            (1 - smoothing) * nll[valid]
                            + smoothing * smooth[valid]
                        ).sum()
                        / count
                    ]
                ]
            )
        else:
            result = ex / total
            result -= smoothing / a.shape[1]
            result[np.arange(len(a)), target] -= 1 - smoothing
            result *= valid[:, None] * inputs[1][0, 0] / count
    elif op == "ce_fused":
        # The output layer for a band of rows: logits = x @ W + b, then the
        # loss and its gradient,
        # with the arithmetic of matmul, add_bias, cross_entropy and
        # ce_backward. Returns
        # [logit gradient | row loss]; the band's rows of the loss sum to its
        # share of the mean.
        logits = (a @ inputs[1]) + inputs[2]
        shifted = logits - logits.max(axis=1, keepdims=True)
        ex = np.exp(shifted)
        total = ex.sum(axis=1, keepdims=True)
        target = np.asarray(attrs["targets"], dtype=np.int64)
        valid = target != attrs.get("ignore_index")
        count, smoothing = attrs["count"], attrs.get("label_smoothing", 0.0)
        nll = np.log(total[:, 0]) - shifted[np.arange(len(logits)), target]
        smooth = np.log(total[:, 0]) - shifted.mean(axis=1)
        rows = (
            np.where(valid, (1 - smoothing) * nll + smoothing * smooth, 0.0)
            / count
        )
        grad = ex / total
        grad -= smoothing / logits.shape[1]
        grad[np.arange(len(logits)), target] -= 1 - smoothing
        grad *= valid[:, None] * inputs[3][0, 0] / count
        result = np.concatenate([grad, rows[:, None]], axis=1)
    elif op == "add_many":
        result = np.zeros_like(a)
        # Fixed input order, regardless of worker completion order.
        for value in inputs:
            result += value
    elif op == "assemble":
        result = np.zeros(attrs["shape"], dtype=np.float64)
        for value, (i, end_i, j, end_j) in zip(inputs, attrs["blocks"]):
            result[i:end_i, j:end_j] = value
    else:
        raise ValueError(f"Unsupported operation: {op}")
    result = np.asarray(result, dtype=np.float64)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError("Kernel produced invalid/nonfinite output")
    return result


def evaluate(tape, values=None):
    """Local untiled reference execution, without networking."""
    store = {
        k: v.copy()
        for k, v in (tape.values if values is None else values).items()
    }
    for node in tape.nodes:
        store[node.id] = execute(
            node.op, [store[k] for k in node.inputs], node.attrs
        )
    return store


def execute_task(op, inputs, attrs):
    """Return all original results, including grouped intermediates for
    auditing."""
    if op != "group":
        return [execute(op, inputs, attrs)]
    store, outputs = {}, []
    for node in attrs["nodes"]:
        args = []
        for ref in node["inputs"]:
            if "external" in ref:
                a = inputs[ref["external"]]
            else:
                a = store[ref["value"]]
                if ref["region"]:
                    i, ei, j, ej = ref["region"]
                    a = a[i:ei, j:ej]
            args.append(a)
        value = execute(node["op"], args, node["attrs"])
        if list(value.shape) != node["shape"]:
            raise ValueError("Invalid grouped output shape")
        store[node["id"]] = value
        outputs.append(value)
    return outputs
