"""Shared compiled-schedule Transformer layer graph emitters.

Provides reusable forward and backward `Task` builders for pre-LN causal
Transformer blocks (LayerNorm -> QKV -> fused causal MHA -> Wo -> residual ->
LayerNorm -> FFN -> residual, with optional stateless GPU dropout), shared by
DiLoCo (`lan_diloco_transformer.py`) and 1F1B Pipeline (`lan_1f1b_transformer.py`).
"""

from __future__ import annotations

import math

from ygaraty.compiler.tasks import Input, Task


def emit_causal_block_fwd(
    tasks: list[Task],
    layer_idx: int,
    h_in: str,
    *,
    bt: int,
    seq_len: int,
    hidden: int,
    ffn: int,
    heads: int,
    dropout: float = 0.0,
    eps: float = 1e-5,
) -> str:
    """Emit forward `Task`s for one causal Transformer layer and return output ID."""
    l = layer_idx
    p = f"l{l}_"
    dh = hidden // heads
    scale = 1.0 / math.sqrt(dh)

    tasks.append(
        Task(
            f"ln1_{l}",
            "layer_norm",
            [Input(h_in), Input(f"{p}ln1_g"), Input(f"{p}ln1_b")],
            (bt, hidden),
            {"epsilon": eps},
        )
    )
    tasks.append(
        Task(f"qkv_{l}", "matmul", [Input(f"ln1_{l}"), Input(f"{p}wqkv")], (bt, 3 * hidden))
    )
    tasks.append(
        Task(
            f"ctx_{l}",
            "mha_causal_fwd",
            [Input(f"qkv_{l}")],
            (bt, hidden),
            {"seq_len": seq_len, "head_dim": dh, "scale": scale},
        )
    )
    tasks.append(
        Task(f"ao_{l}", "matmul", [Input(f"ctx_{l}"), Input(f"{p}wo")], (bt, hidden))
    )
    ao_out = f"ao_{l}"
    if dropout > 0.0:
        tasks.append(
            Task(
                f"drop_ao_{l}",
                "dropout",
                [Input(ao_out)],
                (bt, hidden),
                {"prob": dropout, "tag": 2 * l + 1, "seed": 1},
            )
        )
        ao_out = f"drop_ao_{l}"
    tasks.append(Task(f"res1_{l}", "add", [Input(h_in), Input(ao_out)], (bt, hidden)))
    tasks.append(
        Task(
            f"ln2_{l}",
            "layer_norm",
            [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"{p}ln2_b")],
            (bt, hidden),
            {"epsilon": eps},
        )
    )
    tasks.append(
        Task(f"ff1_{l}", "matmul", [Input(f"ln2_{l}"), Input(f"{p}w1")], (bt, ffn))
    )
    tasks.append(Task(f"act_{l}", "relu", [Input(f"ff1_{l}")], (bt, ffn)))
    tasks.append(
        Task(f"ff2_{l}", "matmul", [Input(f"act_{l}"), Input(f"{p}w2")], (bt, hidden))
    )
    ff2_out = f"ff2_{l}"
    if dropout > 0.0:
        tasks.append(
            Task(
                f"drop_ff2_{l}",
                "dropout",
                [Input(ff2_out)],
                (bt, hidden),
                {"prob": dropout, "tag": 2 * l + 2, "seed": 1},
            )
        )
        ff2_out = f"drop_ff2_{l}"
    out_id = f"h_{l + 1}"
    tasks.append(Task(out_id, "add", [Input(f"res1_{l}"), Input(ff2_out)], (bt, hidden)))
    return out_id


def emit_causal_block_bwd(
    tasks: list[Task],
    grads: dict[str, str],
    layer_idx: int,
    h_prev: str,
    d_out: str,
    *,
    bt: int,
    seq_len: int,
    hidden: int,
    ffn: int,
    heads: int,
    dropout: float = 0.0,
    eps: float = 1e-5,
) -> str:
    """Emit backward `Task`s for one causal Transformer layer and return `d_h_prev` ID."""
    l = layer_idx
    p = f"l{l}_"
    dh = hidden // heads
    scale = 1.0 / math.sqrt(dh)

    d_ff2_in = d_out
    if dropout > 0.0:
        tasks.append(
            Task(
                f"d_drop_ff2_{l}",
                "dropout",
                [Input(d_out)],
                (bt, hidden),
                {"prob": dropout, "tag": 2 * l + 2, "seed": 1},
            )
        )
        d_ff2_in = f"d_drop_ff2_{l}"
    tasks.append(Task(f"act_t_{l}", "transpose", [Input(f"act_{l}")], (ffn, bt)))
    tasks.append(Task(f"g_{p}w2", "matmul", [Input(f"act_t_{l}"), Input(d_ff2_in)], (ffn, hidden)))
    grads[f"{p}w2"] = f"g_{p}w2"
    tasks.append(Task(f"w2_t_{l}", "transpose", [Input(f"{p}w2")], (hidden, ffn)))
    tasks.append(Task(f"d_act_{l}", "matmul", [Input(d_ff2_in), Input(f"w2_t_{l}")], (bt, ffn)))
    tasks.append(Task(f"d_ff1_{l}", "relu_backward", [Input(f"ff1_{l}"), Input(f"d_act_{l}")], (bt, ffn)))
    tasks.append(Task(f"ln2_t_{l}", "transpose", [Input(f"ln2_{l}")], (hidden, bt)))
    tasks.append(Task(f"g_{p}w1", "matmul", [Input(f"ln2_t_{l}"), Input(f"d_ff1_{l}")], (hidden, ffn)))
    grads[f"{p}w1"] = f"g_{p}w1"
    tasks.append(Task(f"w1_t_{l}", "transpose", [Input(f"{p}w1")], (ffn, hidden)))
    tasks.append(Task(f"d_ln2_{l}", "matmul", [Input(f"d_ff1_{l}"), Input(f"w1_t_{l}")], (bt, hidden)))
    tasks.append(
        Task(
            f"d_res1_ln2_{l}",
            "layer_norm_backward",
            [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"d_ln2_{l}")],
            (bt, hidden),
            {"epsilon": eps, "index": 0},
        )
    )
    tasks.append(
        Task(
            f"g_{p}ln2_g",
            "layer_norm_backward",
            [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"d_ln2_{l}")],
            (1, hidden),
            {"epsilon": eps, "index": 1},
        )
    )
    tasks.append(
        Task(
            f"g_{p}ln2_b",
            "layer_norm_backward",
            [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"d_ln2_{l}")],
            (1, hidden),
            {"epsilon": eps, "index": 2},
        )
    )
    grads[f"{p}ln2_g"], grads[f"{p}ln2_b"] = f"g_{p}ln2_g", f"g_{p}ln2_b"
    tasks.append(Task(f"d_res1_{l}", "add", [Input(d_out), Input(f"d_res1_ln2_{l}")], (bt, hidden)))

    d_ao_in = f"d_res1_{l}"
    if dropout > 0.0:
        tasks.append(
            Task(
                f"d_drop_ao_{l}",
                "dropout",
                [Input(d_ao_in)],
                (bt, hidden),
                {"prob": dropout, "tag": 2 * l + 1, "seed": 1},
            )
        )
        d_ao_in = f"d_drop_ao_{l}"
    tasks.append(Task(f"ctx_t_{l}", "transpose", [Input(f"ctx_{l}")], (hidden, bt)))
    tasks.append(Task(f"g_{p}wo", "matmul", [Input(f"ctx_t_{l}"), Input(d_ao_in)], (hidden, hidden)))
    grads[f"{p}wo"] = f"g_{p}wo"
    tasks.append(Task(f"wo_t_{l}", "transpose", [Input(f"{p}wo")], (hidden, hidden)))
    tasks.append(Task(f"d_ctx_{l}", "matmul", [Input(d_ao_in), Input(f"wo_t_{l}")], (bt, hidden)))
    tasks.append(
        Task(
            f"d_qkv_{l}",
            "mha_causal_bwd",
            [Input(f"qkv_{l}"), Input(f"d_ctx_{l}")],
            (bt, 3 * hidden),
            {"seq_len": seq_len, "head_dim": dh, "scale": scale},
        )
    )
    tasks.append(Task(f"ln1_t_{l}", "transpose", [Input(f"ln1_{l}")], (hidden, bt)))
    tasks.append(Task(f"g_{p}wqkv", "matmul", [Input(f"ln1_t_{l}"), Input(f"d_qkv_{l}")], (hidden, 3 * hidden)))
    grads[f"{p}wqkv"] = f"g_{p}wqkv"
    tasks.append(Task(f"wqkv_t_{l}", "transpose", [Input(f"{p}wqkv")], (3 * hidden, hidden)))
    tasks.append(Task(f"d_ln1_{l}", "matmul", [Input(f"d_qkv_{l}"), Input(f"wqkv_t_{l}")], (bt, hidden)))
    tasks.append(
        Task(
            f"d_h_ln1_{l}",
            "layer_norm_backward",
            [Input(h_prev), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")],
            (bt, hidden),
            {"epsilon": eps, "index": 0},
        )
    )
    tasks.append(
        Task(
            f"g_{p}ln1_g",
            "layer_norm_backward",
            [Input(h_prev), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")],
            (1, hidden),
            {"epsilon": eps, "index": 1},
        )
    )
    tasks.append(
        Task(
            f"g_{p}ln1_b",
            "layer_norm_backward",
            [Input(h_prev), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")],
            (1, hidden),
            {"epsilon": eps, "index": 2},
        )
    )
    grads[f"{p}ln1_g"], grads[f"{p}ln1_b"] = f"g_{p}ln1_g", f"g_{p}ln1_b"
    d_prev = f"d_h_{l}"
    tasks.append(Task(d_prev, "add", [Input(f"d_res1_{l}"), Input(f"d_h_ln1_{l}")], (bt, hidden)))
    return d_prev
