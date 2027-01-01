"""Live heterogeneous LAN DiLoCo Transformer trainer over chunked YGT1 TCP.

Runs compile-once resident GPU schedules (Metal / Vulkan) with in-place token
injection, token-weighted heterogeneous DiLoCo (proportional local steps H_k),
outer Nesterov momentum, and held-out validation loss evaluation.
"""

from __future__ import annotations

import math
import os
import re
import socket
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ygaraty.backends.native.training.executor import open_training_executor
from ygaraty.compiler.tasks import Input, Task
from ygaraty.training import tensor_transport
from ygaraty.training.transformer import StepPlan


@dataclass(frozen=True)
class TransformerTierSpec:
    name: str
    layers: int
    hidden: int
    ffn: int
    heads: int
    vocab: int
    batch: int
    seq_len: int
    lr: float
    label_smoothing: float = 0.0
    weight_decay: float = 0.0
    dropout: float = 0.0
    warmup_steps: int = 0
    ignore_index: int = 0xFFFFFFFF
    clip_norm: float = 0.0
    enc_layers: int = 0  # >0 selects Encoder-Decoder (enc_layers + layers decoder)
    src_seq_len: int = 0  # encoder sequence length (defaults to seq_len when enc_layers > 0)
    lr_schedule: str = "inv_sqrt"  # "inv_sqrt" or "cosine"
    total_steps: int = 0  # total expected steps per worker for cosine decay
    min_lr_ratio: float = 0.1  # cosine floor as fraction of peak lr
    optimizer: str = "adam"  # "adam" or "muon" (Muon on 2D hidden matrices, AdamW on emb/1D)
    muon_lr_mult: float = 20.0  # Muon LR multiplier relative to spec.lr
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5


def _emit_optimizer_tasks(
    tasks: list[Task],
    spec: TransformerTierSpec,
    weights: dict[str, np.ndarray],
    parameters: dict[str, str],
    state_parameters: dict[str, dict[str, str]],
    grads: dict[str, str],
) -> dict[str, str]:
    """Append gradient clipping + AdamW or hybrid Muon+AdamW update tasks."""
    from ygaraty.compiler.graph.optimizer import append_whole_tensor_optimizer

    return append_whole_tensor_optimizer(
        tasks,
        {name: w.shape for name, w in weights.items()},
        parameters,
        state_parameters,
        grads,
        learning_rate=spec.lr,
        optimizer=spec.optimizer,
        beta1=0.9,
        beta2=0.98,
        epsilon=1e-8,
        weight_decay=spec.weight_decay,
        clip_norm=spec.clip_norm,
        step=1,
        muon_momentum=spec.muon_momentum,
        muon_ns_steps=spec.muon_ns_steps,
        muon_lr_mult=spec.muon_lr_mult,
    )


def inv_sqrt_lr(step: int, peak_lr: float, warmup_steps: int) -> float:
    """Linear warmup followed by inverse-square-root decay (matching Transformer papers)."""
    if warmup_steps <= 0:
        return peak_lr
    s = max(1, step)
    if s <= warmup_steps:
        return peak_lr * (s / warmup_steps)
    return peak_lr * math.sqrt(warmup_steps / s)


def cosine_lr(
    step: int,
    peak_lr: float,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup followed by cosine decay to peak_lr * min_lr_ratio."""
    s = max(1, step)
    if warmup_steps > 0 and s <= warmup_steps:
        return peak_lr * (s / warmup_steps)
    if total_steps <= warmup_steps:
        return peak_lr
    progress = min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps))
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos)


def compute_lr(spec: TransformerTierSpec, step: int) -> float:
    """Compute step learning rate according to spec.lr_schedule."""
    if spec.lr_schedule == "cosine":
        return cosine_lr(step, spec.lr, spec.warmup_steps, spec.total_steps, spec.min_lr_ratio)
    return inv_sqrt_lr(step, spec.lr, spec.warmup_steps)


def average_checkpoints(
    paths: list[Path],
    out_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Average model weights across multiple saved NPZ checkpoints (SWA / top-K averaging)."""
    if not paths:
        raise ValueError("average_checkpoints requires at least one checkpoint path")
    acc: dict[str, np.ndarray] = {}
    last_vel: dict[str, np.ndarray] = {}
    last_meta: dict = {}
    for p in paths:
        w, v, meta = load_checkpoint(Path(p))
        for k, arr in w.items():
            if k not in acc:
                acc[k] = arr.astype(np.float64, copy=True)
            else:
                acc[k] += arr
        last_vel, last_meta = v, meta
    n = float(len(paths))
    avg = {k: (arr / n).astype(np.float32) for k, arr in acc.items()}
    if out_path is not None:
        save_checkpoint(
            Path(out_path),
            avg,
            last_vel,
            round_num=last_meta.get("round_num", 0),
            total_steps=last_meta.get("total_steps", 0),
            val_loss=None,
        )
    return avg


def save_checkpoint(
    path: Path,
    weights: dict[str, np.ndarray],
    outer_vel: dict[str, np.ndarray],
    *,
    round_num: int,
    total_steps: int,
    val_loss: float | None = None,
) -> None:
    """Atomically save global weights, outer velocity, and step counters to an NPZ file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "_meta_round": np.asarray([round_num], dtype=np.int64),
        "_meta_steps": np.asarray([total_steps], dtype=np.int64),
        "_meta_val_loss": np.asarray([val_loss if val_loss is not None else -1.0], dtype=np.float64),
    }
    for k, v in weights.items():
        arrays[f"w/{k}"] = np.asarray(v, dtype=np.float32)
    for k, v in outer_vel.items():
        arrays[f"v/{k}"] = np.asarray(v, dtype=np.float32)
    tmp = path.with_suffix(".tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def load_checkpoint(
    path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Load global weights, outer velocity, and metadata from an NPZ checkpoint."""
    weights: dict[str, np.ndarray] = {}
    outer_vel: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as data:
        for k in data.files:
            if k.startswith("w/"):
                weights[k[2:]] = np.asarray(data[k], dtype=np.float32)
            elif k.startswith("v/"):
                outer_vel[k[2:]] = np.asarray(data[k], dtype=np.float32)
        meta = dict(
            round_num=int(data["_meta_round"][0]) if "_meta_round" in data.files else 0,
            total_steps=int(data["_meta_steps"][0]) if "_meta_steps" in data.files else 0,
            val_loss=float(data["_meta_val_loss"][0]) if "_meta_val_loss" in data.files else -1.0,
        )
    return weights, outer_vel, meta


TIERS: dict[str, TransformerTierSpec] = {
    "tiny": TransformerTierSpec("Tiny-3.15M", 4, 256, 512, 4, 2048, 24, 128, 5e-4),
    "30m": TransformerTierSpec("30M-27.3M", 6, 512, 2048, 8, 8192, 24, 128, 3e-4),
    "100m": TransformerTierSpec("97.6M", 12, 768, 3072, 12, 8192, 24, 128, 2e-4),
}


def load_repo_corpus_tokens(
    repo_root: Path, vocab_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build a deterministic real-text train/val token stream from a corpus dir or file."""
    repo_root = Path(repo_root)
    parts: list[str] = []
    if repo_root.is_file():
        try:
            parts.append(repo_root.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            pass
    else:
        for sub in ("ygaraty", "docs"):
            base = repo_root / sub
            if not base.is_dir():
                continue
            for p in sorted(base.rglob("*")):
                if "_build" in p.parts or "__pycache__" in p.parts:
                    continue
                if p.suffix in (".py", ".md") and p.is_file():
                    try:
                        parts.append(p.read_text(encoding="utf-8", errors="ignore"))
                    except OSError:
                        continue
        if not parts and repo_root.is_dir():
            for p in sorted(repo_root.rglob("*")):
                if "_build" in p.parts or "__pycache__" in p.parts:
                    continue
                if p.suffix in (".py", ".md", ".txt", ".rst") and p.is_file():
                    try:
                        parts.append(p.read_text(encoding="utf-8", errors="ignore"))
                    except OSError:
                        continue
    text = "\n\n".join(parts)
    if len(text) < 50_000:
        text = (text + "\n") * (50_000 // max(1, len(text)) + 1)

    # Deterministic word/punctuation + byte-fallback tokenizer matching exact vocab_size
    pieces = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|\s+|.", text)
    counts = Counter(pieces)
    max_words = max(0, vocab_size - 256)
    word_to_id = {w: 256 + i for i, (w, _) in enumerate(counts.most_common(max_words))}
    ids: list[int] = []
    for tok in pieces:
        tid = word_to_id.get(tok)
        if tid is not None:
            ids.append(tid)
        else:
            ids.extend(tok.encode("utf-8", errors="ignore"))
    arr = np.asarray(ids, dtype=np.uint32)
    split = int(len(arr) * 0.9)
    return arr[:split], arr[split:]


def build_transformer_step_plan(
    spec: TransformerTierSpec, *, seed: int = 2026
) -> tuple[StepPlan, dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Build a compile-once batched Causal or Encoder-Decoder Transformer StepPlan."""
    if spec.enc_layers > 0:
        return build_encdec_step_plan(spec, seed=seed)
    rng = np.random.default_rng(seed)
    BT = spec.batch * spec.seq_len
    D, FFN, V = spec.hidden, spec.ffn, spec.vocab
    s = 1.0 / math.sqrt(D)

    weights = {
        "tok_emb": rng.normal(0, s, (V, D)).astype(np.float32),
        "ln_f_g": np.ones((1, D), dtype=np.float32),
        "ln_f_b": np.zeros((1, D), dtype=np.float32),
        "lm_head": rng.normal(0, s, (D, V)).astype(np.float32),
    }
    for l in range(spec.layers):
        weights[f"l{l}.ln1_g"] = np.ones((1, D), dtype=np.float32)
        weights[f"l{l}.ln1_b"] = np.zeros((1, D), dtype=np.float32)
        weights[f"l{l}.wqkv"] = rng.normal(0, s, (D, 3 * D)).astype(np.float32)
        weights[f"l{l}.wo"] = rng.normal(0, s / math.sqrt(2 * spec.layers), (D, D)).astype(np.float32)
        weights[f"l{l}.ln2_g"] = np.ones((1, D), dtype=np.float32)
        weights[f"l{l}.ln2_b"] = np.zeros((1, D), dtype=np.float32)
        weights[f"l{l}.w1"] = rng.normal(0, s, (D, FFN)).astype(np.float32)
        weights[f"l{l}.w2"] = rng.normal(0, 1.0 / math.sqrt(FFN), (FFN, D)).astype(np.float32)

    tok = np.zeros((BT,), dtype=np.int64)
    tgt = np.zeros((BT,), dtype=np.int64)
    parameters = {n: n.replace(".", "_") for n in weights}
    state_parameters = {
        "m": {n: f"adam_m_{p}" for n, p in parameters.items()},
        "v": {n: f"adam_v_{p}" for n, p in parameters.items()},
    }
    tasks: list[Task] = [
        Task("h_0", "embedding", [Input("tok_emb")], (BT, D), {"ids": tok.tolist()})
    ]
    from ygaraty.training.transformer_graph import (
        emit_causal_block_bwd,
        emit_causal_block_fwd,
    )

    cur = "h_0"
    for l in range(spec.layers):
        cur = emit_causal_block_fwd(
            tasks,
            l,
            cur,
            bt=BT,
            seq_len=spec.seq_len,
            hidden=D,
            ffn=FFN,
            heads=spec.heads,
            dropout=spec.dropout,
        )

    ce_attrs = {
        "targets": tgt.tolist(),
        "label_smoothing": spec.label_smoothing,
        "count": BT,
        "ignore_index": spec.ignore_index,
    }
    tasks.append(Task("ln_f", "layer_norm", [Input(cur), Input("ln_f_g"), Input("ln_f_b")], (BT, D), {"epsilon": 1e-5}))
    tasks.append(Task("logits", "matmul", [Input("ln_f"), Input("lm_head")], (BT, V)))
    tasks.append(Task("loss", "cross_entropy", [Input("logits")], (1, 1), ce_attrs))

    grads: dict[str, str] = {}
    tasks.append(Task("d_logits", "ce_backward", [Input("logits"), Input("loss_seed")], (BT, V), ce_attrs))
    tasks.append(Task("ln_f_t", "transpose", [Input("ln_f")], (D, BT)))
    tasks.append(Task("g_lm_head", "matmul", [Input("ln_f_t"), Input("d_logits")], (D, V)))
    grads["lm_head"] = "g_lm_head"
    tasks.append(Task("lm_head_t", "transpose", [Input("lm_head")], (V, D)))
    tasks.append(Task("d_ln_f", "matmul", [Input("d_logits"), Input("lm_head_t")], (BT, D)))
    tasks.append(Task(f"d_h_{spec.layers}", "layer_norm_backward", [Input(cur), Input("ln_f_g"), Input("d_ln_f")], (BT, D), {"epsilon": 1e-5, "index": 0}))
    tasks.append(Task("g_ln_f_g", "layer_norm_backward", [Input(cur), Input("ln_f_g"), Input("d_ln_f")], (1, D), {"epsilon": 1e-5, "index": 1}))
    tasks.append(Task("g_ln_f_b", "layer_norm_backward", [Input(cur), Input("ln_f_g"), Input("d_ln_f")], (1, D), {"epsilon": 1e-5, "index": 2}))
    grads["ln_f_g"], grads["ln_f_b"] = "g_ln_f_g", "g_ln_f_b"
    d_cur = f"d_h_{spec.layers}"

    for l in range(spec.layers - 1, -1, -1):
        d_cur = emit_causal_block_bwd(
            tasks,
            grads,
            l,
            f"h_{l}",
            d_cur,
            bt=BT,
            seq_len=spec.seq_len,
            hidden=D,
            ffn=FFN,
            heads=spec.heads,
            dropout=spec.dropout,
        )

    tasks.append(Task("g_tok_emb", "embedding_backward", [Input(d_cur)], (V, D), {"ids": tok.tolist()}))
    grads["tok_emb"] = "g_tok_emb"

    updates = _emit_optimizer_tasks(tasks, spec, weights, parameters, state_parameters, grads)

    plan = StepPlan(tasks, {"loss_seed": np.ones((1, 1), dtype=np.float32)}, parameters, updates, "loss", 1, state_parameters)
    moments = {k: {n: np.zeros_like(a) for n, a in weights.items()} for k in ("m", "v")}
    return plan, weights, moments


def sinusoidal_pos_encoding(seq_len: int, hidden: int) -> np.ndarray:
    """Standard Vaswani sinusoidal positional encoding, shape (seq_len, hidden) float32."""
    pos = np.arange(seq_len, dtype=np.float32)[:, None]
    div = np.exp(np.arange(0, hidden, 2, dtype=np.float32) * (-math.log(10000.0) / hidden))
    pe = np.zeros((seq_len, hidden), dtype=np.float32)
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe


def build_encdec_step_plan(
    spec: TransformerTierSpec, *, seed: int = 2026
) -> tuple[StepPlan, dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Build a compile-once batched Encoder-Decoder Transformer with tied embeddings & cross-attention."""
    rng = np.random.default_rng(seed)
    T_src = spec.src_seq_len or spec.seq_len
    T_dec = spec.seq_len
    BS = spec.batch * T_src
    BT = spec.batch * T_dec
    D, FFN, V = spec.hidden, spec.ffn, spec.vocab
    Dh = D // spec.heads
    scale = 1.0 / math.sqrt(Dh)
    s = 1.0 / math.sqrt(D)
    n_enc, n_dec = spec.enc_layers, spec.layers

    weights: dict[str, np.ndarray] = {
        "tok_emb": rng.normal(0, s, (V, D)).astype(np.float32),
        "enc_ln_f_g": np.ones((1, D), dtype=np.float32),
        "enc_ln_f_b": np.zeros((1, D), dtype=np.float32),
        "dec_ln_f_g": np.ones((1, D), dtype=np.float32),
        "dec_ln_f_b": np.zeros((1, D), dtype=np.float32),
    }
    for l in range(n_enc):
        weights[f"e{l}.ln1_g"] = np.ones((1, D), dtype=np.float32)
        weights[f"e{l}.ln1_b"] = np.zeros((1, D), dtype=np.float32)
        weights[f"e{l}.wq"] = rng.normal(0, s, (D, D)).astype(np.float32)
        weights[f"e{l}.wkv"] = rng.normal(0, s, (D, 2 * D)).astype(np.float32)
        weights[f"e{l}.wo"] = rng.normal(0, s / math.sqrt(2 * n_enc), (D, D)).astype(np.float32)
        weights[f"e{l}.ln2_g"] = np.ones((1, D), dtype=np.float32)
        weights[f"e{l}.ln2_b"] = np.zeros((1, D), dtype=np.float32)
        weights[f"e{l}.w1"] = rng.normal(0, s, (D, FFN)).astype(np.float32)
        weights[f"e{l}.w2"] = rng.normal(0, 1.0 / math.sqrt(FFN), (FFN, D)).astype(np.float32)
    for l in range(n_dec):
        weights[f"d{l}.ln1_g"] = np.ones((1, D), dtype=np.float32)
        weights[f"d{l}.ln1_b"] = np.zeros((1, D), dtype=np.float32)
        weights[f"d{l}.wqkv"] = rng.normal(0, s, (D, 3 * D)).astype(np.float32)
        weights[f"d{l}.wo"] = rng.normal(0, s / math.sqrt(3 * n_dec), (D, D)).astype(np.float32)
        weights[f"d{l}.ln2_g"] = np.ones((1, D), dtype=np.float32)
        weights[f"d{l}.ln2_b"] = np.zeros((1, D), dtype=np.float32)
        weights[f"d{l}.cx_wq"] = rng.normal(0, s, (D, D)).astype(np.float32)
        weights[f"d{l}.cx_wkv"] = rng.normal(0, s, (D, 2 * D)).astype(np.float32)
        weights[f"d{l}.cx_wo"] = rng.normal(0, s / math.sqrt(3 * n_dec), (D, D)).astype(np.float32)
        weights[f"d{l}.ln3_g"] = np.ones((1, D), dtype=np.float32)
        weights[f"d{l}.ln3_b"] = np.zeros((1, D), dtype=np.float32)
        weights[f"d{l}.w1"] = rng.normal(0, s, (D, FFN)).astype(np.float32)
        weights[f"d{l}.w2"] = rng.normal(0, 1.0 / math.sqrt(FFN), (FFN, D)).astype(np.float32)

    src_tok = [0] * BS
    dec_tok = [0] * BT
    tgt_tok = [0] * BT
    parameters = {n: n.replace(".", "_") for n in weights}
    state_parameters = {
        "m": {n: f"adam_m_{p}" for n, p in parameters.items()},
        "v": {n: f"adam_v_{p}" for n, p in parameters.items()},
    }
    tasks: list[Task] = []
    # --- Encoder Forward ---
    tasks.append(Task("eh_emb", "embedding", [Input("tok_emb")], (BS, D), {"src_ids": src_tok}))
    tasks.append(Task("eh_0", "add", [Input("eh_emb"), Input("enc_pos")], (BS, D)))
    ecur = "eh_0"
    enc_mha_attrs = {"seq_len": T_src, "kv_seq_len": T_src, "head_dim": Dh, "scale": scale, "src_ids": src_tok, "attn_role": "enc_self"}
    for l in range(n_enc):
        p = f"e{l}_"
        tasks.append(Task(f"eln1_{l}", "layer_norm", [Input(ecur), Input(f"{p}ln1_g"), Input(f"{p}ln1_b")], (BS, D), {"epsilon": 1e-5}))
        tasks.append(Task(f"eq_{l}", "matmul", [Input(f"eln1_{l}"), Input(f"{p}wq")], (BS, D)))
        tasks.append(Task(f"ekv_{l}", "matmul", [Input(f"eln1_{l}"), Input(f"{p}wkv")], (BS, 2 * D)))
        tasks.append(Task(f"ectx_{l}", "mha_cross_fwd", [Input(f"eq_{l}"), Input(f"ekv_{l}")], (BS, D), enc_mha_attrs))
        tasks.append(Task(f"eao_{l}", "matmul", [Input(f"ectx_{l}"), Input(f"{p}wo")], (BS, D)))
        eao = f"eao_{l}"
        if spec.dropout > 0.0:
            tasks.append(Task(f"edrop1_{l}", "dropout", [Input(eao)], (BS, D), {"prob": spec.dropout, "tag": 100 + 2 * l, "seed": 1}))
            eao = f"edrop1_{l}"
        tasks.append(Task(f"eres1_{l}", "add", [Input(ecur), Input(eao)], (BS, D)))
        tasks.append(Task(f"eln2_{l}", "layer_norm", [Input(f"eres1_{l}"), Input(f"{p}ln2_g"), Input(f"{p}ln2_b")], (BS, D), {"epsilon": 1e-5}))
        tasks.append(Task(f"eff1_{l}", "matmul", [Input(f"eln2_{l}"), Input(f"{p}w1")], (BS, FFN)))
        tasks.append(Task(f"eact_{l}", "relu", [Input(f"eff1_{l}")], (BS, FFN)))
        tasks.append(Task(f"eff2_{l}", "matmul", [Input(f"eact_{l}"), Input(f"{p}w2")], (BS, D)))
        eff2 = f"eff2_{l}"
        if spec.dropout > 0.0:
            tasks.append(Task(f"edrop2_{l}", "dropout", [Input(eff2)], (BS, D), {"prob": spec.dropout, "tag": 101 + 2 * l, "seed": 1}))
            eff2 = f"edrop2_{l}"
        tasks.append(Task(f"eh_{l+1}", "add", [Input(f"eres1_{l}"), Input(eff2)], (BS, D)))
        ecur = f"eh_{l+1}"
    tasks.append(Task("enc_out", "layer_norm", [Input(ecur), Input("enc_ln_f_g"), Input("enc_ln_f_b")], (BS, D), {"epsilon": 1e-5}))

    # --- Decoder Forward (Causal Self-Attn + Cross-Attn + FFN) ---
    tasks.append(Task("dh_emb", "embedding", [Input("tok_emb")], (BT, D), {"ids": dec_tok}))
    tasks.append(Task("dh_0", "add", [Input("dh_emb"), Input("dec_pos")], (BT, D)))
    dcur = "dh_0"
    cx_mha_attrs = {"seq_len": T_dec, "kv_seq_len": T_src, "head_dim": Dh, "scale": scale, "src_ids": src_tok, "attn_role": "cross"}
    for l in range(n_dec):
        p = f"d{l}_"
        tasks.append(Task(f"dln1_{l}", "layer_norm", [Input(dcur), Input(f"{p}ln1_g"), Input(f"{p}ln1_b")], (BT, D), {"epsilon": 1e-5}))
        tasks.append(Task(f"dqkv_{l}", "matmul", [Input(f"dln1_{l}"), Input(f"{p}wqkv")], (BT, 3 * D)))
        tasks.append(Task(f"dctx_{l}", "mha_causal_fwd", [Input(f"dqkv_{l}")], (BT, D), {"seq_len": T_dec, "head_dim": Dh, "scale": scale}))
        tasks.append(Task(f"dao_{l}", "matmul", [Input(f"dctx_{l}"), Input(f"{p}wo")], (BT, D)))
        dao = f"dao_{l}"
        if spec.dropout > 0.0:
            tasks.append(Task(f"ddrop1_{l}", "dropout", [Input(dao)], (BT, D), {"prob": spec.dropout, "tag": 200 + 3 * l, "seed": 1}))
            dao = f"ddrop1_{l}"
        tasks.append(Task(f"dres1_{l}", "add", [Input(dcur), Input(dao)], (BT, D)))

        tasks.append(Task(f"dln2_{l}", "layer_norm", [Input(f"dres1_{l}"), Input(f"{p}ln2_g"), Input(f"{p}ln2_b")], (BT, D), {"epsilon": 1e-5}))
        tasks.append(Task(f"cxq_{l}", "matmul", [Input(f"dln2_{l}"), Input(f"{p}cx_wq")], (BT, D)))
        tasks.append(Task(f"cxkv_{l}", "matmul", [Input("enc_out"), Input(f"{p}cx_wkv")], (BS, 2 * D)))
        tasks.append(Task(f"cxctx_{l}", "mha_cross_fwd", [Input(f"cxq_{l}"), Input(f"cxkv_{l}")], (BT, D), cx_mha_attrs))
        tasks.append(Task(f"cxo_{l}", "matmul", [Input(f"cxctx_{l}"), Input(f"{p}cx_wo")], (BT, D)))
        cxo = f"cxo_{l}"
        if spec.dropout > 0.0:
            tasks.append(Task(f"ddrop2_{l}", "dropout", [Input(cxo)], (BT, D), {"prob": spec.dropout, "tag": 201 + 3 * l, "seed": 1}))
            cxo = f"ddrop2_{l}"
        tasks.append(Task(f"dres2_{l}", "add", [Input(f"dres1_{l}"), Input(cxo)], (BT, D)))

        tasks.append(Task(f"dln3_{l}", "layer_norm", [Input(f"dres2_{l}"), Input(f"{p}ln3_g"), Input(f"{p}ln3_b")], (BT, D), {"epsilon": 1e-5}))
        tasks.append(Task(f"dff1_{l}", "matmul", [Input(f"dln3_{l}"), Input(f"{p}w1")], (BT, FFN)))
        tasks.append(Task(f"dact_{l}", "relu", [Input(f"dff1_{l}")], (BT, FFN)))
        tasks.append(Task(f"dff2_{l}", "matmul", [Input(f"dact_{l}"), Input(f"{p}w2")], (BT, D)))
        dff2 = f"dff2_{l}"
        if spec.dropout > 0.0:
            tasks.append(Task(f"ddrop3_{l}", "dropout", [Input(dff2)], (BT, D), {"prob": spec.dropout, "tag": 202 + 3 * l, "seed": 1}))
            dff2 = f"ddrop3_{l}"
        tasks.append(Task(f"dh_{l+1}", "add", [Input(f"dres2_{l}"), Input(dff2)], (BT, D)))
        dcur = f"dh_{l+1}"

    ce_attrs = {
        "targets": tgt_tok,
        "label_smoothing": spec.label_smoothing,
        "count": BT,
        "ignore_index": spec.ignore_index,
    }
    tasks.append(Task("dec_ln_f", "layer_norm", [Input(dcur), Input("dec_ln_f_g"), Input("dec_ln_f_b")], (BT, D), {"epsilon": 1e-5}))
    tasks.append(Task("lm_head_tied", "transpose", [Input("tok_emb")], (D, V)))
    tasks.append(Task("logits", "matmul", [Input("dec_ln_f"), Input("lm_head_tied")], (BT, V)))
    tasks.append(Task("loss", "cross_entropy", [Input("logits")], (1, 1), ce_attrs))

    # --- Decoder Backward ---
    grads: dict[str, str] = {}
    tasks.append(Task("d_logits", "ce_backward", [Input("logits"), Input("loss_seed")], (BT, V), ce_attrs))
    tasks.append(Task("dec_ln_f_t", "transpose", [Input("dec_ln_f")], (D, BT)))
    tasks.append(Task("g_lm_head_t", "matmul", [Input("dec_ln_f_t"), Input("d_logits")], (D, V)))
    tasks.append(Task("g_lm_emb", "transpose", [Input("g_lm_head_t")], (V, D)))
    tasks.append(Task("d_dec_ln_f", "matmul", [Input("d_logits"), Input("tok_emb")], (BT, D)))
    tasks.append(Task(f"ddh_{n_dec}", "layer_norm_backward", [Input(dcur), Input("dec_ln_f_g"), Input("d_dec_ln_f")], (BT, D), {"epsilon": 1e-5, "index": 0}))
    tasks.append(Task("g_dec_ln_f_g", "layer_norm_backward", [Input(dcur), Input("dec_ln_f_g"), Input("d_dec_ln_f")], (1, D), {"epsilon": 1e-5, "index": 1}))
    tasks.append(Task("g_dec_ln_f_b", "layer_norm_backward", [Input(dcur), Input("dec_ln_f_g"), Input("d_dec_ln_f")], (1, D), {"epsilon": 1e-5, "index": 2}))
    grads["dec_ln_f_g"], grads["dec_ln_f_b"] = "g_dec_ln_f_g", "g_dec_ln_f_b"
    dd_cur = f"ddh_{n_dec}"
    d_enc_out_contribs: list[Input] = []

    for l in range(n_dec - 1, -1, -1):
        p = f"d{l}_"
        dff2_in = dd_cur
        if spec.dropout > 0.0:
            tasks.append(Task(f"b_ddrop3_{l}", "dropout", [Input(dd_cur)], (BT, D), {"prob": spec.dropout, "tag": 202 + 3 * l, "seed": 1}))
            dff2_in = f"b_ddrop3_{l}"
        tasks.append(Task(f"dact_t_{l}", "transpose", [Input(f"dact_{l}")], (FFN, BT)))
        tasks.append(Task(f"g_{p}w2", "matmul", [Input(f"dact_t_{l}"), Input(dff2_in)], (FFN, D)))
        grads[f"{p}w2"] = f"g_{p}w2"
        tasks.append(Task(f"dw2_t_{l}", "transpose", [Input(f"{p}w2")], (D, FFN)))
        tasks.append(Task(f"ddact_{l}", "matmul", [Input(dff2_in), Input(f"dw2_t_{l}")], (BT, FFN)))
        tasks.append(Task(f"ddff1_{l}", "relu_backward", [Input(f"dff1_{l}"), Input(f"ddact_{l}")], (BT, FFN)))
        tasks.append(Task(f"dln3_t_{l}", "transpose", [Input(f"dln3_{l}")], (D, BT)))
        tasks.append(Task(f"g_{p}w1", "matmul", [Input(f"dln3_t_{l}"), Input(f"ddff1_{l}")], (D, FFN)))
        grads[f"{p}w1"] = f"g_{p}w1"
        tasks.append(Task(f"dw1_t_{l}", "transpose", [Input(f"{p}w1")], (FFN, D)))
        tasks.append(Task(f"ddln3_{l}", "matmul", [Input(f"ddff1_{l}"), Input(f"dw1_t_{l}")], (BT, D)))
        tasks.append(Task(f"ddres2_ln3_{l}", "layer_norm_backward", [Input(f"dres2_{l}"), Input(f"{p}ln3_g"), Input(f"ddln3_{l}")], (BT, D), {"epsilon": 1e-5, "index": 0}))
        tasks.append(Task(f"g_{p}ln3_g", "layer_norm_backward", [Input(f"dres2_{l}"), Input(f"{p}ln3_g"), Input(f"ddln3_{l}")], (1, D), {"epsilon": 1e-5, "index": 1}))
        tasks.append(Task(f"g_{p}ln3_b", "layer_norm_backward", [Input(f"dres2_{l}"), Input(f"{p}ln3_g"), Input(f"ddln3_{l}")], (1, D), {"epsilon": 1e-5, "index": 2}))
        grads[f"{p}ln3_g"], grads[f"{p}ln3_b"] = f"g_{p}ln3_g", f"g_{p}ln3_b"
        tasks.append(Task(f"ddres2_{l}", "add", [Input(dd_cur), Input(f"ddres2_ln3_{l}")], (BT, D)))

        # Cross-attention backward
        cxo_in = f"ddres2_{l}"
        if spec.dropout > 0.0:
            tasks.append(Task(f"b_ddrop2_{l}", "dropout", [Input(cxo_in)], (BT, D), {"prob": spec.dropout, "tag": 201 + 3 * l, "seed": 1}))
            cxo_in = f"b_ddrop2_{l}"
        tasks.append(Task(f"cxctx_t_{l}", "transpose", [Input(f"cxctx_{l}")], (D, BT)))
        tasks.append(Task(f"g_{p}cx_wo", "matmul", [Input(f"cxctx_t_{l}"), Input(cxo_in)], (D, D)))
        grads[f"{p}cx_wo"] = f"g_{p}cx_wo"
        tasks.append(Task(f"cxwo_t_{l}", "transpose", [Input(f"{p}cx_wo")], (D, D)))
        tasks.append(Task(f"dcxctx_{l}", "matmul", [Input(cxo_in), Input(f"cxwo_t_{l}")], (BT, D)))
        tasks.append(Task(f"dcxq_{l}", "mha_cross_bwd_q", [Input(f"cxq_{l}"), Input(f"cxkv_{l}"), Input(f"dcxctx_{l}")], (BT, D), cx_mha_attrs))
        tasks.append(Task(f"dcxkv_{l}", "mha_cross_bwd_kv", [Input(f"cxq_{l}"), Input(f"cxkv_{l}"), Input(f"dcxctx_{l}")], (BS, 2 * D), cx_mha_attrs))
        tasks.append(Task(f"dln2_t_{l}", "transpose", [Input(f"dln2_{l}")], (D, BT)))
        tasks.append(Task(f"g_{p}cx_wq", "matmul", [Input(f"dln2_t_{l}"), Input(f"dcxq_{l}")], (D, D)))
        grads[f"{p}cx_wq"] = f"g_{p}cx_wq"
        tasks.append(Task(f"cxwq_t_{l}", "transpose", [Input(f"{p}cx_wq")], (D, D)))
        tasks.append(Task(f"ddln2_{l}", "matmul", [Input(f"dcxq_{l}"), Input(f"cxwq_t_{l}")], (BT, D)))
        tasks.append(Task(f"enc_out_t_{l}", "transpose", [Input("enc_out")], (D, BS)))
        tasks.append(Task(f"g_{p}cx_wkv", "matmul", [Input(f"enc_out_t_{l}"), Input(f"dcxkv_{l}")], (D, 2 * D)))
        grads[f"{p}cx_wkv"] = f"g_{p}cx_wkv"
        tasks.append(Task(f"cxwkv_t_{l}", "transpose", [Input(f"{p}cx_wkv")], (2 * D, D)))
        tasks.append(Task(f"denc_cx_{l}", "matmul", [Input(f"dcxkv_{l}"), Input(f"cxwkv_t_{l}")], (BS, D)))
        d_enc_out_contribs.append(Input(f"denc_cx_{l}"))
        tasks.append(Task(f"ddres1_ln2_{l}", "layer_norm_backward", [Input(f"dres1_{l}"), Input(f"{p}ln2_g"), Input(f"ddln2_{l}")], (BT, D), {"epsilon": 1e-5, "index": 0}))
        tasks.append(Task(f"g_{p}ln2_g", "layer_norm_backward", [Input(f"dres1_{l}"), Input(f"{p}ln2_g"), Input(f"ddln2_{l}")], (1, D), {"epsilon": 1e-5, "index": 1}))
        tasks.append(Task(f"g_{p}ln2_b", "layer_norm_backward", [Input(f"dres1_{l}"), Input(f"{p}ln2_g"), Input(f"ddln2_{l}")], (1, D), {"epsilon": 1e-5, "index": 2}))
        grads[f"{p}ln2_g"], grads[f"{p}ln2_b"] = f"g_{p}ln2_g", f"g_{p}ln2_b"
        tasks.append(Task(f"ddres1_{l}", "add", [Input(f"ddres2_{l}"), Input(f"ddres1_ln2_{l}")], (BT, D)))

        # Decoder causal self-attention backward
        dao_in = f"ddres1_{l}"
        if spec.dropout > 0.0:
            tasks.append(Task(f"b_ddrop1_{l}", "dropout", [Input(dao_in)], (BT, D), {"prob": spec.dropout, "tag": 200 + 3 * l, "seed": 1}))
            dao_in = f"b_ddrop1_{l}"
        tasks.append(Task(f"dctx_t_{l}", "transpose", [Input(f"dctx_{l}")], (D, BT)))
        tasks.append(Task(f"g_{p}wo", "matmul", [Input(f"dctx_t_{l}"), Input(dao_in)], (D, D)))
        grads[f"{p}wo"] = f"g_{p}wo"
        tasks.append(Task(f"dwo_t_{l}", "transpose", [Input(f"{p}wo")], (D, D)))
        tasks.append(Task(f"ddctx_{l}", "matmul", [Input(dao_in), Input(f"dwo_t_{l}")], (BT, D)))
        tasks.append(Task(f"ddqkv_{l}", "mha_causal_bwd", [Input(f"dqkv_{l}"), Input(f"ddctx_{l}")], (BT, 3 * D), {"seq_len": T_dec, "head_dim": Dh, "scale": scale}))
        tasks.append(Task(f"dln1_t_{l}", "transpose", [Input(f"dln1_{l}")], (D, BT)))
        tasks.append(Task(f"g_{p}wqkv", "matmul", [Input(f"dln1_t_{l}"), Input(f"ddqkv_{l}")], (D, 3 * D)))
        grads[f"{p}wqkv"] = f"g_{p}wqkv"
        tasks.append(Task(f"dwqkv_t_{l}", "transpose", [Input(f"{p}wqkv")], (3 * D, D)))
        tasks.append(Task(f"ddln1_{l}", "matmul", [Input(f"ddqkv_{l}"), Input(f"dwqkv_t_{l}")], (BT, D)))
        tasks.append(Task(f"ddh_ln1_{l}", "layer_norm_backward", [Input(f"dh_{l}"), Input(f"{p}ln1_g"), Input(f"ddln1_{l}")], (BT, D), {"epsilon": 1e-5, "index": 0}))
        tasks.append(Task(f"g_{p}ln1_g", "layer_norm_backward", [Input(f"dh_{l}"), Input(f"{p}ln1_g"), Input(f"ddln1_{l}")], (1, D), {"epsilon": 1e-5, "index": 1}))
        tasks.append(Task(f"g_{p}ln1_b", "layer_norm_backward", [Input(f"dh_{l}"), Input(f"{p}ln1_g"), Input(f"ddln1_{l}")], (1, D), {"epsilon": 1e-5, "index": 2}))
        grads[f"{p}ln1_g"], grads[f"{p}ln1_b"] = f"g_{p}ln1_g", f"g_{p}ln1_b"
        tasks.append(Task(f"ddh_{l}", "add", [Input(f"ddres1_{l}"), Input(f"ddh_ln1_{l}")], (BT, D)))
        dd_cur = f"ddh_{l}"

    tasks.append(Task("g_dec_emb", "embedding_backward", [Input(dd_cur)], (V, D), {"ids": dec_tok}))

    # --- Encoder Backward ---
    tasks.append(Task("d_enc_out", "add_many", d_enc_out_contribs, (BS, D)))
    tasks.append(Task(f"deh_{n_enc}", "layer_norm_backward", [Input(ecur), Input("enc_ln_f_g"), Input("d_enc_out")], (BS, D), {"epsilon": 1e-5, "index": 0}))
    tasks.append(Task("g_enc_ln_f_g", "layer_norm_backward", [Input(ecur), Input("enc_ln_f_g"), Input("d_enc_out")], (1, D), {"epsilon": 1e-5, "index": 1}))
    tasks.append(Task("g_enc_ln_f_b", "layer_norm_backward", [Input(ecur), Input("enc_ln_f_g"), Input("d_enc_out")], (1, D), {"epsilon": 1e-5, "index": 2}))
    grads["enc_ln_f_g"], grads["enc_ln_f_b"] = "g_enc_ln_f_g", "g_enc_ln_f_b"
    de_cur = f"deh_{n_enc}"

    for l in range(n_enc - 1, -1, -1):
        p = f"e{l}_"
        eff2_in = de_cur
        if spec.dropout > 0.0:
            tasks.append(Task(f"b_edrop2_{l}", "dropout", [Input(de_cur)], (BS, D), {"prob": spec.dropout, "tag": 101 + 2 * l, "seed": 1}))
            eff2_in = f"b_edrop2_{l}"
        tasks.append(Task(f"eact_t_{l}", "transpose", [Input(f"eact_{l}")], (FFN, BS)))
        tasks.append(Task(f"g_{p}w2", "matmul", [Input(f"eact_t_{l}"), Input(eff2_in)], (FFN, D)))
        grads[f"{p}w2"] = f"g_{p}w2"
        tasks.append(Task(f"ew2_t_{l}", "transpose", [Input(f"{p}w2")], (D, FFN)))
        tasks.append(Task(f"deact_{l}", "matmul", [Input(eff2_in), Input(f"ew2_t_{l}")], (BS, FFN)))
        tasks.append(Task(f"deff1_{l}", "relu_backward", [Input(f"eff1_{l}"), Input(f"deact_{l}")], (BS, FFN)))
        tasks.append(Task(f"eln2_t_{l}", "transpose", [Input(f"eln2_{l}")], (D, BS)))
        tasks.append(Task(f"g_{p}w1", "matmul", [Input(f"eln2_t_{l}"), Input(f"deff1_{l}")], (D, FFN)))
        grads[f"{p}w1"] = f"g_{p}w1"
        tasks.append(Task(f"ew1_t_{l}", "transpose", [Input(f"{p}w1")], (FFN, D)))
        tasks.append(Task(f"deln2_{l}", "matmul", [Input(f"deff1_{l}"), Input(f"ew1_t_{l}")], (BS, D)))
        tasks.append(Task(f"deres1_ln2_{l}", "layer_norm_backward", [Input(f"eres1_{l}"), Input(f"{p}ln2_g"), Input(f"deln2_{l}")], (BS, D), {"epsilon": 1e-5, "index": 0}))
        tasks.append(Task(f"g_{p}ln2_g", "layer_norm_backward", [Input(f"eres1_{l}"), Input(f"{p}ln2_g"), Input(f"deln2_{l}")], (1, D), {"epsilon": 1e-5, "index": 1}))
        tasks.append(Task(f"g_{p}ln2_b", "layer_norm_backward", [Input(f"eres1_{l}"), Input(f"{p}ln2_g"), Input(f"deln2_{l}")], (1, D), {"epsilon": 1e-5, "index": 2}))
        grads[f"{p}ln2_g"], grads[f"{p}ln2_b"] = f"g_{p}ln2_g", f"g_{p}ln2_b"
        tasks.append(Task(f"deres1_{l}", "add", [Input(de_cur), Input(f"deres1_ln2_{l}")], (BS, D)))

        eao_in = f"deres1_{l}"
        if spec.dropout > 0.0:
            tasks.append(Task(f"b_edrop1_{l}", "dropout", [Input(eao_in)], (BS, D), {"prob": spec.dropout, "tag": 100 + 2 * l, "seed": 1}))
            eao_in = f"b_edrop1_{l}"
        tasks.append(Task(f"ectx_t_{l}", "transpose", [Input(f"ectx_{l}")], (D, BS)))
        tasks.append(Task(f"g_{p}wo", "matmul", [Input(f"ectx_t_{l}"), Input(eao_in)], (D, D)))
        grads[f"{p}wo"] = f"g_{p}wo"
        tasks.append(Task(f"ewo_t_{l}", "transpose", [Input(f"{p}wo")], (D, D)))
        tasks.append(Task(f"dectx_{l}", "matmul", [Input(eao_in), Input(f"ewo_t_{l}")], (BS, D)))
        tasks.append(Task(f"deq_{l}", "mha_cross_bwd_q", [Input(f"eq_{l}"), Input(f"ekv_{l}"), Input(f"dectx_{l}")], (BS, D), enc_mha_attrs))
        tasks.append(Task(f"dekv_{l}", "mha_cross_bwd_kv", [Input(f"eq_{l}"), Input(f"ekv_{l}"), Input(f"dectx_{l}")], (BS, 2 * D), enc_mha_attrs))
        tasks.append(Task(f"eln1_t_{l}", "transpose", [Input(f"eln1_{l}")], (D, BS)))
        tasks.append(Task(f"g_{p}wq", "matmul", [Input(f"eln1_t_{l}"), Input(f"deq_{l}")], (D, D)))
        grads[f"{p}wq"] = f"g_{p}wq"
        tasks.append(Task(f"g_{p}wkv", "matmul", [Input(f"eln1_t_{l}"), Input(f"dekv_{l}")], (D, 2 * D)))
        grads[f"{p}wkv"] = f"g_{p}wkv"
        tasks.append(Task(f"ewq_t_{l}", "transpose", [Input(f"{p}wq")], (D, D)))
        tasks.append(Task(f"ewkv_t_{l}", "transpose", [Input(f"{p}wkv")], (2 * D, D)))
        tasks.append(Task(f"deln1_q_{l}", "matmul", [Input(f"deq_{l}"), Input(f"ewq_t_{l}")], (BS, D)))
        tasks.append(Task(f"deln1_kv_{l}", "matmul", [Input(f"dekv_{l}"), Input(f"ewkv_t_{l}")], (BS, D)))
        tasks.append(Task(f"deln1_{l}", "add", [Input(f"deln1_q_{l}"), Input(f"deln1_kv_{l}")], (BS, D)))
        tasks.append(Task(f"deh_ln1_{l}", "layer_norm_backward", [Input(f"eh_{l}"), Input(f"{p}ln1_g"), Input(f"deln1_{l}")], (BS, D), {"epsilon": 1e-5, "index": 0}))
        tasks.append(Task(f"g_{p}ln1_g", "layer_norm_backward", [Input(f"eh_{l}"), Input(f"{p}ln1_g"), Input(f"deln1_{l}")], (1, D), {"epsilon": 1e-5, "index": 1}))
        tasks.append(Task(f"g_{p}ln1_b", "layer_norm_backward", [Input(f"eh_{l}"), Input(f"{p}ln1_g"), Input(f"deln1_{l}")], (1, D), {"epsilon": 1e-5, "index": 2}))
        grads[f"{p}ln1_g"], grads[f"{p}ln1_b"] = f"g_{p}ln1_g", f"g_{p}ln1_b"
        tasks.append(Task(f"deh_{l}", "add", [Input(f"deres1_{l}"), Input(f"deh_ln1_{l}")], (BS, D)))
        de_cur = f"deh_{l}"

    tasks.append(Task("g_enc_emb", "embedding_backward", [Input(de_cur)], (V, D), {"src_ids": src_tok}))
    tasks.append(Task("g_tok_emb", "add_many", [Input("g_lm_emb"), Input("g_dec_emb"), Input("g_enc_emb")], (V, D)))
    grads["tok_emb"] = "g_tok_emb"

    updates = _emit_optimizer_tasks(tasks, spec, weights, parameters, state_parameters, grads)

    enc_pos = np.tile(sinusoidal_pos_encoding(T_src, D), (spec.batch, 1))
    dec_pos = np.tile(sinusoidal_pos_encoding(T_dec, D), (spec.batch, 1))
    constants = {
        "loss_seed": np.ones((1, 1), dtype=np.float32),
        "enc_pos": enc_pos,
        "dec_pos": dec_pos,
    }
    plan = StepPlan(tasks, constants, parameters, updates, "loss", 1, state_parameters)
    moments = {k: {n: np.zeros_like(a) for n, a in weights.items()} for k in ("m", "v")}
    return plan, weights, moments


def sample_batch_from_stream(
    stream: np.ndarray, batch: int, seq_len: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Sample (B*T,) input_ids and next-token target_ids from a token stream."""
    max_start = len(stream) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch)
    offsets = np.arange(seq_len, dtype=np.int64)
    idx = starts[:, None] + offsets[None, :]
    return stream[idx].ravel(), stream[idx + 1].ravel()


def _is_int_dtype(dtype_str: str) -> bool:
    d = str(dtype_str).lower()
    return d.startswith("int") or d.startswith("uint")


def _schema_is_token_stream(
    input_schema: dict[str, dict], input_vocabs: dict[str, int]
) -> bool:
    if not input_schema or not input_vocabs:
        return False
    return all(
        _is_int_dtype(meta.get("dtype", "float32")) and len(meta.get("shape", ())) == 2
        for meta in input_schema.values()
    )


def _normalize_input_array(arr: np.ndarray, meta: dict) -> np.ndarray:
    """Coerce an array chunk into the shape/dtype expected by the compiled StepPlan."""
    shape = tuple(int(d) for d in meta["shape"])
    dt = str(meta.get("dtype", "float32")).lower()
    a = np.asarray(arr)
    if _is_int_dtype(dt):
        return a.astype(np.int64, copy=False).reshape(-1)
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    else:
        a = a.astype(np.float32, copy=False)
    if len(shape) == 4:
        return a.reshape(shape[0], shape[1] * shape[2] * shape[3])
    return a.reshape(shape)


def sample_schema_batch(
    input_schema: dict[str, dict],
    input_vocabs: dict[str, int],
    target_classes: dict[str, int],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Generate one deterministic synthetic batch matching any recipe's input schema."""
    batch: dict[str, np.ndarray] = {}
    for name, meta in input_schema.items():
        shape = tuple(int(d) for d in meta["shape"])
        dt = str(meta.get("dtype", "float32")).lower()
        if _is_int_dtype(dt):
            hi = int(input_vocabs.get(name, target_classes.get(name, 2)))
            hi = max(2, hi)
            arr = rng.integers(0, hi, size=shape, dtype=np.int64)
            batch[name] = arr.ravel()
        else:
            arr = rng.normal(0.0, 0.5, size=shape).astype(np.float32)
            batch[name] = _normalize_input_array(arr, meta)
    return batch


def sample_batch_from_arrays(
    arrays: dict[str, np.ndarray],
    input_schema: dict[str, dict],
    rng: np.random.Generator,
    *,
    input_vocabs: dict[str, int] | None = None,
    target_classes: dict[str, int] | None = None,
) -> dict[str, np.ndarray]:
    """Sample a minibatch from named dataset arrays aligned on leading dimension N."""
    first_arr = next(iter(arrays.values()))
    n_total = int(first_arr.shape[0])
    batch_size = int(next(iter(input_schema.values()))["shape"][0])
    replace = n_total < batch_size
    idx = rng.choice(n_total, size=batch_size, replace=replace)
    batch: dict[str, np.ndarray] = {}
    for name, meta in input_schema.items():
        if name in arrays:
            batch[name] = _normalize_input_array(arrays[name][idx], meta)
        else:
            batch[name] = sample_schema_batch(
                {name: meta},
                input_vocabs or {},
                target_classes or {},
                rng,
            )[name]
    return batch


def sample_token_schema_batch(
    stream: np.ndarray,
    input_schema: dict[str, dict],
    input_vocabs: dict[str, int],
    target_classes: dict[str, int],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Sample a Causal LM or Seq2Seq batch dict from a 1D integer token stream."""
    keys = list(input_schema.keys())
    if "src_tokens" in input_schema and "tgt_tokens" in input_schema:
        src_b, src_t = (int(d) for d in input_schema["src_tokens"]["shape"])
        tgt_b, tgt_t = (int(d) for d in input_schema["tgt_tokens"]["shape"])
        src_vocab = max(2, int(input_vocabs.get("src_tokens", 256)))
        tgt_vocab = max(2, int(input_vocabs.get("tgt_tokens", src_vocab)))
        tgt_cls = max(2, int(target_classes.get("targets", tgt_vocab)))
        span = src_t + tgt_t + 1
        max_start = max(1, len(stream) - span)
        starts = rng.integers(0, max_start, size=src_b)
        src_idx = starts[:, None] + np.arange(src_t, dtype=np.int64)[None, :]
        dec_idx = (starts + src_t)[:, None] + np.arange(tgt_t, dtype=np.int64)[None, :]
        out: dict[str, np.ndarray] = {
            "src_tokens": (stream[src_idx % len(stream)] % src_vocab).astype(np.int64).ravel(),
            "tgt_tokens": (stream[dec_idx % len(stream)] % tgt_vocab).astype(np.int64).ravel(),
        }
        if "targets" in input_schema:
            out["targets"] = (stream[(dec_idx + 1) % len(stream)] % tgt_cls).astype(np.int64).ravel()
        return out

    # Standard Causal LM: first non-target key is tokens, targets is next-token shift
    tok_key = next((k for k in keys if k != "targets"), keys[0])
    b, t = (int(d) for d in input_schema[tok_key]["shape"])
    vocab = max(2, int(input_vocabs.get(tok_key, 256)))
    tgt_cls = max(2, int(target_classes.get("targets", vocab)))
    inp, tgt = sample_batch_from_stream(stream, b, t, rng)
    out = {tok_key: (inp % vocab).astype(np.int64)}
    if "targets" in input_schema:
        out["targets"] = (tgt % tgt_cls).astype(np.int64)
    return out


def load_recipe_training_data(
    bundle,
    *,
    data_path: Path | None = None,
    dataset_name: str | None = None,
    data_dir: Path | None = None,
    corpus_root: Path | None = None,
    synthetic: bool = False,
    seed: int = 2026,
) -> dict:
    """Resolve train/val data for any ``DiLoCoRecipeBundle``.

    Returns a dict with ``train_tokens``, ``val_tokens``, ``train_arrays``,
    ``val_arrays``, and ``source`` describing what was loaded.
    """
    if synthetic:
        return dict(
            train_tokens=None,
            val_tokens=None,
            train_arrays=None,
            val_arrays=None,
            source="synthetic",
        )

    schema = bundle.input_schema
    if data_path is not None:
        with np.load(Path(data_path), allow_pickle=False) as npz:
            files = set(npz.files)
            if any(k.startswith("train/") for k in files):
                train_arrays = {
                    k[len("train/") :]: np.asarray(npz[k])
                    for k in files
                    if k.startswith("train/")
                }
                val_arrays = {
                    k[len("val/") :]: np.asarray(npz[k])
                    for k in files
                    if k.startswith("val/")
                }
                if not val_arrays:
                    val_arrays = train_arrays
            else:
                raw = {k: np.asarray(npz[k]) for k in files if k in schema}
                if not raw:
                    raise ValueError(
                        f"NPZ {data_path} contains none of recipe inputs {sorted(schema)}; "
                        f"found keys {sorted(files)}"
                    )
                n_total = int(next(iter(raw.values())).shape[0])
                split = max(bundle.batch_size, int(n_total * 0.9))
                if split >= n_total:
                    train_arrays = raw
                    val_arrays = raw
                else:
                    train_arrays = {k: v[:split] for k, v in raw.items()}
                    val_arrays = {k: v[split:] for k, v in raw.items()}
        return dict(
            train_tokens=None,
            val_tokens=None,
            train_arrays=train_arrays,
            val_arrays=val_arrays,
            source=f"npz:{data_path}",
        )

    ds_name = dataset_name or bundle.dataset
    if ds_name in ("mnist", "fashion-mnist"):
        from ygaraty.training.datasets import load_dataset

        cache_dir = data_dir or (Path.home() / ".cache/ygaraty/datasets")
        try:
            ds = load_dataset(ds_name, cache_dir)
        except Exception:
            if dataset_name is not None:
                raise
            # Offline fallback when dataset was only a recipe default hint
            return dict(
                train_tokens=None,
                val_tokens=None,
                train_arrays=None,
                val_arrays=None,
                source="synthetic-fallback",
            )
        img_key = next(
            (k for k, m in schema.items() if not _is_int_dtype(m.get("dtype", "float32"))),
            "images",
        )
        tgt_key = next(
            (k for k, m in schema.items() if _is_int_dtype(m.get("dtype", "float32"))),
            "targets",
        )
        return dict(
            train_tokens=None,
            val_tokens=None,
            train_arrays={
                img_key: ds.train_images.astype(np.float32) / 255.0,
                tgt_key: ds.train_labels.astype(np.int64),
            },
            val_arrays={
                img_key: ds.test_images.astype(np.float32) / 255.0,
                tgt_key: ds.test_labels.astype(np.int64),
            },
            source=f"dataset:{ds_name}",
        )

    if _schema_is_token_stream(schema, bundle.input_vocabs):
        vocab = max(bundle.input_vocabs.values())
        tr, va = load_repo_corpus_tokens(corpus_root or Path.cwd(), vocab)
        return dict(
            train_tokens=tr,
            val_tokens=va,
            train_arrays=None,
            val_arrays=None,
            source=f"corpus:{corpus_root or Path.cwd()}",
        )

    return dict(
        train_tokens=None,
        val_tokens=None,
        train_arrays=None,
        val_arrays=None,
        source="synthetic",
    )


def _compute_bundle_lr(opt_spec: dict, step: int) -> float | None:
    warmup = int(opt_spec.get("warmup_steps", 0))
    sched = str(opt_spec.get("lr_schedule", "inv_sqrt"))
    if warmup <= 0 and sched != "cosine":
        return None
    lr = float(opt_spec.get("lr", opt_spec.get("learning_rate", 1e-3)))
    if sched == "cosine":
        return cosine_lr(
            step,
            lr,
            warmup,
            int(opt_spec.get("total_steps", 0)),
            float(opt_spec.get("min_lr_ratio", 0.1)),
        )
    return inv_sqrt_lr(step, lr, warmup)


def _pack_shard_arrays(
    arrays: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """Pack arbitrary-rank shard arrays into rank-2 float32 tensors for YGT1 transport."""
    payload: dict[str, np.ndarray] = {}
    shapes: dict[str, list[int]] = {}
    for k, v in arrays.items():
        arr = np.asarray(v)
        shapes[k] = list(arr.shape)
        n = int(arr.shape[0])
        payload[f"ds/{k}"] = arr.astype(np.float32).reshape(n, -1)
    return payload, shapes


def _unpack_shard_arrays(
    tensors: dict[str, np.ndarray],
    shapes: dict[str, list[int]],
    input_schema: dict[str, dict],
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, orig_shape in shapes.items():
        tk = f"ds/{k}"
        if tk not in tensors:
            continue
        arr = tensors[tk].reshape(tuple(int(d) for d in orig_shape))
        dt = str(input_schema.get(k, {}).get("dtype", "float32")).lower()
        out[k] = np.rint(arr).astype(np.int64) if _is_int_dtype(dt) else arr.astype(np.float32)
    return out


_recv_exact = tensor_transport.recv_exact
send_chunked_msg = tensor_transport.send_chunked_msg
recv_chunked_msg = tensor_transport.recv_chunked_msg
_rpc_call = tensor_transport.rpc_call


def run_worker_node(
    host: str,
    port: int,
    *,
    tier: str = "tiny",
    local_steps: int,
    seed: int = 2026,
    mixed_precision: bool = True,
    wire_dtype: str = "f32le",
    spec: TransformerTierSpec | None = None,
    recipe_bundle=None,
    backend: str = "auto",
    batch_sampler=None,
    step_plan_builder=None,
) -> dict:
    """Connect to the LAN DiLoCo coordinator and execute local rounds for any recipe."""
    if recipe_bundle is not None:
        plan, weights, moments = recipe_bundle.step_plan_builder(seed)
        opt_spec = recipe_bundle.optimizer_spec or {}
        batch_size = int(recipe_bundle.batch_size)
        tokens_per_step = int(recipe_bundle.tokens_per_step)
        dropout_prob = float(
            opt_spec.get(
                "dropout",
                (recipe_bundle.summary or {}).get("dropout", 0.0),
            )
        )
    else:
        spec = spec or TIERS[tier]
        if step_plan_builder is not None:
            plan, weights, moments = step_plan_builder(seed)
        else:
            plan, weights, moments = build_transformer_step_plan(spec, seed=seed)
        opt_spec = {
            "lr": spec.lr,
            "warmup_steps": spec.warmup_steps,
            "lr_schedule": spec.lr_schedule,
            "total_steps": spec.total_steps,
            "min_lr_ratio": spec.min_lr_ratio,
        }
        batch_size = int(spec.batch)
        tokens_per_step = int(spec.batch * spec.seq_len)
        dropout_prob = float(spec.dropout)

    ex = open_training_executor(backend=backend, mixed_precision=mixed_precision)
    try:
        compiled = ex.compile_step_schedule(plan, weights, moments)
        init_meta, init_tensors, tx0, rx0 = _rpc_call(
            host,
            port,
            dict(
                type="hello",
                device=ex.device_name,
                backend=ex.backend,
                local_steps=local_steps,
            ),
            {},
        )
        worker_id = int(init_meta["worker_id"])
        shard = (
            init_tensors["shard"].astype(np.uint32).ravel()
            if "shard" in init_tensors
            else np.empty(0, dtype=np.uint32)
        )
        shard_arrays: dict[str, np.ndarray] = {}
        if recipe_bundle is not None and init_meta.get("shard_shapes"):
            shard_arrays = _unpack_shard_arrays(
                init_tensors, init_meta["shard_shapes"], recipe_bundle.input_schema
            )
        rng = np.random.default_rng(int(init_meta["worker_seed"]))
        step_counter = int(init_meta.get("start_step", 0))

        total_gpu_s = 0.0
        total_net_s = 0.0
        total_steps = 0
        total_tx = tx0
        total_rx = rx0
        cur_round = int(init_meta.get("start_round", 1))

        while True:
            t_net0 = time.perf_counter()
            msg_meta, msg_tensors, tx_b, rx_b = _rpc_call(
                host,
                port,
                dict(type="get_round", worker_id=worker_id, round=cur_round),
                {},
            )
            total_net_s += time.perf_counter() - t_net0
            total_tx += tx_b
            total_rx += rx_b
            mtype = msg_meta.get("type")
            if mtype == "wait":
                time.sleep(0.05)
                continue
            if mtype == "done":
                break

            h_steps = int(msg_meta.get("local_steps", local_steps))
            ex.load_compiled_weights(compiled, msg_tensors, reset_moments=False)

            round_losses: list[float] = []
            round_gpu_s = 0.0
            pos_cache: dict[tuple[int, int], np.ndarray] = {}
            last_bucket: tuple[int | None, int | None] = (None, None)
            BT = spec.batch * spec.seq_len if spec is not None else 0
            BS = spec.batch * (spec.src_seq_len or spec.seq_len) if spec is not None else 0

            def _get_pos(total_rows: int, seq_t: int) -> np.ndarray:
                key = (total_rows, seq_t)
                if key not in pos_cache:
                    pos_cache[key] = np.tile(
                        sinusoidal_pos_encoding(seq_t, spec.hidden), (total_rows // seq_t, 1)
                    )
                return pos_cache[key]

            for _ in range(h_steps):
                step_counter += 1
                if batch_sampler is not None:
                    sample = batch_sampler(
                        worker_id,
                        batch_size,
                        spec.seq_len if spec is not None else 0,
                        rng,
                    )
                    if isinstance(sample, dict):
                        ex.set_compiled_batch(compiled, sample)
                    elif len(sample) == 4:
                        src_ids, inp, tgt, bspec = sample
                        b_src_t, b_dec_t = int(bspec[0]), int(bspec[1])
                        if last_bucket != (b_src_t, b_dec_t):
                            ex.set_compiled_bucket(
                                compiled,
                                b_dec_t,
                                b_src_t,
                                enc_pos=_get_pos(BS, b_src_t),
                                dec_pos=_get_pos(BT, b_dec_t),
                            )
                            last_bucket = (b_src_t, b_dec_t)
                        ex.set_compiled_tokens(compiled, inp, tgt, src_ids=src_ids)
                    elif len(sample) == 3 and isinstance(sample[2], (int, np.integer)):
                        inp, tgt, b_dec_t = sample[0], sample[1], int(sample[2])
                        if last_bucket != (None, b_dec_t):
                            ex.set_compiled_bucket(compiled, b_dec_t)
                            last_bucket = (None, b_dec_t)
                        ex.set_compiled_tokens(compiled, inp, tgt)
                    elif len(sample) == 3:
                        src_ids, inp, tgt = sample
                        ex.set_compiled_tokens(compiled, inp, tgt, src_ids=src_ids)
                    else:
                        inp, tgt = sample
                        ex.set_compiled_tokens(compiled, inp, tgt)
                elif recipe_bundle is not None:
                    if shard_arrays:
                        batch_dict = sample_batch_from_arrays(
                            shard_arrays,
                            recipe_bundle.input_schema,
                            rng,
                            input_vocabs=recipe_bundle.input_vocabs,
                            target_classes=recipe_bundle.target_classes,
                        )
                    elif shard.size > 0:
                        batch_dict = sample_token_schema_batch(
                            shard,
                            recipe_bundle.input_schema,
                            recipe_bundle.input_vocabs,
                            recipe_bundle.target_classes,
                            rng,
                        )
                    else:
                        batch_dict = sample_schema_batch(
                            recipe_bundle.input_schema,
                            recipe_bundle.input_vocabs,
                            recipe_bundle.target_classes,
                            rng,
                        )
                    ex.set_compiled_batch(compiled, batch_dict)
                else:
                    inp, tgt = sample_batch_from_stream(
                        shard, spec.batch, spec.seq_len, rng
                    )
                    ex.set_compiled_tokens(compiled, inp, tgt)

                lr_now = _compute_bundle_lr(opt_spec, step_counter)
                if lr_now is not None:
                    ex.set_compiled_lr(compiled, lr_now)
                if dropout_prob > 0.0:
                    ex.set_compiled_dropout(
                        compiled, seed=(worker_id + 1) * 1000003 + step_counter, training=True
                    )
                loss, dt = ex.step_compiled(compiled, step_counter)
                round_losses.append(loss)
                round_gpu_s += dt
            total_gpu_s += round_gpu_s
            total_steps += h_steps

            updated = ex.read_compiled_weights(compiled)
            deltas = {
                k: (msg_tensors[k] - updated[k]).astype(np.float32)
                for k in msg_tensors
            }
            t_net1 = time.perf_counter()
            _, _, tx_d, rx_d = _rpc_call(
                host,
                port,
                dict(
                    type="put_delta",
                    worker_id=worker_id,
                    round=cur_round,
                    steps=h_steps,
                    gpu_seconds=round_gpu_s,
                    mean_loss=float(np.mean(round_losses)),
                    last_loss=float(round_losses[-1]),
                ),
                deltas,
                wire_dtype=wire_dtype,
            )
            total_net_s += time.perf_counter() - t_net1
            total_tx += tx_d
            total_rx += rx_d
            cur_round += 1

        out = dict(
            device=ex.device_name,
            backend=ex.backend,
            local_steps=local_steps,
            total_steps=total_steps,
            total_samples=total_steps * batch_size,
            total_tokens=total_steps * tokens_per_step,
            gpu_seconds=round(total_gpu_s, 3),
            net_seconds=round(total_net_s, 3),
            tx_mb=round(total_tx / (1024 * 1024), 2),
            rx_mb=round(total_rx / (1024 * 1024), 2),
        )
        return out
    finally:
        ex.close()


def run_coordinator(
    *,
    tier: str = "tiny",
    num_workers: int,
    rounds: int,
    train_tokens: np.ndarray | None = None,
    val_tokens: np.ndarray | None = None,
    train_arrays: dict[str, np.ndarray] | None = None,
    val_arrays: dict[str, np.ndarray] | None = None,
    bind_host: str = "0.0.0.0",
    port: int = 0,
    outer_lr: float = 0.7,
    outer_momentum: float = 0.9,
    seed: int = 2026,
    wire_dtype: str = "f32le",
    spec: TransformerTierSpec | None = None,
    recipe_bundle=None,
    backend: str = "auto",
    val_batches: list | None = None,
    checkpoint_dir: Path | None = None,
    resume_from: Path | None = None,
    eval_interval: int = 0,
    swa_start_round: int = 0,
    timeout: float = 3600.0,
    on_listen=None,
    on_round=None,
    step_plan_builder=None,
) -> dict:
    """Coordinate a live LAN DiLoCo session over fresh-socket YGT1 TCP for any recipe."""
    import sys

    if recipe_bundle is not None:
        model_name = recipe_bundle.name
        batch_size = int(recipe_bundle.batch_size)
        tokens_per_step = int(recipe_bundle.tokens_per_step)
        _, weights, moments = recipe_bundle.step_plan_builder(seed)
        eval_builder = recipe_bundle.eval_step_plan_builder or recipe_bundle.step_plan_builder
        eval_plan, _, _ = eval_builder(seed)
    else:
        spec = spec or TIERS[tier]
        model_name = spec.name
        batch_size = int(spec.batch)
        tokens_per_step = int(spec.batch * spec.seq_len)
        if step_plan_builder is not None:
            _, weights, moments = step_plan_builder(seed)
        else:
            _, weights, moments = build_transformer_step_plan(spec, seed=seed)
        eval_spec = TransformerTierSpec(
            name=spec.name,
            layers=spec.layers,
            hidden=spec.hidden,
            ffn=spec.ffn,
            heads=spec.heads,
            vocab=spec.vocab,
            batch=spec.batch,
            seq_len=spec.seq_len,
            lr=spec.lr,
            label_smoothing=0.0,
            weight_decay=0.0,
            dropout=0.0,
            warmup_steps=0,
            ignore_index=spec.ignore_index,
            clip_norm=0.0,
            enc_layers=spec.enc_layers,
            src_seq_len=spec.src_seq_len,
        )
        if step_plan_builder is not None:
            eval_plan, _, _ = step_plan_builder(seed)
        else:
            eval_plan, _, _ = build_transformer_step_plan(eval_spec, seed=seed)

    param_count = sum(a.size for a in weights.values())
    outer_vel = {k: np.zeros_like(v, dtype=np.float32) for k, v in weights.items()}
    start_round = 1
    start_steps = 0
    if resume_from is not None and Path(resume_from).is_file():
        weights, outer_vel, ckpt_meta = load_checkpoint(Path(resume_from))
        start_round = ckpt_meta["round_num"] + 1
        start_steps = ckpt_meta["total_steps"]

    if val_batches is None:
        val_rng = np.random.default_rng(seed + 999)
        if recipe_bundle is not None:
            if val_arrays:
                val_batches = [
                    sample_batch_from_arrays(
                        val_arrays,
                        recipe_bundle.input_schema,
                        val_rng,
                        input_vocabs=recipe_bundle.input_vocabs,
                        target_classes=recipe_bundle.target_classes,
                    )
                    for _ in range(4)
                ]
            elif val_tokens is not None and len(val_tokens) > 0:
                val_batches = [
                    sample_token_schema_batch(
                        val_tokens,
                        recipe_bundle.input_schema,
                        recipe_bundle.input_vocabs,
                        recipe_bundle.target_classes,
                        val_rng,
                    )
                    for _ in range(4)
                ]
            else:
                val_batches = [
                    sample_schema_batch(
                        recipe_bundle.input_schema,
                        recipe_bundle.input_vocabs,
                        recipe_bundle.target_classes,
                        val_rng,
                    )
                    for _ in range(4)
                ]
        else:
            assert val_tokens is not None
            val_batches = [
                sample_batch_from_stream(val_tokens, spec.batch, spec.seq_len, val_rng)
                for _ in range(4)
            ]

    eval_ex = open_training_executor(backend=backend, mixed_precision=True)
    eval_compiled = eval_ex.compile_step_schedule(eval_plan, weights, moments)

    def eval_val_loss(w: dict[str, np.ndarray]) -> float:
        eval_ex.load_compiled_weights(eval_compiled, w)
        losses = []
        for batch in val_batches:
            if isinstance(batch, dict):
                losses.append(eval_ex.eval_compiled_batch(eval_compiled, batch))
            elif len(batch) == 3:
                s_ids, x_ids, y_ids = batch
                losses.append(eval_ex.eval_compiled_loss(eval_compiled, x_ids, y_ids, src_ids=s_ids))
            else:
                x_ids, y_ids = batch
                losses.append(eval_ex.eval_compiled_loss(eval_compiled, x_ids, y_ids))
        return float(np.mean(losses))

    init_val_loss = eval_val_loss(weights)
    best_val_loss = [init_val_loss]

    lock = threading.Lock()
    cond = threading.Condition(lock)
    workers_meta: list[dict] = []
    shard_len = (len(train_tokens) // num_workers) if train_tokens is not None else 0
    array_n = int(next(iter(train_arrays.values())).shape[0]) if train_arrays else 0
    array_shard_len = array_n // num_workers if array_n >= num_workers else 0
    end_round = start_round + rounds - 1
    current_round = start_round
    round_deltas: dict[int, tuple[dict, dict[str, np.ndarray]]] = {}
    round_start_t = [0.0]
    train_start_t = [0.0]
    done_workers = set()
    round_logs: list[dict] = []
    stats = dict(
        total_samples=0,
        total_tokens=0,
        total_steps=start_steps,
        total_sync_s=0.0,
        total_bytes=0,
    )
    swa_weights: dict[str, np.ndarray] = {}
    swa_count = [0]
    finished = threading.Event()

    def handle_conn(conn: socket.socket):
        nonlocal current_round
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(120.0)
            req_meta, req_tensors, rx_b = recv_chunked_msg(conn)
            rtype = req_meta.get("type")
            if rtype == "hello":
                with cond:
                    wid = len(workers_meta)
                    workers_meta.append(req_meta)
                    shard = (
                        train_tokens[wid * shard_len : (wid + 1) * shard_len]
                        if train_tokens is not None
                        else None
                    )
                    worker_arrays = None
                    if train_arrays:
                        if array_shard_len > 0:
                            lo = wid * array_shard_len
                            hi = array_n if wid == num_workers - 1 else (wid + 1) * array_shard_len
                            worker_arrays = {k: v[lo:hi] for k, v in train_arrays.items()}
                        else:
                            worker_arrays = train_arrays
                    if len(workers_meta) == num_workers:
                        now = time.perf_counter()
                        train_start_t[0] = now
                        round_start_t[0] = now
                        cond.notify_all()
                init_payload: dict[str, np.ndarray] = {}
                shard_shapes: dict[str, list[int]] = {}
                if shard is not None:
                    init_payload["shard"] = shard.astype(np.float32).reshape(1, -1)
                if worker_arrays is not None:
                    arr_payload, shard_shapes = _pack_shard_arrays(worker_arrays)
                    init_payload.update(arr_payload)
                tx_b = send_chunked_msg(
                    conn,
                    dict(
                        type="init",
                        worker_id=wid,
                        worker_seed=seed + 100 * (wid + 1),
                        start_round=start_round,
                        start_step=start_steps // max(1, num_workers),
                        shard_shapes=shard_shapes,
                    ),
                    init_payload,
                )
                with lock:
                    stats["total_bytes"] += rx_b + tx_b
            elif rtype == "get_round":
                wid = int(req_meta["worker_id"])
                want_r = int(req_meta["round"])
                with cond:
                    while len(workers_meta) < num_workers or (
                        current_round < want_r and current_round <= end_round
                    ):
                        cond.wait(timeout=0.5)
                    if current_round > end_round:
                        done_workers.add(wid)
                        if len(done_workers) >= num_workers:
                            finished.set()
                        resp_meta, resp_tensors = dict(type="done"), {}
                    else:
                        resp_meta = dict(
                            type="round",
                            round=current_round,
                            local_steps=int(workers_meta[wid]["local_steps"]),
                        )
                        resp_tensors = {k: v.copy() for k, v in weights.items()}
                tx_b = send_chunked_msg(
                    conn,
                    resp_meta,
                    resp_tensors,
                    wire_dtype=wire_dtype if resp_tensors else "f32le",
                )
                with lock:
                    stats["total_bytes"] += rx_b + tx_b
            elif rtype == "put_delta":
                wid = int(req_meta["worker_id"])
                r_num = int(req_meta["round"])
                tx_b = send_chunked_msg(conn, dict(type="ok"), {})
                with cond:
                    stats["total_bytes"] += rx_b + tx_b
                    if r_num == current_round and wid not in round_deltas:
                        round_deltas[wid] = (req_meta, req_tensors)
                        if len(round_deltas) == num_workers:
                            step_counts = [int(round_deltas[i][0]["steps"]) for i in range(num_workers)]
                            sum_steps = sum(step_counts)
                            stats["total_steps"] += sum_steps
                            stats["total_samples"] += sum_steps * batch_size
                            stats["total_tokens"] += sum_steps * tokens_per_step
                            for k in weights:
                                avg_delta = np.zeros_like(weights[k], dtype=np.float32)
                                for i, sc in enumerate(step_counts):
                                    avg_delta += (sc / sum_steps) * round_deltas[i][1][k]
                                outer_vel[k] = outer_momentum * outer_vel[k] + avg_delta
                                weights[k] = (
                                    weights[k]
                                    - outer_lr * (outer_momentum * outer_vel[k] + avg_delta)
                                ).astype(np.float32)
                            if swa_start_round > 0 and current_round >= swa_start_round:
                                swa_count[0] += 1
                                c_n = float(swa_count[0])
                                for k in weights:
                                    if k not in swa_weights:
                                        swa_weights[k] = weights[k].astype(np.float64, copy=True)
                                    else:
                                        swa_weights[k] += (weights[k] - swa_weights[k]) / c_n
                            now = time.perf_counter()
                            round_wall = now - round_start_t[0]
                            max_gpu_s = max(float(round_deltas[i][0]["gpu_seconds"]) for i in range(num_workers))
                            sync_s = max(0.0, round_wall - max_gpu_s)
                            stats["total_sync_s"] += sync_s
                            mean_loss = float(np.mean([round_deltas[i][0]["mean_loss"] for i in range(num_workers)]))
                            val_now = None
                            if eval_interval > 0 and (
                                (current_round - start_round + 1) % eval_interval == 0
                                or current_round == end_round
                            ):
                                val_now = eval_val_loss(weights)
                                if checkpoint_dir is not None and val_now < best_val_loss[0]:
                                    best_val_loss[0] = val_now
                                    save_checkpoint(
                                        Path(checkpoint_dir) / "best.npz",
                                        weights,
                                        outer_vel,
                                        round_num=current_round,
                                        total_steps=stats["total_steps"],
                                        val_loss=val_now,
                                    )
                            if checkpoint_dir is not None and current_round == end_round:
                                save_checkpoint(
                                    Path(checkpoint_dir) / "last.npz",
                                    weights,
                                    outer_vel,
                                    round_num=current_round,
                                    total_steps=stats["total_steps"],
                                    val_loss=val_now,
                                )
                            rec = dict(
                                round=current_round,
                                steps=sum_steps,
                                samples=sum_steps * batch_size,
                                tokens=sum_steps * tokens_per_step,
                                wall_s=round(round_wall, 3),
                                max_gpu_s=round(max_gpu_s, 3),
                                sync_s=round(sync_s, 3),
                                mean_train_loss=round(mean_loss, 4),
                            )
                            if val_now is not None:
                                rec["val_nll"] = round(val_now, 4)
                            rec["total_steps"] = stats["total_steps"]
                            round_logs.append(rec)
                            if on_round is not None:
                                on_round(rec)
                            val_str = f" val_loss={val_now:.4f}" if val_now is not None else ""
                            print(
                                f"[diloco {model_name} {num_workers}w] round {current_round}/{end_round}: "
                                f"wall={round_wall:.2f}s max_gpu={max_gpu_s:.2f}s sync={sync_s:.2f}s "
                                f"loss={mean_loss:.4f}{val_str}",
                                file=sys.stderr,
                                flush=True,
                            )
                            round_deltas.clear()
                            current_round += 1
                            round_start_t[0] = time.perf_counter()
                            cond.notify_all()
        finally:
            try:
                conn.close()
            except OSError:
                pass

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((bind_host, port))
    actual_port = srv.getsockname()[1]
    srv.listen(max(16, num_workers * 4))
    srv.settimeout(0.5)

    def accept_loop():
        while not finished.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=handle_conn, args=(conn,), daemon=True).start()

    acc_thread = threading.Thread(target=accept_loop, daemon=True)
    acc_thread.start()
    if on_listen is not None:
        on_listen(actual_port)

    try:
        if not finished.wait(timeout=timeout):
            raise TimeoutError("Coordinator timed out waiting for rounds to finish")
        train_wall_s = sum(r["wall_s"] for r in round_logs)
        final_val_loss = eval_val_loss(weights)
        swa_val_loss = None
        if swa_count[0] > 0:
            swa_f32 = {k: v.astype(np.float32) for k, v in swa_weights.items()}
            swa_val_loss = eval_val_loss(swa_f32)
            if checkpoint_dir is not None:
                save_checkpoint(
                    Path(checkpoint_dir) / "swa.npz",
                    swa_f32,
                    outer_vel,
                    round_num=end_round,
                    total_steps=stats["total_steps"],
                    val_loss=swa_val_loss,
                )
        flops_total = 6.0 * param_count * stats["total_tokens"] if stats["total_tokens"] > 0 else 0.0
        result = dict(
            model=model_name,
            tier=model_name,
            params_m=round(param_count / 1e6, 4),
            num_workers=num_workers,
            workers=[
                dict(
                    device=m["device"],
                    backend=m["backend"],
                    local_steps=int(m["local_steps"]),
                )
                for m in workers_meta
            ],
            rounds=rounds,
            total_samples=stats["total_samples"],
            samples_per_sec=round(stats["total_samples"] / max(1e-6, train_wall_s), 1),
            total_tokens=stats["total_tokens"],
            train_wall_s=round(train_wall_s, 3),
            sync_overhead_pct=round(100.0 * stats["total_sync_s"] / max(1e-6, train_wall_s), 1),
            tokens_per_sec=round(stats["total_tokens"] / max(1e-6, train_wall_s), 1),
            useful_gflops=round((flops_total / max(1e-6, train_wall_s)) / 1e9, 1),
            network_mb=round(stats["total_bytes"] / (1024 * 1024), 2),
            val_loss_start=round(init_val_loss, 4),
            val_loss_end=round(final_val_loss, 4),
            round_logs=round_logs,
        )
        if swa_val_loss is not None:
            result["swa_val_loss"] = round(swa_val_loss, 4)
            result["swa_rounds"] = swa_count[0]
        return result
    finally:
        finished.set()
        srv.close()
        acc_thread.join(2.0)
        eval_ex.close()
