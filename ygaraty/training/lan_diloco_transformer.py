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
import struct
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ygaraty.backends.native.metal_training import MetalTrainingExecutor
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


def inv_sqrt_lr(step: int, peak_lr: float, warmup_steps: int) -> float:
    """Linear warmup followed by inverse-square-root decay (matching Transformer papers)."""
    if warmup_steps <= 0:
        return peak_lr
    s = max(1, step)
    if s <= warmup_steps:
        return peak_lr * (s / warmup_steps)
    return peak_lr * math.sqrt(warmup_steps / s)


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
    """Build a deterministic real-text train/val token stream from repo docs+code."""
    parts: list[str] = []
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
    """Build a compile-once batched (B*T, D) fused-QKV Causal Transformer StepPlan."""
    rng = np.random.default_rng(seed)
    BT = spec.batch * spec.seq_len
    D, FFN, V = spec.hidden, spec.ffn, spec.vocab
    Dh = D // spec.heads
    scale = 1.0 / math.sqrt(Dh)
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
    cur = "h_0"
    for l in range(spec.layers):
        p = f"l{l}_"
        tasks.append(Task(f"ln1_{l}", "layer_norm", [Input(cur), Input(f"{p}ln1_g"), Input(f"{p}ln1_b")], (BT, D), {"epsilon": 1e-5}))
        tasks.append(Task(f"qkv_{l}", "matmul", [Input(f"ln1_{l}"), Input(f"{p}wqkv")], (BT, 3 * D)))
        tasks.append(Task(f"ctx_{l}", "mha_causal_fwd", [Input(f"qkv_{l}")], (BT, D), {"seq_len": spec.seq_len, "head_dim": Dh, "scale": scale}))
        tasks.append(Task(f"ao_{l}", "matmul", [Input(f"ctx_{l}"), Input(f"{p}wo")], (BT, D)))
        ao_out = f"ao_{l}"
        if spec.dropout > 0.0:
            tasks.append(Task(f"drop_ao_{l}", "dropout", [Input(ao_out)], (BT, D), {"prob": spec.dropout, "tag": 2 * l + 1, "seed": 1}))
            ao_out = f"drop_ao_{l}"
        tasks.append(Task(f"res1_{l}", "add", [Input(cur), Input(ao_out)], (BT, D)))
        tasks.append(Task(f"ln2_{l}", "layer_norm", [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"{p}ln2_b")], (BT, D), {"epsilon": 1e-5}))
        tasks.append(Task(f"ff1_{l}", "matmul", [Input(f"ln2_{l}"), Input(f"{p}w1")], (BT, FFN)))
        tasks.append(Task(f"act_{l}", "relu", [Input(f"ff1_{l}")], (BT, FFN)))
        tasks.append(Task(f"ff2_{l}", "matmul", [Input(f"act_{l}"), Input(f"{p}w2")], (BT, D)))
        ff2_out = f"ff2_{l}"
        if spec.dropout > 0.0:
            tasks.append(Task(f"drop_ff2_{l}", "dropout", [Input(ff2_out)], (BT, D), {"prob": spec.dropout, "tag": 2 * l + 2, "seed": 1}))
            ff2_out = f"drop_ff2_{l}"
        tasks.append(Task(f"h_{l+1}", "add", [Input(f"res1_{l}"), Input(ff2_out)], (BT, D)))
        cur = f"h_{l+1}"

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
        p = f"l{l}_"
        d_ff2_in = d_cur
        if spec.dropout > 0.0:
            tasks.append(Task(f"d_drop_ff2_{l}", "dropout", [Input(d_cur)], (BT, D), {"prob": spec.dropout, "tag": 2 * l + 2, "seed": 1}))
            d_ff2_in = f"d_drop_ff2_{l}"
        tasks.append(Task(f"act_t_{l}", "transpose", [Input(f"act_{l}")], (FFN, BT)))
        tasks.append(Task(f"g_{p}w2", "matmul", [Input(f"act_t_{l}"), Input(d_ff2_in)], (FFN, D)))
        grads[f"{p}w2"] = f"g_{p}w2"
        tasks.append(Task(f"w2_t_{l}", "transpose", [Input(f"{p}w2")], (D, FFN)))
        tasks.append(Task(f"d_act_{l}", "matmul", [Input(d_ff2_in), Input(f"w2_t_{l}")], (BT, FFN)))
        tasks.append(Task(f"d_ff1_{l}", "relu_backward", [Input(f"ff1_{l}"), Input(f"d_act_{l}")], (BT, FFN)))
        tasks.append(Task(f"ln2_t_{l}", "transpose", [Input(f"ln2_{l}")], (D, BT)))
        tasks.append(Task(f"g_{p}w1", "matmul", [Input(f"ln2_t_{l}"), Input(f"d_ff1_{l}")], (D, FFN)))
        grads[f"{p}w1"] = f"g_{p}w1"
        tasks.append(Task(f"w1_t_{l}", "transpose", [Input(f"{p}w1")], (FFN, D)))
        tasks.append(Task(f"d_ln2_{l}", "matmul", [Input(f"d_ff1_{l}"), Input(f"w1_t_{l}")], (BT, D)))
        tasks.append(Task(f"d_res1_ln2_{l}", "layer_norm_backward", [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"d_ln2_{l}")], (BT, D), {"epsilon": 1e-5, "index": 0}))
        tasks.append(Task(f"g_{p}ln2_g", "layer_norm_backward", [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"d_ln2_{l}")], (1, D), {"epsilon": 1e-5, "index": 1}))
        tasks.append(Task(f"g_{p}ln2_b", "layer_norm_backward", [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"d_ln2_{l}")], (1, D), {"epsilon": 1e-5, "index": 2}))
        grads[f"{p}ln2_g"], grads[f"{p}ln2_b"] = f"g_{p}ln2_g", f"g_{p}ln2_b"
        tasks.append(Task(f"d_res1_{l}", "add", [Input(d_cur), Input(f"d_res1_ln2_{l}")], (BT, D)))

        d_ao_in = f"d_res1_{l}"
        if spec.dropout > 0.0:
            tasks.append(Task(f"d_drop_ao_{l}", "dropout", [Input(d_ao_in)], (BT, D), {"prob": spec.dropout, "tag": 2 * l + 1, "seed": 1}))
            d_ao_in = f"d_drop_ao_{l}"
        tasks.append(Task(f"ctx_t_{l}", "transpose", [Input(f"ctx_{l}")], (D, BT)))
        tasks.append(Task(f"g_{p}wo", "matmul", [Input(f"ctx_t_{l}"), Input(d_ao_in)], (D, D)))
        grads[f"{p}wo"] = f"g_{p}wo"
        tasks.append(Task(f"wo_t_{l}", "transpose", [Input(f"{p}wo")], (D, D)))
        tasks.append(Task(f"d_ctx_{l}", "matmul", [Input(d_ao_in), Input(f"wo_t_{l}")], (BT, D)))
        tasks.append(Task(f"d_qkv_{l}", "mha_causal_bwd", [Input(f"qkv_{l}"), Input(f"d_ctx_{l}")], (BT, 3 * D), {"seq_len": spec.seq_len, "head_dim": Dh, "scale": scale}))
        tasks.append(Task(f"ln1_t_{l}", "transpose", [Input(f"ln1_{l}")], (D, BT)))
        tasks.append(Task(f"g_{p}wqkv", "matmul", [Input(f"ln1_t_{l}"), Input(f"d_qkv_{l}")], (D, 3 * D)))
        grads[f"{p}wqkv"] = f"g_{p}wqkv"
        tasks.append(Task(f"wqkv_t_{l}", "transpose", [Input(f"{p}wqkv")], (3 * D, D)))
        tasks.append(Task(f"d_ln1_{l}", "matmul", [Input(f"d_qkv_{l}"), Input(f"wqkv_t_{l}")], (BT, D)))
        tasks.append(Task(f"d_h_ln1_{l}", "layer_norm_backward", [Input(f"h_{l}"), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")], (BT, D), {"epsilon": 1e-5, "index": 0}))
        tasks.append(Task(f"g_{p}ln1_g", "layer_norm_backward", [Input(f"h_{l}"), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")], (1, D), {"epsilon": 1e-5, "index": 1}))
        tasks.append(Task(f"g_{p}ln1_b", "layer_norm_backward", [Input(f"h_{l}"), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")], (1, D), {"epsilon": 1e-5, "index": 2}))
        grads[f"{p}ln1_g"], grads[f"{p}ln1_b"] = f"g_{p}ln1_g", f"g_{p}ln1_b"
        tasks.append(Task(f"d_h_{l}", "add", [Input(f"d_res1_{l}"), Input(f"d_h_ln1_{l}")], (BT, D)))
        d_cur = f"d_h_{l}"

    tasks.append(Task("g_tok_emb", "embedding_backward", [Input(d_cur)], (V, D), {"ids": tok.tolist()}))
    grads["tok_emb"] = "g_tok_emb"

    updates: dict[str, str] = {}
    opt_attrs = {"beta1": 0.9, "beta2": 0.98, "epsilon": 1e-8}
    for name, pid in parameters.items():
        sh = weights[name].shape
        gid, mid, vid = grads[pid], state_parameters["m"][name], state_parameters["v"][name]
        # Apply decoupled AdamW weight decay only to 2D weight matrices (not 1D LayerNorm params)
        wd = spec.weight_decay if (sh[0] > 1 and sh[1] > 1) else 0.0
        upd_attrs = {**opt_attrs, "learning_rate": spec.lr, "weight_decay": wd, "step": 1}
        tasks.append(Task(f"upd_m_{pid}", "adam_m", [Input(mid), Input(gid)], sh, opt_attrs))
        tasks.append(Task(f"upd_v_{pid}", "adam_v", [Input(vid), Input(gid)], sh, opt_attrs))
        tasks.append(Task(f"upd_w_{pid}", "adam_update", [Input(pid), Input(f"upd_m_{pid}"), Input(f"upd_v_{pid}")], sh, upd_attrs))
        updates[pid], updates[mid], updates[vid] = f"upd_w_{pid}", f"upd_m_{pid}", f"upd_v_{pid}"

    plan = StepPlan(tasks, {"loss_seed": np.ones((1, 1), dtype=np.float32)}, parameters, updates, "loss", 1, state_parameters)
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


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(mv[got:], n - got)
        if chunk == 0:
            raise EOFError("Peer closed TCP socket")
        got += chunk
    return bytes(buf)


def send_chunked_msg(
    sock: socket.socket,
    meta: dict,
    tensors: dict[str, np.ndarray],
    *,
    wire_dtype: str = "f32le",
) -> int:
    frames = tensor_transport.encode_chunked(
        meta, tensors, dtypes={k: wire_dtype for k in tensors}
    )
    sock.sendall(struct.pack("!I", len(frames)))
    total = 4
    for fr in frames:
        sock.sendall(struct.pack("!I", len(fr)))
        sock.sendall(fr)
        total += 4 + len(fr)
    return total


def recv_chunked_msg(
    sock: socket.socket,
) -> tuple[dict, dict[str, np.ndarray], int]:
    (n_frames,) = struct.unpack("!I", _recv_exact(sock, 4))
    frames: list[bytes] = []
    total = 4
    for _ in range(n_frames):
        (flen,) = struct.unpack("!I", _recv_exact(sock, 4))
        frames.append(_recv_exact(sock, flen))
        total += 4 + flen
    meta, tensors = tensor_transport.decode_chunked(frames)
    return meta, tensors, total


def _rpc_call(
    host: str,
    port: int,
    req_meta: dict,
    req_tensors: dict[str, np.ndarray],
    *,
    wire_dtype: str = "f32le",
    timeout: float = 45.0,
    retries: int = 5,
) -> tuple[dict, dict[str, np.ndarray], int, int]:
    """Fresh-socket-per-RPC chunked YGT1 call (immune to Wi-Fi idle-TCP stalls)."""
    last_err: Exception | None = None
    for attempt in range(retries):
        sock = None
        try:
            sock = socket.create_connection((host, port), timeout=timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(timeout)
            tx = send_chunked_msg(sock, req_meta, req_tensors, wire_dtype=wire_dtype)
            resp_meta, resp_tensors, rx = recv_chunked_msg(sock)
            return resp_meta, resp_tensors, tx, rx
        except (OSError, EOFError) as exc:
            last_err = exc
            time.sleep(0.2 * (attempt + 1))
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
    raise ConnectionError(f"RPC {req_meta.get('type')} to {host}:{port} failed: {last_err}")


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
    batch_sampler=None,
) -> dict:
    """Connect to the LAN DiLoCo coordinator and execute local GPU rounds."""
    spec = spec or TIERS[tier]
    plan, weights, moments = build_transformer_step_plan(spec, seed=seed)
    ex = MetalTrainingExecutor(mixed_precision=mixed_precision)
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
        shard = init_tensors["shard"].astype(np.uint32).ravel() if "shard" in init_tensors else np.empty(0, dtype=np.uint32)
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
            for _ in range(h_steps):
                step_counter += 1
                if batch_sampler is not None:
                    inp, tgt = batch_sampler(worker_id, spec.batch, spec.seq_len, rng)
                else:
                    inp, tgt = sample_batch_from_stream(
                        shard, spec.batch, spec.seq_len, rng
                    )
                ex.set_compiled_tokens(compiled, inp, tgt)
                if spec.warmup_steps > 0:
                    ex.set_compiled_lr(
                        compiled, inv_sqrt_lr(step_counter, spec.lr, spec.warmup_steps)
                    )
                if spec.dropout > 0.0:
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

        return dict(
            device=ex.device_name,
            backend=ex.backend,
            local_steps=local_steps,
            total_steps=total_steps,
            total_tokens=total_steps * spec.batch * spec.seq_len,
            gpu_seconds=round(total_gpu_s, 3),
            net_seconds=round(total_net_s, 3),
            tx_mb=round(total_tx / (1024 * 1024), 2),
            rx_mb=round(total_rx / (1024 * 1024), 2),
        )
    finally:
        ex.close()


def run_coordinator(
    *,
    tier: str = "tiny",
    num_workers: int,
    rounds: int,
    train_tokens: np.ndarray | None = None,
    val_tokens: np.ndarray | None = None,
    bind_host: str = "0.0.0.0",
    port: int = 0,
    outer_lr: float = 0.7,
    outer_momentum: float = 0.9,
    seed: int = 2026,
    wire_dtype: str = "f32le",
    spec: TransformerTierSpec | None = None,
    val_batches: list[tuple[np.ndarray, np.ndarray]] | None = None,
    checkpoint_dir: Path | None = None,
    resume_from: Path | None = None,
    eval_interval: int = 0,
    timeout: float = 3600.0,
    on_listen=None,
) -> dict:
    """Coordinate a live LAN DiLoCo Transformer session over fresh-socket YGT1 TCP."""
    import sys

    spec = spec or TIERS[tier]
    plan, weights, moments = build_transformer_step_plan(spec, seed=seed)
    param_count = sum(a.size for a in weights.values())
    outer_vel = {k: np.zeros_like(v, dtype=np.float32) for k, v in weights.items()}
    start_round = 1
    start_steps = 0
    if resume_from is not None and Path(resume_from).is_file():
        weights, outer_vel, ckpt_meta = load_checkpoint(Path(resume_from))
        start_round = ckpt_meta["round_num"] + 1
        start_steps = ckpt_meta["total_steps"]

    if val_batches is None:
        assert val_tokens is not None
        val_rng = np.random.default_rng(seed + 999)
        val_batches = [
            sample_batch_from_stream(val_tokens, spec.batch, spec.seq_len, val_rng)
            for _ in range(4)
        ]

    # Build a clean eval plan with label_smoothing=0.0 so reported val loss is true NLL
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
    )
    eval_plan, _, _ = build_transformer_step_plan(eval_spec, seed=seed)
    eval_ex = MetalTrainingExecutor(mixed_precision=True)
    eval_compiled = eval_ex.compile_step_schedule(eval_plan, weights, moments)

    def eval_val_loss(w: dict[str, np.ndarray]) -> float:
        eval_ex.load_compiled_weights(eval_compiled, w)
        losses = [eval_ex.eval_compiled_loss(eval_compiled, x, y) for x, y in val_batches]
        return float(np.mean(losses))

    init_val_loss = eval_val_loss(weights)
    best_val_loss = [init_val_loss]

    lock = threading.Lock()
    cond = threading.Condition(lock)
    workers_meta: list[dict] = []
    shard_len = (len(train_tokens) // num_workers) if train_tokens is not None else 0
    end_round = start_round + rounds - 1
    current_round = start_round
    round_deltas: dict[int, tuple[dict, dict[str, np.ndarray]]] = {}
    round_start_t = [0.0]
    train_start_t = [0.0]
    done_workers = set()
    round_logs: list[dict] = []
    stats = dict(total_tokens=0, total_steps=start_steps, total_sync_s=0.0, total_bytes=0)
    finished = threading.Event()

    def handle_conn(conn: socket.socket):
        nonlocal current_round
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(60.0)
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
                    if len(workers_meta) == num_workers:
                        now = time.perf_counter()
                        train_start_t[0] = now
                        round_start_t[0] = now
                        cond.notify_all()
                init_payload = (
                    {"shard": shard.astype(np.float32).reshape(1, -1)}
                    if shard is not None
                    else {}
                )
                tx_b = send_chunked_msg(
                    conn,
                    dict(
                        type="init",
                        worker_id=wid,
                        worker_seed=seed + 100 * (wid + 1),
                        start_round=start_round,
                        start_step=start_steps // max(1, num_workers),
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
                            stats["total_tokens"] += sum_steps * spec.batch * spec.seq_len
                            for k in weights:
                                avg_delta = np.zeros_like(weights[k], dtype=np.float32)
                                for i, sc in enumerate(step_counts):
                                    avg_delta += (sc / sum_steps) * round_deltas[i][1][k]
                                outer_vel[k] = outer_momentum * outer_vel[k] + avg_delta
                                weights[k] = (
                                    weights[k]
                                    - outer_lr * (outer_momentum * outer_vel[k] + avg_delta)
                                ).astype(np.float32)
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
                                tokens=sum_steps * spec.batch * spec.seq_len,
                                wall_s=round(round_wall, 3),
                                max_gpu_s=round(max_gpu_s, 3),
                                sync_s=round(sync_s, 3),
                                mean_train_loss=round(mean_loss, 4),
                            )
                            if val_now is not None:
                                rec["val_nll"] = round(val_now, 4)
                            round_logs.append(rec)
                            val_str = f" val_nll={val_now:.4f}" if val_now is not None else ""
                            print(
                                f"[diloco {spec.name} {num_workers}w] round {current_round}/{end_round}: "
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
        flops_total = 6.0 * param_count * stats["total_tokens"]
        return dict(
            tier=spec.name,
            params_m=round(param_count / 1e6, 2),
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
            total_tokens=stats["total_tokens"],
            train_wall_s=round(train_wall_s, 3),
            sync_overhead_pct=round(100.0 * stats["total_sync_s"] / max(1e-6, train_wall_s), 1),
            tokens_per_sec=round(stats["total_tokens"] / max(1e-6, train_wall_s), 1),
            useful_gflops=round((flops_total / max(1e-6, train_wall_s)) / 1e9, 1),
            network_mb=round(stats["total_bytes"] / (1024 * 1024), 1),
            val_loss_start=round(init_val_loss, 4),
            val_loss_end=round(final_val_loss, 4),
            round_logs=round_logs,
        )
    finally:
        finished.set()
        srv.close()
        acc_thread.join(2.0)
        eval_ex.close()
