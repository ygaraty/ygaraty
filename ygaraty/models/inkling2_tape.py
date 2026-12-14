"""Direct-GGUF and session StageImageV2 compiler for Inkling-2 (`inkling2_loop`)
running on Native Metal and Native Vulkan Tape contributors.

Follows `inkling2_gguf.py` (DO-95) operation-by-operation:
  - 24 physical layers, 48 visits (layers 0..5 once, 6..17 three times with rank-64
    loop controllers, 18..23 once).
  - Block attention residuals (`ink_mix`) over saved block streams + current stream.
  - Causal 4-tap depthwise convolutions (`ink_conv_step`) on K, V, and branch outputs
    (with input-dependent per-head taps on full-attention layers).
  - NoPE attention with L2-clipped Q/K/R, weightless V RMSNorm, learned relative-distance
    bias minus per-head sink, zero sink softmax logit, and FP16 KV cache.
  - Sparse MoE: sigmoid router + bias selection, top-K renormalized * expert_scale,
    fused gate/up (`IQ4_NL` or `Q8_0`) with SiTU activation, and down projection.
  - Final logit softcapping (`cap * tanh(logits / cap)`) with padded-vocab masking.
"""

from __future__ import annotations

import copy
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ygaraty.compiler.kernel_registry import DENSE_GEMV, link_stage_image
from ygaraty.compiler.stage_ir import StageImageV2Builder, _ceildiv


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def inspect_inkling2_gguf(
    path: str | Path, *, context: int = 4096
) -> dict[str, Any]:
    """Read raw Inkling-2 GGUF headers directly into a StageImageV2 manifest."""
    from ygaraty.backends.webgpu.checkpoints import gguf_remote, inkling2_gguf

    p = Path(path).expanduser().resolve()
    expected = [p.with_name(n) for n in gguf_remote.split_names(p.name)]
    paths = expected if all(cand.is_file() for cand in expected) else [p]
    header = gguf_remote.read_split_headers(paths)
    c = inkling2_gguf.config_from_header(header)

    tensors = {
        name: {
            "shard": int(t.shard),
            "offset": int(t.offset),
            "nbytes": int(t.nbytes),
            "row_bytes": int(t.row_bytes),
            "shape": list(t.shape),
            "kind": str(t.kind),
        }
        for name, t in header.tensors.items()
    }
    cfg = {
        "family": "inkling2",
        "layers": c.layers,
        "hidden": c.hidden,
        "heads": c.heads,
        "kv_heads": c.kv_heads,
        "head_dim": c.head_dim,
        "vocab": c.vocab,
        "vocab_unpadded": c.vocab_unpadded,
        "experts": c.experts,
        "top_k": c.top_k,
        "expert_ffn": c.expert_ffn,
        "expert_scale": c.expert_scale,
        "eps": c.eps,
        "window": c.window,
        "sliding": list(c.sliding),
        "conv": c.conv,
        "res_block": c.res_block,
        "rel_dim": c.rel_dim,
        "rel_extent": c.rel_extent,
        "qk_clip": c.qk_clip,
        "rel_clip": c.rel_clip,
        "log_floor": c.log_floor,
        "log_alpha": c.log_alpha,
        "situ_beta": c.situ_beta,
        "situ_linear_beta": c.situ_linear_beta,
        "logit_cap": c.logit_cap,
        "loop_start": c.loop_start,
        "loop_end": c.loop_end,
        "passes": c.passes,
        "gate_rank": c.gate_rank,
        "context": int(context),
    }
    return {"paths": [str(item) for item in paths], "config": cfg, "tensors": tensors}


def _boundary_streams(first: int, res_block: int) -> int:
    """Number of stream vectors crossing the stage boundary before physical layer `first`."""
    if first <= 0:
        return 1
    return (first + res_block - 1) // res_block + 1


def lower_inkling2_to_stage_ir(
    manifest: Mapping[str, Any],
    *,
    first: int = 0,
    last: int | None = None,
    context: int | None = None,
    admission: Mapping[str, Any] | None = None,
    sections: Mapping[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Lower an Inkling-2 stage slice [first, last) directly to portable StageImageV2."""
    cfg = manifest["config"]
    tensors = manifest["tensors"]
    paths = manifest.get("paths") or []
    num_layers = int(cfg["layers"])
    last = num_layers if last is None else int(last)
    if not 0 <= first < last <= num_layers:
        raise ValueError(f"Invalid layer range [{first}, {last}) for {num_layers} layers")

    ctx = int(context if context is not None else cfg.get("context", 4096))
    hidden = int(cfg["hidden"])
    heads = int(cfg["heads"])
    kv_heads = int(cfg["kv_heads"])
    head_dim = int(cfg["head_dim"])
    vocab = int(cfg["vocab"])
    vocab_unpadded = int(cfg.get("vocab_unpadded", vocab))
    experts = int(cfg["experts"])
    top_k = int(cfg["top_k"])
    expert_ffn = int(cfg["expert_ffn"])
    expert_scale = float(cfg.get("expert_scale", 8.0))
    eps = float(cfg.get("eps", 1e-6))
    norm_eps = 1e-6
    window = int(cfg["window"])
    sliding = [bool(v) for v in cfg["sliding"]]
    conv_k = int(cfg["conv"])
    res_block = int(cfg["res_block"])
    rel_dim = int(cfg["rel_dim"])
    rel_extent = int(cfg["rel_extent"])
    qk_clip = float(cfg["qk_clip"])
    rel_clip = float(cfg["rel_clip"])
    log_floor = int(cfg["log_floor"])
    log_alpha = float(cfg["log_alpha"])
    situ_beta = float(cfg["situ_beta"])
    situ_linear_beta = float(cfg["situ_linear_beta"])
    logit_cap = float(cfg.get("logit_cap", 30.0))
    loop_start = int(cfg["loop_start"])
    loop_end = int(cfg["loop_end"])
    passes = int(cfg["passes"])
    gate_rank = int(cfg["gate_rank"])

    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    r_dim = heads * rel_dim

    in_hc = _boundary_streams(first, res_block) if first > 0 else 1
    out_hc = _boundary_streams(last, res_block) if last < num_layers else 1
    wire_hc = max(in_hc, out_hc)

    builder = StageImageV2Builder(
        manifest,
        target="portable-ir-v2",
        layers=[first, last],
        capacity=ctx,
        vocab=vocab,
    )

    def _weight(buf_name: str, tensor_name: str) -> str:
        if buf_name in builder.names:
            return buf_name
        meta = tensors[tensor_name]
        shard = int(meta.get("shard", 0))
        shard_path = paths[shard] if shard < len(paths) else (paths[0] if paths else "session")
        builder.gguf_buffer(
            buf_name,
            shard=shard,
            path=shard_path,
            tensor=tensor_name,
            offset=int(meta.get("offset", 0)),
            length=int(meta["nbytes"]),
            quant=str(meta.get("kind", "F32")),
        )
        return buf_name

    # Shared scratch buffers (sized for max_batch=128 on full single-worker stages)
    max_stream_slots = 16
    max_batch = 128 if (first == 0 and last == num_layers) else 1
    builder.buffer("ids", 512 * 4)
    builder.buffer("x", hidden * wire_hc * 4)
    builder.buffer("streams", max_stream_slots * max_batch * hidden * 4)
    builder.buffer("mix_buf", 4 * max_batch * hidden * 4)
    builder.buffer("msg_buf", 4 * max_batch * hidden * 4)
    builder.buffer("ctl_buf", 3 * max_batch * hidden * 4)
    builder.buffer("ctl_gate", max(3 * max_batch * gate_rank, 48) * 4)
    builder.buffer("xin_buf", 3 * max_batch * hidden * 4)
    builder.buffer("q_buf", max_batch * q_dim * 4)
    builder.buffer("k_raw", max_batch * kv_dim * 4)
    builder.buffer("v_raw", max_batch * kv_dim * 4)
    builder.buffer("k_buf", max_batch * kv_dim * 4)
    builder.buffer("v_buf", max_batch * kv_dim * 4)
    builder.buffer("r_buf", max_batch * r_dim * 4)
    builder.buffer("dyn_k", max_batch * kv_heads * conv_k * 4)
    builder.buffer("dyn_v", max_batch * kv_heads * conv_k * 4)
    builder.buffer("sinks_buf", max_batch * heads * 4)
    builder.buffer("rel_table", heads * (rel_extent + 1) * 4)
    tile = 128
    tiles = _ceildiv(ctx, tile)
    builder.buffer("attn_partials", heads * tiles * (head_dim + 4) * 4)
    builder.buffer("attn_o", max_batch * q_dim * 4)
    builder.buffer("gate_buf", max_batch * q_dim * 4)
    builder.buffer("a_raw", max_batch * hidden * 4)
    builder.buffer("a_out", hidden * 4)
    builder.buffer("ffn_in", max_batch * hidden * 4)
    builder.buffer("top_ids", max_batch * top_k * 4)
    builder.buffer("top_weights", max_batch * top_k * 4)
    builder.buffer("moe_mid", max_batch * top_k * expert_ffn * 4)
    builder.buffer("moe_down", max_batch * top_k * hidden * 4)
    builder.buffer("mlp_raw", hidden * 4)
    builder.buffer("mlp_out", hidden * 4)
    builder.buffer("dummy_f32", 16 * 4)

    builder.buffer("token", 4)
    if last == num_layers:
        builder.buffer("h_final", hidden * 4)
        builder.data["logits"] = builder.buffer("logits", vocab * 4)
    builder.data["ids"] = builder.names["ids"]
    builder.data["x"] = builder.names["x"]
    builder.data["token"] = builder.names["token"]
    if admission:
        from ygaraty.backends.native.tape_stage import add_admission
        add_admission(builder, admission)

    decode_program: list[dict[str, Any]] = []
    builder.begin_batch(decode_program)

    def _dense_gemv(tensor_name: str, src_buf: str, src_off_elems: int, dst_buf: str):
        meta = tensors[tensor_name]
        kind = meta["kind"]
        rows, cols = meta["shape"]
        row_bytes = int(meta["nbytes"]) // rows
        w = _weight(f"w_{tensor_name}", tensor_name)
        slices = {src_buf: (src_off_elems * 4, cols * 4)} if src_off_elems else None
        if kind == "Q8_0":
            builder.emit_dispatch(
                "ink_dense_gemv_q8_0",
                [w, src_buf, dst_buf],
                (_ceildiv(rows, 8), 1, 1),
                slices=slices,
                push=[rows, cols, row_bytes, 1, 0, 0, 0, 0],
            )
            return
        if kind not in DENSE_GEMV:
            raise ValueError(f"{tensor_name}: unsupported dense format {kind}")
        builder.emit_dispatch(
            DENSE_GEMV[kind],
            [w, src_buf, dst_buf],
            (_ceildiv(rows, 4), 1, 1),
            slices=slices,
            push=[rows, cols, row_bytes, 1, 0, 0, 0, 0],
        )

    def _proj3_or_gemv(
        t0: str, off0: int, dst0: str,
        t1: str, off1: int, dst1: str,
        t2: str, off2: int, dst2: str,
        src_buf: str,
    ):
        m0, m1, m2 = tensors[t0], tensors[t1], tensors[t2]
        r0, c0 = m0["shape"]
        r1, c1 = m1["shape"]
        r2, c2 = m2["shape"]
        if (
            m0["kind"] == m1["kind"] == m2["kind"] == "Q8_0"
            and c0 == c1 == c2
            and (r0 & 1) == 0 and (r1 & 1) == 0
        ):
            row_bytes = int(m0["nbytes"]) // r0
            w0 = _weight(f"w_{t0}", t0)
            w1 = _weight(f"w_{t1}", t1)
            w2 = _weight(f"w_{t2}", t2)
            builder.emit_dispatch(
                "ink_proj3_q8_0",
                [w0, w1, w2, src_buf, dst0, dst1, dst2],
                (_ceildiv(r0 + r1 + r2, 8), 1, 1),
                push=[c0, row_bytes, r0, r1, r2, off0, off1, off2],
            )
            return
        _dense_gemv(t0, src_buf, off0, dst0)
        _dense_gemv(t1, src_buf, off1, dst1)
        _dense_gemv(t2, src_buf, off2, dst2)

    def _emit_mix(slot_list: list[int], query_tensor: str, n_queries: int, dst_buf: str):
        if len(slot_list) > 8:
            raise ValueError(f"ink_mix supports at most 8 slots, got {len(slot_list)}")
        wq = _weight(f"w_{query_tensor}", query_tensor)
        padded = slot_list + [0] * (8 - len(slot_list))
        builder.emit_dispatch(
            "ink_mix",
            ["streams", wq, dst_buf],
            (1, 1, 1),
            push=[hidden, len(slot_list), n_queries, _f32_bits(norm_eps), *padded],
        )

    def _emit_mix_norm(slot_list: list[int], query_tensor: str, norm_tensor: str, dst_buf: str, dst_off: int):
        if len(slot_list) > 8:
            raise ValueError(f"ink_mix_norm supports at most 8 slots, got {len(slot_list)}")
        wq = _weight(f"w_{query_tensor}", query_tensor)
        wn = _weight(f"w_{norm_tensor}", norm_tensor)
        padded = slot_list + [0] * (8 - len(slot_list))
        builder.emit_dispatch(
            "ink_mix_norm",
            ["streams", wq, wn, dst_buf],
            (1, 1, 1),
            push=[hidden, len(slot_list), dst_off, _f32_bits(eps), *padded],
        )

    def _emit_ctrl(il: int, which: str, x_buf: str, x_off: int, m_off: int, out_buf: str, out_off: int):
        base = f"blk.{il}.loop_{which}_ctrl_"
        wd = _weight(f"w_{base}down", base + "down.weight")
        wg = _weight(f"w_{base}gain", base + "gain.weight")
        wf = _weight(f"w_{base}forget", base + "forget.weight")
        push = [hidden, gate_rank, x_off, m_off, out_off, _f32_bits(norm_eps), 0, 0]
        builder.emit_dispatch("ink_ctrl_down", [x_buf, "msg_buf", wd, "ctl_gate"], (gate_rank, 1, 1), push=push)
        builder.emit_dispatch("ink_ctrl_mix", [x_buf, "msg_buf", wg, wf, "ctl_gate", out_buf],
                              (_ceildiv(hidden, 128), 1, 1), push=push)

    def _emit_ctrl3(il: int, x_buf: str, x_offs: list[int], out_buf: str):
        wds, wgs, wfs = [], [], []
        for which in ("q", "k", "v"):
            base = f"blk.{il}.loop_{which}_ctrl_"
            wds.append(_weight(f"w_{base}down", base + "down.weight"))
            wgs.append(_weight(f"w_{base}gain", base + "gain.weight"))
            wfs.append(_weight(f"w_{base}forget", base + "forget.weight"))
        push = [hidden, gate_rank, x_offs[0], x_offs[1], x_offs[2], _f32_bits(norm_eps), 0, 0]
        builder.emit_dispatch("ink_ctrl_down3", [x_buf, "msg_buf", *wds, "ctl_gate"], (gate_rank, 3, 1), push=push)
        builder.emit_dispatch(
            "ink_ctrl_mix3",
            [x_buf, "msg_buf", wgs[0], wfs[0], wgs[1], wfs[1], wgs[2], wfs[2], "ctl_gate", out_buf],
            (_ceildiv(hidden, 128), 3, 1),
            push=push,
        )

    def _emit_norm(src_buf: str, src_off: int, weight_tensor: str, dst_buf: str, dst_off: int):
        wn = _weight(f"w_{weight_tensor}", weight_tensor)
        builder.emit_dispatch(
            "ink_rms_norm",
            [src_buf, wn, dst_buf],
            (1, 1, 1),
            push=[hidden, src_off, dst_off, _f32_bits(eps)],
        )

    def _emit_norm3(src_buf: str, src_offs: list[int], w_tensors: list[str], dst_buf: str):
        wns = [_weight(f"w_{t}", t) for t in w_tensors]
        builder.emit_dispatch(
            "ink_rms_norm3",
            [src_buf, *wns, dst_buf],
            (3, 1, 1),
            push=[hidden, src_offs[0], src_offs[1], src_offs[2], _f32_bits(eps), 0, 0, 0],
        )

    def _emit_kv_conv(visit: int, wk_tensor: str, wv_tensor: str, has_dyn: bool):
        hist_name = f"conv_hist_{visit}_kv"
        builder.buffer(hist_name, 2 * max(conv_k - 1, 1) * kv_dim * 4)
        builder.mark_reset(hist_name)
        wk = _weight(f"w_{wk_tensor}", wk_tensor)
        wv = _weight(f"w_{wv_tensor}", wv_tensor)
        dk = "dyn_k" if has_dyn else "dummy_f32"
        dv = "dyn_v" if has_dyn else "dummy_f32"
        builder.emit_dispatch(
            "ink_kv_conv_step",
            ["k_raw", "v_raw", wk, wv, dk, dv, hist_name, "k_buf", "v_buf"],
            (_ceildiv(kv_dim, 128), 2, 1),
            push=[kv_dim, conv_k, kv_heads if has_dyn else 1, 1 if has_dyn else 0, 0, 0, 0, 0],
        )

    def _emit_post_conv_stream(visit: int, tag: str, x_buf: str, w_tensor: str, dst_slot: int, src_slot: int, mode: int):
        hist_name = f"conv_hist_{visit}_{tag}"
        builder.buffer(hist_name, max(conv_k - 1, 1) * hidden * 4)
        builder.mark_reset(hist_name)
        wc = _weight(f"w_{w_tensor}", w_tensor)
        builder.emit_dispatch(
            "ink_post_conv_stream",
            [x_buf, wc, hist_name, "streams"],
            (_ceildiv(hidden, 128), 1, 1),
            push=[hidden, conv_k, dst_slot, src_slot, mode, 0, 0, 0],
        )

    def _emit_stream_op(dst_slot: int, src_slot: int, mode: int, rhs_buf: str = "dummy_f32"):
        builder.emit_dispatch(
            "ink_stream_op",
            ["streams", rhs_buf],
            (_ceildiv(hidden, 128), 1, 1),
            push=[hidden, dst_slot, src_slot, mode],
        )

    # Track stream slot allocation statically across visits
    next_slot = 0

    def _alloc_slot() -> int:
        nonlocal next_slot
        s = next_slot
        next_slot += 1
        if next_slot > max_stream_slots:
            raise ValueError(f"Exceeded max stream slots ({max_stream_slots})")
        return s

    if first == 0:
        cur = _alloc_slot()
        blocks: list[int] = []
        w_emb = _weight("w_token_embd", "token_embd.weight")
        w_enorm = _weight("w_token_embd_norm", "token_embd_norm.weight")
        emb_meta = tensors["token_embd.weight"]
        if emb_meta["kind"] != "Q8_0":
            raise ValueError(f"Inkling-2 native Tape requires Q8_0 embeddings, got {emb_meta['kind']}")
        builder.emit_dispatch(
            "ink_embed_q8_0",
            ["ids", w_emb, w_enorm, "streams"],
            (1, 1, 1),
            push=[hidden, int(emb_meta["nbytes"]) // vocab, _f32_bits(eps), 0],
        )
    else:
        # Unpack incoming boundary streams from `x` into `streams[0..in_hc-1]`
        blocks = [_alloc_slot() for _ in range(in_hc - 1)]
        cur = _alloc_slot()
        for idx_s, s in enumerate([*blocks, cur]):
            builder.emit_dispatch(
                "ink_stream_op",
                ["streams", "x"],
                (_ceildiv(hidden, 128), 1, 1),
                slices={"x": (idx_s * hidden * 4, hidden * 4)},
                push=[hidden, s, 0, 0],
            )

    visit_idx = 0

    def _emit_visit(il: int, p_idx: int, has_msg: bool):
        nonlocal cur, visit_idx
        v = visit_idx
        visit_idx += 1
        is_sliding = sliding[il]
        pref = f"blk.{il}."
        inp = cur

        # 1-3. Attention residual mix + optional loop controllers + pre-attention RMSNorm
        has_attn_res = (pref + "attn_res_query.weight") in tensors
        if has_attn_res and is_sliding and not has_msg:
            _emit_mix_norm([*blocks, cur], pref + "attn_res_query.weight", pref + "attn_norm.weight", "xin_buf", 0)
            off_q = off_k = off_v = 0
        else:
            if has_attn_res:
                q_cnt = 1 if is_sliding else 3
                _emit_mix([*blocks, cur], pref + "attn_res_query.weight", q_cnt, "mix_buf")
                src_buf = "mix_buf"
                src_offs = [0, 0, 0] if is_sliding else [0, hidden, 2 * hidden]
            else:
                src_buf = "streams"
                src_offs = [cur * hidden] * 3

            if has_msg:
                _emit_ctrl3(il, src_buf, src_offs, "ctl_buf")
                src_buf = "ctl_buf"
                src_offs = [0, hidden, 2 * hidden]

            distinct = 1 if (is_sliding and not has_msg) else 3
            if distinct == 1:
                _emit_norm(src_buf, src_offs[0], pref + "attn_norm.weight", "xin_buf", 0)
            else:
                norm_ts = [
                    pref + ("attn_norm.weight" if is_sliding else f"attn_{'qkv'[j]}_inp_norm.weight")
                    for j in range(3)
                ]
                _emit_norm3(src_buf, src_offs, norm_ts, "xin_buf")
            off_q = 0
            off_k = 0 if distinct == 1 else hidden
            off_v = 0 if distinct == 1 else 2 * hidden

        # 4. Q, K, V, R, Sinks, Gate projections (+ dynamic conv taps on full layers)
        _proj3_or_gemv(
            pref + "attn_q.weight", off_q, "q_buf",
            pref + "attn_rel.weight", off_q, "r_buf",
            pref + "attn_gate.weight", off_q, "gate_buf",
            "xin_buf",
        )
        _proj3_or_gemv(
            pref + "attn_k.weight", off_k, "k_raw",
            pref + "attn_v.weight", off_v, "v_raw",
            pref + "attn_sink_proj.weight", off_q, "sinks_buf",
            "xin_buf",
        )
        if not is_sliding:
            _dense_gemv(pref + "attn_k_conv_proj.weight", "xin_buf", off_k, "dyn_k")
            _dense_gemv(pref + "attn_v_conv_proj.weight", "xin_buf", off_v, "dyn_v")

        # 5. Fused causal 4-tap depthwise conv on K and V
        _emit_kv_conv(v, pref + "attn_k_conv.weight", pref + "attn_v_conv.weight", not is_sliding)

        # 6. Q/K/R L2 clip + log_scale + V RMSNorm + FP16 KV write
        kv_name = f"kv_f16_v{v}"
        builder.buffer(kv_name, ctx * kv_dim * 2 * 2)
        builder.mark_reset(kv_name)
        wq_clip = _weight(f"w_{pref}attn_q_clip", pref + "attn_q_clip.weight")
        wr_clip = _weight(f"w_{pref}attn_rel_clip", pref + "attn_rel_clip.weight")
        builder.emit_dispatch(
            "ink_qkv_prep",
            ["q_buf", "k_buf", "v_buf", "r_buf", wq_clip, wr_clip, kv_name],
            (heads + 2 * kv_heads + heads, 1, 1),
            push=[
                heads, kv_heads, head_dim, rel_dim,
                0, ctx, 1 if is_sliding else 0, log_floor,
                _f32_bits(qk_clip), _f32_bits(rel_clip), _f32_bits(log_alpha), _f32_bits(eps),
            ],
            push_patches=[(4, "position")],
        )

        # 7. Relative distance bias table + tiled GQA attention + output gate
        w_rbias = _weight(f"w_{pref}attn_rel_bias", pref + "attn_rel_bias.weight")
        builder.emit_dispatch(
            "ink_rel_table",
            ["r_buf", w_rbias, "sinks_buf", "rel_table"],
            (_ceildiv(rel_extent + 1, 128), heads, 1),
            push=[heads, rel_dim, rel_extent, 0],
        )
        attn_push = [heads, kv_heads, head_dim, 0, window if is_sliding else 0, rel_extent, ctx, tile]
        builder.emit_dispatch(
            "ink_attention_tile",
            ["q_buf", kv_name, "rel_table", "attn_partials"],
            (tiles, heads, 1),
            push=attn_push,
            push_patches=[(3, "position")],
        )
        builder.emit_dispatch(
            "ink_attention_merge",
            ["attn_partials", "gate_buf", "attn_o"],
            (heads, 1, 1),
            push=attn_push,
            push_patches=[(3, "position")],
        )

        # 8. Attention output projection + fused post-conv & block stream update
        _dense_gemv(pref + "attn_output.weight", "attn_o", 0, "a_raw")
        if il % res_block == 0:
            blocks.append(inp)
            cur = _alloc_slot()
            _emit_post_conv_stream(v, "a", "a_raw", pref + "attn_post_conv.weight", cur, 0, 0)
        else:
            _emit_post_conv_stream(v, "a", "a_raw", pref + "attn_post_conv.weight", cur, inp, 2)

        # 9. FFN residual mix + optional loop controller + RMSNorm
        if has_msg:
            _emit_mix([*blocks, cur], pref + "ffn_res_query.weight", 1, "mix_buf")
            _emit_ctrl(il, "ffn", "mix_buf", 0, 3 * hidden, "ctl_buf", 0)
            _emit_norm("ctl_buf", 0, pref + "ffn_norm.weight", "ffn_in", 0)
        else:
            _emit_mix_norm([*blocks, cur], pref + "ffn_res_query.weight", pref + "ffn_norm.weight", "ffn_in", 0)

        # 10. Sparse MoE: router + gate/up SiTU + down + post-conv + residual add
        w_router = _weight(f"w_{pref}ffn_gate_inp", pref + "ffn_gate_inp.weight")
        has_bias = (pref + "exp_probs_b.bias") in tensors
        w_bias = _weight(f"w_{pref}exp_probs_b", pref + "exp_probs_b.bias") if has_bias else "dummy_f32"
        builder.emit_dispatch(
            "ink_router_topk",
            ["ffn_in", w_router, w_bias, "top_ids", "top_weights"],
            (1, 1, 1),
            push=[hidden, experts, top_k, 1 if has_bias else 0, _f32_bits(expert_scale), 0, 0, 0],
        )

        gu_name = pref + "ffn_gate_up_exps.weight"
        dn_name = pref + "ffn_down_exps.weight"
        gu_meta = tensors[gu_name]
        dn_meta = tensors[dn_name]
        fgu_k = {"IQ4_NL": "ink_fgu_iq4nl", "Q8_0": "ink_fgu_q8_0"}.get(gu_meta["kind"])
        dn_k = {"IQ4_NL": "ink_down_iq4nl", "Q8_0": "ink_down_q8_0"}.get(dn_meta["kind"])
        if fgu_k is None or dn_k is None:
            raise ValueError(f"Unsupported Inkling-2 expert formats: {gu_meta['kind']}, {dn_meta['kind']}")
        w_gu = _weight(f"w_{gu_name}", gu_name)
        w_dn = _weight(f"w_{dn_name}", dn_name)
        gu_exp = int(gu_meta["nbytes"]) // experts
        dn_exp = int(dn_meta["nbytes"]) // experts
        builder.emit_dispatch(
            fgu_k,
            [w_gu, "ffn_in", "top_ids", "moe_mid"],
            (_ceildiv(expert_ffn, 8), top_k, 1),
            push=[
                hidden, expert_ffn, top_k, gu_exp // (2 * expert_ffn),
                gu_exp, _f32_bits(situ_beta), _f32_bits(situ_linear_beta), 0,
            ],
        )
        builder.emit_dispatch(
            dn_k,
            [w_dn, "moe_mid", "top_ids", "top_weights", "moe_down"],
            (_ceildiv(hidden, 8), top_k, 1),
            push=[
                hidden, expert_ffn, top_k, dn_exp // hidden,
                dn_exp, 0, 0, 0,
            ],
        )
        hist_f = f"conv_hist_{v}_f"
        builder.buffer(hist_f, max(conv_k - 1, 1) * hidden * 4)
        builder.mark_reset(hist_f)
        wf_post = _weight(f"w_{pref}ffn_post_conv.weight", pref + "ffn_post_conv.weight")
        builder.emit_dispatch(
            "ink_moe_reduce_conv_stream_b",
            ["moe_down", wf_post, hist_f, "streams"],
            (_ceildiv(hidden, 128), 1, 1),
            push=[hidden, conv_k, cur, cur, top_k, 1, 0, 0],
        )

    # Execute visits in [first, last)
    # Prelude layers [first, min(last, loop_start))
    for il in range(first, min(last, loop_start)):
        _emit_visit(il, 0, False)

    # Looped core [loop_start, loop_end) (must reside completely inside one stage)
    if first <= loop_start and loop_end <= last:
        prelude_slot = _alloc_slot()
        _emit_stream_op(prelude_slot, cur, 1)
        prelude_blocks = list(blocks)
        bank: list[int] = []
        bank_out = -1
        for p_idx in range(passes):
            if p_idx > 0:
                bank = blocks[len(prelude_blocks) + 1:]
                bank_out = cur
                # Reuse a fresh slot for cur (or recycle slots cleanly)
                cur = _alloc_slot()
                _emit_stream_op(cur, prelude_slot, 1)
                blocks = list(prelude_blocks)
            for il in range(loop_start, loop_end):
                if p_idx > 0:
                    _emit_mix([*bank, bank_out], f"blk.{il}.loop_msg_query.weight", 4, "msg_buf")
                _emit_visit(il, p_idx, p_idx > 0)

    # Post-loop layers [max(first, loop_end), last)
    for il in range(max(first, loop_end), last):
        _emit_visit(il, 0, False)

    if first == 0 and last == num_layers:
        builder.data["prefillSingle"] = copy.deepcopy(decode_program)

    if last == num_layers:
        _emit_mix_norm([*blocks, cur], "output_res_query.weight", "output_norm.weight", "h_final", 0)
        _dense_gemv("output.weight", "h_final", 0, "logits")
        builder.emit_dispatch(
            "ink_softcap",
            ["logits"],
            (_ceildiv(vocab, 128), 1, 1),
            push=[vocab, vocab_unpadded, _f32_bits(logit_cap), 0],
        )
        builder.emit_sample("logits", "token", vocab=vocab, mode="top_k_top_p")
    else:
        # Pack boundary streams [*blocks, cur] into wire buffer `x`
        for idx_s, s in enumerate([*blocks, cur]):
            builder.emit_dispatch(
                "ink_stream_op",
                ["x", "streams"],
                (_ceildiv(hidden, 128), 1, 1),
                slices={"streams": (s * hidden * 4, hidden * 4)},
                push=[hidden, idx_s, 0, 0],
            )

    builder.data["programs"].append(decode_program)

    if first == 0 and last == num_layers:
        def _build_batched_prefill_program(T: int) -> list[dict[str, Any]]:
            prog: list[dict[str, Any]] = []
            builder.begin_batch(prog)

            def _b_gemm(tensor_name: str, src_buf: str, src_off_elems: int, dst_buf: str):
                meta = tensors[tensor_name]
                kind = meta["kind"]
                rows, cols = meta["shape"]
                row_bytes = int(meta["nbytes"]) // rows
                w = _weight(f"w_{tensor_name}", tensor_name)
                if kind == "Q8_0":
                    if T >= 32 and (T % 32) == 0 and (rows % 32) == 0:
                        builder.emit_dispatch(
                            "ink_gemm_q8_0_t32",
                            [w, src_buf, dst_buf],
                            (rows // 32, T // 32, 1),
                            push=[rows, cols, row_bytes, T, src_off_elems, 0, 0, 0],
                        )
                    else:
                        builder.emit_dispatch(
                            "ink_gemm_q8_0",
                            [w, src_buf, dst_buf],
                            (_ceildiv(rows, 4), _ceildiv(T, 8), 1),
                            push=[rows, cols, row_bytes, T, src_off_elems, 0, 0, 0],
                        )
                    return
                if kind not in DENSE_GEMV:
                    raise ValueError(f"{tensor_name}: unsupported dense format {kind}")
                slices = {src_buf: (src_off_elems * 4, T * cols * 4)} if src_off_elems else None
                builder.emit_dispatch(
                    DENSE_GEMV[kind],
                    [w, src_buf, dst_buf],
                    (_ceildiv(rows, 4), T, 1),
                    slices=slices,
                    push=[rows, cols, row_bytes, T, 0, 0, 0, 0],
                )

            def _b_mix(slot_list: list[int], query_tensor: str, n_queries: int, dst_buf: str):
                wq = _weight(f"w_{query_tensor}", query_tensor)
                padded = slot_list + [0] * (8 - len(slot_list))
                meta_w = len(slot_list) | (n_queries << 8) | (T << 16)
                builder.emit_dispatch(
                    "ink_mix_b",
                    ["streams", wq, dst_buf],
                    (T, 1, 1),
                    push=[hidden, meta_w, 0, _f32_bits(norm_eps), *padded],
                )

            def _b_mix_norm(slot_list: list[int], query_tensor: str, norm_tensor: str, dst_buf: str, dst_off: int):
                wq = _weight(f"w_{query_tensor}", query_tensor)
                wn = _weight(f"w_{norm_tensor}", norm_tensor)
                padded = slot_list + [0] * (8 - len(slot_list))
                meta_w = len(slot_list) | (1 << 8) | (T << 16)
                builder.emit_dispatch(
                    "ink_mix_norm_b",
                    ["streams", wq, wn, dst_buf],
                    (T, 1, 1),
                    push=[hidden, meta_w, dst_off, _f32_bits(eps), *padded],
                )

            def _b_ctrl(il: int, which: str, x_buf: str, x_off: int, m_off: int, out_buf: str, out_off: int):
                base = f"blk.{il}.loop_{which}_ctrl_"
                wd = _weight(f"w_{base}down", base + "down.weight")
                wg = _weight(f"w_{base}gain", base + "gain.weight")
                wf = _weight(f"w_{base}forget", base + "forget.weight")
                push = [hidden, gate_rank, x_off, m_off, out_off, _f32_bits(norm_eps), T, 0]
                builder.emit_dispatch("ink_ctrl_down_b", [x_buf, "msg_buf", wd, "ctl_gate"], (gate_rank, T, 1), push=push)
                builder.emit_dispatch("ink_ctrl_mix_b", [x_buf, "msg_buf", wg, wf, "ctl_gate", out_buf],
                                      (_ceildiv(hidden, 128), T, 1), push=push)

            def _b_ctrl3(il: int, x_buf: str, x_offs: list[int], out_buf: str):
                wds, wgs, wfs = [], [], []
                for which in ("q", "k", "v"):
                    base = f"blk.{il}.loop_{which}_ctrl_"
                    wds.append(_weight(f"w_{base}down", base + "down.weight"))
                    wgs.append(_weight(f"w_{base}gain", base + "gain.weight"))
                    wfs.append(_weight(f"w_{base}forget", base + "forget.weight"))
                push = [hidden, gate_rank, x_offs[0], x_offs[1], x_offs[2], _f32_bits(norm_eps), T, 0]
                builder.emit_dispatch("ink_ctrl_down3_b", [x_buf, "msg_buf", *wds, "ctl_gate"], (gate_rank, 3, T), push=push)
                builder.emit_dispatch(
                    "ink_ctrl_mix3_b",
                    [x_buf, "msg_buf", wgs[0], wfs[0], wgs[1], wfs[1], wgs[2], wfs[2], "ctl_gate", out_buf],
                    (_ceildiv(hidden, 128), 3, T),
                    push=push,
                )

            def _b_norm(src_buf: str, src_off: int, weight_tensor: str, dst_buf: str, dst_off: int):
                wn = _weight(f"w_{weight_tensor}", weight_tensor)
                builder.emit_dispatch(
                    "ink_rms_norm_b",
                    [src_buf, wn, dst_buf],
                    (T, 1, 1),
                    push=[hidden, src_off, dst_off, _f32_bits(eps)],
                )

            def _b_norm3(src_buf: str, src_offs: list[int], w_tensors: list[str], dst_buf: str):
                wns = [_weight(f"w_{t}", t) for t in w_tensors]
                builder.emit_dispatch(
                    "ink_rms_norm3_b",
                    [src_buf, *wns, dst_buf],
                    (3, T, 1),
                    push=[hidden, src_offs[0], src_offs[1], src_offs[2], _f32_bits(eps), T, 0, 0],
                )

            def _b_stream_op(dst_slot: int, src_slot: int, mode: int, rhs_buf: str = "dummy_f32"):
                builder.emit_dispatch(
                    "ink_stream_op_b",
                    ["streams", rhs_buf],
                    (_ceildiv(hidden, 128), T, 1),
                    push=[hidden, dst_slot, src_slot, mode | (T << 8)],
                )

            b_next_slot = 0

            def _b_alloc() -> int:
                nonlocal b_next_slot
                s = b_next_slot
                b_next_slot += 1
                return s

            b_cur = _b_alloc()
            b_blocks: list[int] = []
            w_emb = _weight("w_token_embd", "token_embd.weight")
            w_enorm = _weight("w_token_embd_norm", "token_embd_norm.weight")
            emb_meta = tensors["token_embd.weight"]
            builder.emit_dispatch(
                "ink_embed_q8_0_b",
                ["ids", w_emb, w_enorm, "streams"],
                (T, 1, 1),
                push=[hidden, int(emb_meta["nbytes"]) // vocab, _f32_bits(eps), T],
            )

            b_visit = 0

            def _b_emit_visit(il: int, has_msg: bool):
                nonlocal b_cur, b_visit
                v = b_visit
                b_visit += 1
                is_sliding = sliding[il]
                pref = f"blk.{il}."
                inp = b_cur

                has_attn_res = (pref + "attn_res_query.weight") in tensors
                if has_attn_res and is_sliding and not has_msg:
                    _b_mix_norm([*b_blocks, b_cur], pref + "attn_res_query.weight", pref + "attn_norm.weight", "xin_buf", 0)
                    off_q = off_k = off_v = 0
                else:
                    if has_attn_res:
                        q_cnt = 1 if is_sliding else 3
                        _b_mix([*b_blocks, b_cur], pref + "attn_res_query.weight", q_cnt, "mix_buf")
                        src_buf = "mix_buf"
                        src_offs = [0, 0, 0] if is_sliding else [0, T * hidden, 2 * T * hidden]
                    else:
                        src_buf = "streams"
                        src_offs = [b_cur * T * hidden] * 3

                    if has_msg:
                        _b_ctrl3(il, src_buf, src_offs, "ctl_buf")
                        src_buf = "ctl_buf"
                        src_offs = [0, T * hidden, 2 * T * hidden]

                    distinct = 1 if (is_sliding and not has_msg) else 3
                    if distinct == 1:
                        _b_norm(src_buf, src_offs[0], pref + "attn_norm.weight", "xin_buf", 0)
                    else:
                        norm_ts = [
                            pref + ("attn_norm.weight" if is_sliding else f"attn_{'qkv'[j]}_inp_norm.weight")
                            for j in range(3)
                        ]
                        _b_norm3(src_buf, src_offs, norm_ts, "xin_buf")
                    off_q = 0
                    off_k = 0 if distinct == 1 else T * hidden
                    off_v = 0 if distinct == 1 else 2 * T * hidden

                _b_gemm(pref + "attn_q.weight", "xin_buf", off_q, "q_buf")
                _b_gemm(pref + "attn_k.weight", "xin_buf", off_k, "k_raw")
                _b_gemm(pref + "attn_v.weight", "xin_buf", off_v, "v_raw")
                _b_gemm(pref + "attn_rel.weight", "xin_buf", off_q, "r_buf")
                _b_gemm(pref + "attn_sink_proj.weight", "xin_buf", off_q, "sinks_buf")
                _b_gemm(pref + "attn_gate.weight", "xin_buf", off_q, "gate_buf")
                if not is_sliding:
                    _b_gemm(pref + "attn_k_conv_proj.weight", "xin_buf", off_k, "dyn_k")
                    _b_gemm(pref + "attn_v_conv_proj.weight", "xin_buf", off_v, "dyn_v")

                wk = _weight(f"w_{pref}attn_k_conv.weight", pref + "attn_k_conv.weight")
                wv = _weight(f"w_{pref}attn_v_conv.weight", pref + "attn_v_conv.weight")
                dk = "dyn_k" if not is_sliding else "dummy_f32"
                dv = "dyn_v" if not is_sliding else "dummy_f32"
                builder.emit_dispatch(
                    "ink_kv_conv_b",
                    ["k_raw", "v_raw", wk, wv, dk, dv, f"conv_hist_{v}_kv", "k_buf", "v_buf"],
                    (_ceildiv(kv_dim, 128), 2, 1),
                    push=[kv_dim, conv_k, kv_heads if not is_sliding else 1, 1 if not is_sliding else 0, T, 0, 0, 0],
                )

                kv_name = f"kv_f16_v{v}"
                wq_clip = _weight(f"w_{pref}attn_q_clip", pref + "attn_q_clip.weight")
                wr_clip = _weight(f"w_{pref}attn_rel_clip", pref + "attn_rel_clip.weight")
                builder.emit_dispatch(
                    "ink_qkv_prep_b",
                    ["q_buf", "k_buf", "v_buf", "r_buf", wq_clip, wr_clip, kv_name],
                    (heads + 2 * kv_heads + heads, T, 1),
                    push=[
                        heads, kv_heads, head_dim, rel_dim,
                        0, ctx, 1 if is_sliding else 0, log_floor,
                        _f32_bits(qk_clip), _f32_bits(rel_clip), _f32_bits(log_alpha), _f32_bits(eps),
                    ],
                    push_patches=[(4, "position")],
                )

                w_rbias = _weight(f"w_{pref}attn_rel_bias", pref + "attn_rel_bias.weight")
                builder.emit_dispatch(
                    "ink_attn_b",
                    ["q_buf", kv_name, "r_buf", w_rbias, "sinks_buf", "gate_buf", "attn_o"],
                    (heads, T, 1),
                    push=[
                        heads, kv_heads, head_dim, rel_dim,
                        0, window if is_sliding else 0, rel_extent, ctx,
                        T, 0, 0, 0,
                    ],
                    push_patches=[(4, "position")],
                )

                _b_gemm(pref + "attn_output.weight", "attn_o", 0, "a_raw")
                wa_post = _weight(f"w_{pref}attn_post_conv.weight", pref + "attn_post_conv.weight")
                if il % res_block == 0:
                    b_blocks.append(inp)
                    b_cur = _b_alloc()
                    builder.emit_dispatch(
                        "ink_post_conv_stream_b",
                        ["a_raw", wa_post, f"conv_hist_{v}_a", "streams"],
                        (_ceildiv(hidden, 128), 1, 1),
                        push=[hidden, conv_k, b_cur, 0, 0, T, 0, 0],
                    )
                else:
                    builder.emit_dispatch(
                        "ink_post_conv_stream_b",
                        ["a_raw", wa_post, f"conv_hist_{v}_a", "streams"],
                        (_ceildiv(hidden, 128), 1, 1),
                        push=[hidden, conv_k, b_cur, inp, 2, T, 0, 0],
                    )

                if has_msg:
                    _b_mix([*b_blocks, b_cur], pref + "ffn_res_query.weight", 1, "mix_buf")
                    _b_ctrl(il, "ffn", "mix_buf", 0, 3 * T * hidden, "ctl_buf", 0)
                    _b_norm("ctl_buf", 0, pref + "ffn_norm.weight", "ffn_in", 0)
                else:
                    _b_mix_norm([*b_blocks, b_cur], pref + "ffn_res_query.weight", pref + "ffn_norm.weight", "ffn_in", 0)

                w_router = _weight(f"w_{pref}ffn_gate_inp", pref + "ffn_gate_inp.weight")
                has_bias = (pref + "exp_probs_b.bias") in tensors
                w_bias = _weight(f"w_{pref}exp_probs_b", pref + "exp_probs_b.bias") if has_bias else "dummy_f32"
                builder.emit_dispatch(
                    "ink_router_topk_b",
                    ["ffn_in", w_router, w_bias, "top_ids", "top_weights"],
                    (T, 1, 1),
                    push=[hidden, experts, top_k, 1 if has_bias else 0, _f32_bits(expert_scale), T, 0, 0],
                )

                gu_name = pref + "ffn_gate_up_exps.weight"
                dn_name = pref + "ffn_down_exps.weight"
                gu_meta = tensors[gu_name]
                dn_meta = tensors[dn_name]
                fgu_k = {"IQ4_NL": "ink_fgu_iq4nl_b", "Q8_0": "ink_fgu_q8_0_b"}[gu_meta["kind"]]
                dn_k = {"IQ4_NL": "ink_down_iq4nl_b", "Q8_0": "ink_down_q8_0_b"}[dn_meta["kind"]]
                w_gu = _weight(f"w_{gu_name}", gu_name)
                w_dn = _weight(f"w_{dn_name}", dn_name)
                gu_exp = int(gu_meta["nbytes"]) // experts
                dn_exp = int(dn_meta["nbytes"]) // experts
                moe_meta = top_k | (T << 8)
                builder.emit_dispatch(
                    fgu_k,
                    [w_gu, "ffn_in", "top_ids", "moe_mid"],
                    (_ceildiv(expert_ffn, 8), experts, 1),
                    push=[
                        hidden, expert_ffn, moe_meta, gu_exp // (2 * expert_ffn),
                        gu_exp, _f32_bits(situ_beta), _f32_bits(situ_linear_beta), 0,
                    ],
                )
                builder.emit_dispatch(
                    dn_k,
                    [w_dn, "moe_mid", "top_ids", "top_weights", "moe_down"],
                    (_ceildiv(hidden, 8), experts, 1),
                    push=[
                        hidden, expert_ffn, moe_meta, dn_exp // hidden,
                        dn_exp, 0, 0, 0,
                    ],
                )
                wf_post = _weight(f"w_{pref}ffn_post_conv.weight", pref + "ffn_post_conv.weight")
                builder.emit_dispatch(
                    "ink_moe_reduce_conv_stream_b",
                    ["moe_down", wf_post, f"conv_hist_{v}_f", "streams"],
                    (_ceildiv(hidden, 128), 1, 1),
                    push=[hidden, conv_k, b_cur, b_cur, top_k, T, 0, 0],
                )

            for il in range(first, min(last, loop_start)):
                _b_emit_visit(il, False)
            if first <= loop_start and loop_end <= last:
                b_pre_slot = _b_alloc()
                _b_stream_op(b_pre_slot, b_cur, 1)
                b_pre_blocks = list(b_blocks)
                b_bank: list[int] = []
                b_bank_out = -1
                for p_idx in range(passes):
                    if p_idx > 0:
                        b_bank = b_blocks[len(b_pre_blocks) + 1:]
                        b_bank_out = b_cur
                        b_cur = _b_alloc()
                        _b_stream_op(b_cur, b_pre_slot, 1)
                        b_blocks = list(b_pre_blocks)
                    for il in range(loop_start, loop_end):
                        if p_idx > 0:
                            _b_mix([*b_bank, b_bank_out], f"blk.{il}.loop_msg_query.weight", 4, "msg_buf")
                        _b_emit_visit(il, p_idx > 0)
            for il in range(max(first, loop_end), last):
                _b_emit_visit(il, False)
            return prog

        builder.data["prefillFour"] = _build_batched_prefill_program(4)
        builder.data["prefillTiles"] = {
            "16": _build_batched_prefill_program(16),
            "64": _build_batched_prefill_program(64),
            "128": _build_batched_prefill_program(128),
        }
    recurrent_ids = [
        idx for name, idx in builder.names.items()
        if name.startswith("conv_hist_")
    ]
    if recurrent_ids:
        builder.data["recurrentStates"] = recurrent_ids
    builder.data["hidden"] = hidden * wire_hc
    return builder.finish()


def compile_inkling2_direct_stage(
    manifest: Mapping[str, Any],
    first: int,
    last: int,
    *,
    target: str = "metal",
    context: int | None = None,
    compile_spirv: bool = False,
) -> dict[str, Any]:
    """Compile a direct-GGUF Inkling-2 slice [first, last) to a linked StageImageV2."""
    portable = lower_inkling2_to_stage_ir(
        manifest,
        first=first,
        last=last,
        context=context,
    )
    if target == "portable":
        return portable
    return link_stage_image(
        portable,
        target=target,
        compile_spirv=compile_spirv,
    )
