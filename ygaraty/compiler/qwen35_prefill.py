"""Compile row-batched Metal prompt programs for Qwen3.5 / S5 stages."""

from .kernel_registry import DENSE_GEMV

_TENSOR_BY_GEMV = {
    "gemv_Q4_K": ("q35_tensor_q4k", "q35_tensor64_q4k", "q35_tensor128_q4k"),
    "gemv_Q5_K": ("q35_tensor_q5k", "q35_tensor64_q5k", "q35_tensor128_q5k"),
    "gemv_Q6_K": ("q35_tensor_q6k", "q35_tensor64_q6k", "q35_tensor128_q6k"),
    "gemv_Q8_0": ("q35_tensor_q8_0", "q35_tensor64_q8_0", "q35_tensor128_q8_0"),
}

_TENSOR_BY_RESIDUAL = {
    "down_residual_add_q4k": ("q35_tensor_q4k", "q35_tensor64_q4k", "q35_tensor128_q4k", 144),
    "down_residual_add_q5k": ("q35_tensor_q5k", "q35_tensor64_q5k", "q35_tensor128_q5k", 176),
    "down_residual_add": ("q35_tensor_q6k", "q35_tensor64_q6k", "q35_tensor128_q6k", 210),
}

_VERIFY_BY_GEMV = {
    "gemv_Q4_K": "q35_verify_q4k",
    "gemv_Q5_K": "q35_verify_q5k",
    "gemv_Q6_K": "q35_verify_q6k",
    "gemv_Q8_0": "q35_verify_q8_0",
}

_VERIFY_BY_RESIDUAL = {
    "down_residual_add_q4k": ("q35_verify_q4k", 144),
    "down_residual_add_q5k": ("q35_verify_q5k", 176),
    "down_residual_add": ("q35_verify_q6k", 210),
}

_BLOCK_BYTES_BY_QUANT = {
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "Q8_0": (32, 34),
    "Q4_0": (32, 18),
    "IQ4_XS": (256, 136),
    "BF16": (1, 2),
    "F32": (1, 4),
}

_ATTN_CHUNK_ROWS = 64


def _weight_gemv_info(image, builder, w_name, rows, cols):
    buf = image["buffers"][builder.names[w_name]]
    if "gguf" in buf:
        quant = buf["gguf"]["quant"]
        row_bytes = buf["gguf"]["length"] // rows
    else:
        raise ValueError(f"Weight buffer {w_name!r} missing gguf metadata during prefill lowering")
    if quant not in DENSE_GEMV:
        raise ValueError(f"{w_name}: unsupported prefill projection format {quant}")
    blk, sz = _BLOCK_BYTES_BY_QUANT[quant]
    if row_bytes != (cols // blk) * sz:
        row_bytes = (cols // blk) * sz
    return DENSE_GEMV[quant], row_bytes


def _synthetic_rms_norm(image, builder, w_norm, hidden):
    return {
        "_synthetic": True,
        "kernel": "rms_norm",
        "args": ["x", w_norm, "h"],
        "offsets": [0, 0, 0],
        "lengths": [
            image["buffers"][builder.names["x"]]["size"],
            image["buffers"][builder.names[w_norm]]["size"],
            image["buffers"][builder.names["h"]]["size"],
        ],
        "grid": [1, 1, 1],
        "push": [hidden, 1, hidden, hidden, hidden, hidden, 0, 0x358637bd],
        "pushPatches": [],
    }


def _expand_fused_body(image, builder, body, names):
    """Expand fused 1-token decode ops into canonical separate projections for prefill."""
    expanded = []
    for cmd in body:
        shader, entries = image["bindings"][cmd["binding"]]
        kernel = image["shaders"][shader]["kernel"]
        args = [names[i] for i in entries[::3]]
        push = list(cmd["push"])
        if kernel in ("fused_qkv_gate_ab", "fused_norm_qkv_gate_ab"):
            # args = ["h"/"x", "qkv_buf", w_qkv, w_gate, w_a, w_b, (w_norm)]
            # push = [layer, hidden, conv_dim, val_dim, vh, mixed, 0, 0]
            hidden, conv_dim, val_dim, vh = push[1], push[2], push[3], push[4]
            if kernel == "fused_norm_qkv_gate_ab":
                expanded.append(_synthetic_rms_norm(image, builder, args[6], hidden))
            specs = [
                (args[2], 0, conv_dim),
                (args[3], conv_dim, val_dim),
                (args[4], conv_dim + val_dim, vh),
                (args[5], conv_dim + val_dim + vh, vh),
            ]
            for w_name, r_off, r_cnt in specs:
                g_kernel, r_bytes = _weight_gemv_info(image, builder, w_name, r_cnt, hidden)
                expanded.append({
                    "_synthetic": True,
                    "kernel": g_kernel,
                    "args": [w_name, "h", "qkv_buf"],
                    "offsets": [0, 0, r_off * 4],
                    "lengths": [
                        image["buffers"][builder.names[w_name]]["size"],
                        image["buffers"][builder.names["h"]]["size"],
                        r_cnt * 4,
                    ],
                    "grid": [(r_cnt + 3) // 4, 1, 1],
                    "push": [r_cnt, hidden, r_bytes, 1, 0, 0, 0, 0],
                    "pushPatches": [],
                })
        elif kernel in ("fused_attn_qkv", "fused_norm_attn_qkv"):
            # args = ["h"/"x", "qkv_buf", w_q, w_k, w_v, (w_norm)]
            # push = [layer, hidden, q_dim, kv_dim, kinds_mask, 0, 0, 0]
            hidden, q_dim, kv_dim = push[1], push[2], push[3]
            if kernel == "fused_norm_attn_qkv":
                expanded.append(_synthetic_rms_norm(image, builder, args[5], hidden))
            specs = [
                (args[2], 0, q_dim),
                (args[3], q_dim, kv_dim),
                (args[4], q_dim + kv_dim, kv_dim),
            ]
            for w_name, r_off, r_cnt in specs:
                g_kernel, r_bytes = _weight_gemv_info(image, builder, w_name, r_cnt, hidden)
                expanded.append({
                    "_synthetic": True,
                    "kernel": g_kernel,
                    "args": [w_name, "h", "qkv_buf"],
                    "offsets": [0, 0, r_off * 4],
                    "lengths": [
                        image["buffers"][builder.names[w_name]]["size"],
                        image["buffers"][builder.names["h"]]["size"],
                        r_cnt * 4,
                    ],
                    "grid": [(r_cnt + 3) // 4, 1, 1],
                    "push": [r_cnt, hidden, r_bytes, 1, 0, 0, 0, 0],
                    "pushPatches": [],
                })
        elif kernel in ("fused_gate_up_swiglu", "fused_norm_gate_up_swiglu"):
            # args = [wg, wu, "h"/"x", "mlp_act", (w_norm)], push = [layer, hidden, inter, 0]
            hidden, inter = push[1], push[2]
            if kernel == "fused_norm_gate_up_swiglu":
                expanded.append(_synthetic_rms_norm(image, builder, args[4], hidden))
            for w_name, out_name in ((args[0], "mlp_up"), (args[1], "mlp_act")):
                g_kernel, r_bytes = _weight_gemv_info(image, builder, w_name, inter, hidden)
                expanded.append({
                    "_synthetic": True,
                    "kernel": g_kernel,
                    "args": [w_name, "h", out_name],
                    "offsets": [0, 0, 0],
                    "lengths": [
                        image["buffers"][builder.names[w_name]]["size"],
                        image["buffers"][builder.names["h"]]["size"],
                        inter * 4,
                    ],
                    "grid": [(inter + 3) // 4, 1, 1],
                    "push": [inter, hidden, r_bytes, 1, 0, 0, 0, 0],
                    "pushPatches": [],
                })
            expanded.append({
                "_synthetic": True,
                "kernel": "silu_mul",
                "args": ["mlp_up", "mlp_act"],
                "offsets": [0, 0],
                "lengths": [inter * 4, inter * 4],
                "grid": [(inter + 127) // 128, 1, 1],
                "push": [inter, 0, 0, 0],
                "pushPatches": [],
            })
        else:
            expanded.append(cmd)
    return expanded


def add_prefill(builder, body, hidden, projection_tile=None, tensor_prefill=False, tail=None):
    width = projection_tile or 4
    image = builder.data
    names = {index: name for name, index in builder.names.items()}
    prefill_body = _expand_fused_body(image, builder, body, names) if tensor_prefill else body

    row_bytes = {}
    for name in (
        "x", "h", "qkv_buf", "mlp_act", "mlp_up", "attention_partials",
        "moe_h", "router_logits", "expert_ids", "expert_weights", "moe_fgu_out",
    ):
        if name in builder.names:
            buf = image["buffers"][builder.names[name]]
            row_bytes[name] = buf["size"]
            scale = min(width, _ATTN_CHUNK_ROWS) if (tensor_prefill and name == "attention_partials") else width
            buf["size"] *= scale

    # RMS output is a packed [tokens, hidden] projection input.
    norm = "prefill_normalized"
    row_bytes[norm] = hidden * 4
    builder.buffer(norm, width * hidden * 4)

    f16_bufs = {}
    if tensor_prefill:
        norm_f16 = "prefill_norm_f16"
        h_f16 = "prefill_h_f16"
        row_bytes[norm_f16] = hidden * 2
        row_bytes[h_f16] = row_bytes["h"] // 2
        builder.buffer(norm_f16, width * row_bytes[norm_f16])
        builder.buffer(h_f16, width * row_bytes[h_f16])
        f16_bufs = {"norm": norm_f16, "h": h_f16}
        if "mlp_act" in row_bytes:
            act_f16 = "prefill_act_f16"
            row_bytes[act_f16] = row_bytes["mlp_act"] // 2
            builder.buffer(act_f16, width * row_bytes[act_f16])
            f16_bufs["act"] = act_f16
        if "expert_ids" in builder.names and "moe_expert_map" not in builder.names:
            builder.buffer("moe_expert_map", 18432 * 4)

    if tensor_prefill:
        widths = sorted({4, *(w for w in (32, 64, 128, 256, 512) if w <= width), width})
    else:
        widths = sorted({4, min(width, 32), width})
    for rows in widths:
        program = _row_program(
            builder,
            prefill_body,
            names,
            row_bytes,
            norm,
            f16_bufs,
            rows,
            projection_tile is not None and not tensor_prefill,
            tensor_prefill,
        )
        if rows == 4:
            image["prefillFour"] = program
        else:
            image.setdefault("prefillTiles", {})[str(rows)] = program
    if any(isinstance(c, dict) and c.get("_synthetic") for c in prefill_body):
        image["prefillSingle"] = _row_program(
            builder, prefill_body, names, row_bytes, norm, f16_bufs, 1, False, False
        )
    else:
        image["prefillSingle"] = [{"commands": body, "words": [], "positions": []}]
    if tensor_prefill and tail:
        image["prefillHead"] = _head_program(builder, tail, names, row_bytes, width)


def _head_program(builder, tail, names, row_bytes, max_width):
    image = builder.data
    program = []
    builder.begin_batch(program)
    first_cmd = tail[0]
    shader, entries = image["bindings"][first_cmd["binding"]]
    kernel = image["shaders"][shader]["kernel"]
    if kernel != "rms_norm":
        raise ValueError(f"Expected output rms_norm at prefillHead start, got {kernel!r}")
    args = [names[i] for i in entries[::3]]
    push = list(first_cmd["push"])
    push[6] = 1
    builder.emit_dispatch(
        "rms_norm",
        args,
        list(first_cmd["grid"]),
        slices={
            "x": (0, max_width * row_bytes["x"]),
            args[-1]: (0, row_bytes[args[-1]]),
        },
        push=push,
        push_patches=[(6, "seq_len")],
    )
    for cmd in tail[1:]:
        program[0]["commands"].append(dict(cmd))
    return program


def _cmd_info(image, names, cmd):
    if isinstance(cmd, dict) and cmd.get("_synthetic"):
        return cmd["kernel"], list(cmd["args"]), list(cmd["offsets"]), list(cmd["lengths"])
    shader, entries = image["bindings"][cmd["binding"]]
    kernel = image["shaders"][shader]["kernel"]
    args = [names[i] for i in entries[::3]]
    return kernel, args, list(entries[1::3]), list(entries[2::3])


def _can_tensor_project(kernel, push, width):
    t_kernels = _TENSOR_BY_GEMV.get(kernel)
    return (
        width % 32 == 0
        and t_kernels is not None
        and push[0] % 32 == 0
        and push[1] % 256 == 0
    )


def _emit_chunked_attention(
    builder, qkv_name, kv_name, out_name, heads, kv_heads, dim, capacity, tile_sz, width, row_bytes, use_f16_out
):
    tiles = (capacity + tile_sz - 1) // tile_sz
    partial_rows = min(width, _ATTN_CHUNK_ROWS)
    partial_bytes = partial_rows * row_bytes["attention_partials"]
    out_stride_elems = row_bytes["h"] // 4
    for row_base in range(0, width, _ATTN_CHUNK_ROWS):
        chunk = min(width - row_base, _ATTN_CHUNK_ROWS)
        attn_push = [
            heads, kv_heads, dim, 0, width, capacity,
            row_bytes["qkv_buf"] // 4, out_stride_elems, tile_sz, row_base, int(use_f16_out), 0,
        ]
        builder.emit_dispatch(
            "q35_attention_tile_batch",
            [qkv_name, kv_name, "attention_partials"],
            [tiles, heads, (chunk + 3) // 4],
            slices={
                qkv_name: (0, width * row_bytes[qkv_name]),
                "attention_partials": (0, partial_bytes),
            },
            push=attn_push,
            push_patches=[(3, "position"), (4, "seq_len")],
        )
        builder.emit_dispatch(
            "q35_attention_merge_batch",
            [qkv_name, "attention_partials", out_name],
            [heads, chunk, 1],
            slices={
                qkv_name: (0, width * row_bytes[qkv_name]),
                "attention_partials": (0, partial_bytes),
                out_name: (0, width * row_bytes[out_name]),
            },
            push=attn_push,
            push_patches=[(3, "position"), (4, "seq_len")],
        )


def _emit_chunked_moe_attention(
    builder, qkv_name, kv_name, out_name, heads, kv_heads, dim, capacity, tile_sz, width, row_bytes, use_f16_out
):
    tiles = (capacity + tile_sz - 1) // tile_sz
    partial_rows = min(width, _ATTN_CHUNK_ROWS)
    partial_bytes = partial_rows * row_bytes["attention_partials"]
    out_stride_elems = row_bytes["h"] // 4
    for row_base in range(0, width, _ATTN_CHUNK_ROWS):
        chunk = min(width - row_base, _ATTN_CHUNK_ROWS)
        attn_push = [
            heads, kv_heads, dim, 0, width, capacity,
            row_bytes["qkv_buf"] // 4, out_stride_elems, tile_sz, row_base, int(use_f16_out), 0,
        ]
        builder.emit_dispatch(
            "q3moe_attention_tile_batch",
            [qkv_name, kv_name, "attention_partials"],
            [tiles, heads, (chunk + 3) // 4],
            slices={
                qkv_name: (0, width * row_bytes[qkv_name]),
                "attention_partials": (0, partial_bytes),
            },
            push=attn_push,
            push_patches=[(3, "position"), (4, "seq_len")],
        )
        builder.emit_dispatch(
            "q3moe_attention_merge_batch",
            ["attention_partials", out_name],
            [heads, chunk, 1],
            slices={
                "attention_partials": (0, partial_bytes),
                out_name: (0, width * row_bytes[out_name]),
            },
            push=attn_push,
            push_patches=[(3, "position"), (4, "seq_len")],
        )


def _row_program(builder, body, names, row_bytes, norm, f16_bufs, width, tiled, tensor_prefill):
    image = builder.data
    program = []
    builder.begin_batch(program)
    batch_layers = tensor_prefill and width >= 32 and width % 4 == 0
    use_f16 = bool(batch_layers and f16_bufs)

    # Pre-scan each rms_norm to know whether any consumer before the next rms_norm falls back to FP32 gemv
    norm_needs_f32 = {}
    if use_f16:
        last_norm_idx = None
        for idx, cmd in enumerate(body):
            k, _, _, _ = _cmd_info(image, names, cmd)
            if k == "rms_norm":
                last_norm_idx = idx
                norm_needs_f32[idx] = False
            elif k in DENSE_GEMV.values() and last_norm_idx is not None:
                if not _can_tensor_project(k, cmd["push"], width):
                    norm_needs_f32[last_norm_idx] = True

    pending_attn_kv = None
    pending_tile_sz = 128
    for idx, cmd in enumerate(body):
        kernel, args, offsets_in, lengths_in = _cmd_info(image, names, cmd)
        if kernel == "rms_norm" and width > 1:
            args[-1] = norm
        projected = kernel in DENSE_GEMV.values()
        if projected and width > 1:
            args[1] = norm
        residual = kernel in _TENSOR_BY_RESIDUAL
        cmd_push = list(cmd["push"])
        batched_layer = batch_layers and (
            kernel in (
                "embed_q4k", "embed_q6k", "q35_conv", "q35_delta", "q35_qk",
                "q35_attention_tile", "q35_attention_merge", "q35_attention",
                "q3moe_qk", "q3moe_attention_tile", "q3moe_attention_merge",
                "q3moe_router_topk", "q3moe_norm_router", "q3moe_topk_softmax",
                "q3moe_fgu_q4k", "q3moe_fgu_q5k", "q3moe_fgu_q6k",
                "q3moe_down_res_q4k", "q3moe_down_res_q5k", "q3moe_down_res_q6k",
            )
            or (kernel == "rms_norm" and row_bytes.get("x") == cmd_push[0] * 4)
            or (kernel == "silu_mul"
                and row_bytes.get("mlp_up") == cmd_push[0] * 4
                and row_bytes.get("mlp_act") == cmd_push[0] * 4)
        )
        multirow = (projected or residual or batched_layer) and width > 1

        # Look ahead for residual down-projection format compatibility with FP16 scratch
        res_f16_ok = False
        if use_f16 and idx + 1 < len(body):
            nk, _, _, _ = _cmd_info(image, names, body[idx + 1])
            if nk in _TENSOR_BY_RESIDUAL:
                np = body[idx + 1]["push"]
                res_f16_ok = (np[2] % 32 == 0 and np[1] % 256 == 0)

        if batched_layer and kernel == "q35_attention_tile":
            pending_attn_kv = args[1]
            pending_tile_sz = cmd_push[7]
            continue
        if batched_layer and kernel == "q35_attention_merge":
            if pending_attn_kv is None:
                raise ValueError("q35_attention_merge without preceding q35_attention_tile")
            out_buf = f16_bufs["h"] if res_f16_ok else args[2]
            _emit_chunked_attention(
                builder, args[0], pending_attn_kv, out_buf,
                cmd_push[0], cmd_push[1], cmd_push[2], cmd_push[5],
                pending_tile_sz, width, row_bytes, res_f16_ok,
            )
            pending_attn_kv = None
            continue
        if batched_layer and kernel == "q35_attention":
            out_buf = f16_bufs["h"] if res_f16_ok else args[2]
            _emit_chunked_attention(
                builder, args[0], args[1], out_buf,
                cmd_push[0], cmd_push[1], cmd_push[2], cmd_push[5],
                128, width, row_bytes, res_f16_ok,
            )
            continue

        if batched_layer and kernel == "q3moe_attention_tile":
            pending_attn_kv = (args[0], args[1])
            pending_tile_sz = cmd_push[7]
            continue
        if batched_layer and kernel == "q3moe_attention_merge":
            if pending_attn_kv is None:
                raise ValueError("q3moe_attention_merge without preceding q3moe_attention_tile")
            qkv_src, kv_src = pending_attn_kv
            out_buf = f16_bufs["h"] if res_f16_ok else args[1]
            _emit_chunked_moe_attention(
                builder, qkv_src, kv_src, out_buf,
                cmd_push[0], cmd_push[1], cmd_push[2], cmd_push[5],
                pending_tile_sz, width, row_bytes, res_f16_ok,
            )
            pending_attn_kv = None
            continue

        if batched_layer and kernel == "rms_norm" and use_f16:
            write_f32 = int(norm_needs_f32.get(idx, True))
            norm_f16 = f16_bufs["norm"]
            builder.emit_dispatch(
                "q35_rms_norm_f16",
                [args[0], args[1], norm_f16, norm],
                [width, 1, 1],
                slices={
                    args[0]: (0, width * row_bytes[args[0]]),
                    norm_f16: (0, width * row_bytes[norm_f16]),
                    norm: (0, width * row_bytes[norm]),
                },
                push=[cmd_push[0], write_f32, cmd_push[7], 0],
            )
            continue

        if batched_layer and kernel == "silu_mul" and use_f16 and res_f16_ok:
            total = width * cmd_push[0]
            act_f16 = f16_bufs["act"]
            builder.emit_dispatch(
                "q35_silu_mul_f16",
                [args[0], args[1], act_f16],
                [(total + 127) // 128, 1, 1],
                slices={
                    args[0]: (0, width * row_bytes[args[0]]),
                    args[1]: (0, width * row_bytes[args[1]]),
                    act_f16: (0, width * row_bytes[act_f16]),
                },
                push=[total, 0, 0, 0],
            )
            continue

        for row in range(1 if multirow else width):
            emit_kernel = kernel
            emit_args = list(args)
            grid = list(cmd["grid"])
            push = list(cmd_push)
            patches = [(p["word"], p["var"]) for p in cmd.get("pushPatches", ())]

            if projected and width > 1:
                grid[1] = push[3] = width
                push[5] = row_bytes[emit_args[-1]] // 4
                if tensor_prefill and _can_tensor_project(emit_kernel, push, width):
                    t_kernels = _TENSOR_BY_GEMV[emit_kernel]
                    if width % 128 == 0 and push[0] % 64 == 0:
                        emit_kernel = t_kernels[2]
                        grid = [push[0] // 64, width // 128, 1]
                    elif width % 64 == 0 and push[0] % 64 == 0:
                        emit_kernel = t_kernels[1]
                        grid = [push[0] // 64, width // 64, 1]
                    else:
                        emit_kernel = t_kernels[0]
                        grid = [push[0] // 32, width // 32, 1]
                    if use_f16:
                        emit_args[1] = f16_bufs["norm"]
                        push[6] |= 2
                elif tiled and emit_kernel == "gemv_Q4_K":
                    emit_kernel = "q35_prefill_q4k"
                    grid = [push[0], 1, 1]
            elif residual and width > 1:
                in_dim, out_dim = push[1], push[2]
                if row_bytes[emit_args[2]] != out_dim * 4:
                    raise ValueError("Expected packed prompt residuals")
                in_stride = row_bytes[emit_args[1]] // 4
                t_kernel32, t_kernel64, t_kernel128, blk_bytes = _TENSOR_BY_RESIDUAL[emit_kernel]
                if (
                    tensor_prefill
                    and width % 32 == 0
                    and out_dim % 32 == 0
                    and in_dim % 256 == 0
                ):
                    if width % 128 == 0 and out_dim % 64 == 0:
                        emit_kernel = t_kernel128
                        grid = [out_dim // 64, width // 128, 1]
                    elif width % 64 == 0 and out_dim % 64 == 0:
                        emit_kernel = t_kernel64
                        grid = [out_dim // 64, width // 64, 1]
                    else:
                        emit_kernel = t_kernel32
                        grid = [out_dim // 32, width // 32, 1]
                    flags = 1
                    if use_f16:
                        emit_args[1] = f16_bufs["act"] if emit_args[1] == "mlp_act" else f16_bufs["h"]
                        flags |= 2
                    push = [
                        out_dim,
                        in_dim,
                        (in_dim // 256) * blk_bytes,
                        width,
                        0,
                        out_dim,
                        flags,
                        in_stride,
                    ]
                else:
                    grid[1] = width
                    push[3] = in_stride
            elif batched_layer:
                if emit_kernel in ("embed_q4k", "embed_q6k"):
                    grid = [grid[0], width, 1]
                    push[2] = row_bytes["x"] // 4
                    push[3] = width
                    patches = [(3, "seq_len")]
                elif emit_kernel == "rms_norm":
                    grid = [width, 1, 1]
                elif emit_kernel == "silu_mul":
                    total = width * push[0]
                    grid = [(total + 127) // 128, 1, 1]
                    push[0] = total
                elif emit_kernel == "q35_conv":
                    push[2] = width
                    push[3] = row_bytes["qkv_buf"] // 4
                    patches = [(2, "seq_len")]
                elif emit_kernel == "q35_delta":
                    emit_kernel = "q35_delta_batch"
                    if res_f16_ok:
                        emit_args[-1] = f16_bufs["h"]
                    push = [
                        push[0], push[1], push[2], width,
                        row_bytes["qkv_buf"] // 4, row_bytes["h"] // 4, width, int(res_f16_ok),
                    ]
                    patches = [(3, "seq_len")]
                elif emit_kernel == "q35_qk":
                    emit_kernel = "q35_qk_batch"
                    grid = [grid[0], width, 1]
                    push = [*push[:7], row_bytes["qkv_buf"] // 4, width, 0, 0, 0]
                    patches = [(3, "position"), (8, "seq_len")]
                elif emit_kernel == "q3moe_qk":
                    emit_kernel = "q3moe_qk_batch"
                    grid = [grid[0], width, 1]
                    push = [*push[:7], row_bytes["qkv_buf"] // 4, width, 0, 0, 0]
                    patches = [(3, "position"), (8, "seq_len")]
                elif emit_kernel in ("q3moe_router_topk", "q3moe_topk_softmax"):
                    grid = [width, 1, 1]
                    push[3] = width
                    patches = [(3, "seq_len")]
                elif emit_kernel == "q3moe_norm_router":
                    grid = [grid[0], width, 1]
                    push[3] = width
                    patches = [(3, "seq_len")]
                elif emit_kernel in ("q3moe_fgu_q4k", "q3moe_fgu_q5k", "q3moe_fgu_q6k"):
                    if (
                        tensor_prefill
                        and width in (32, 64, 128, 256, 512)
                        and push[0] % 32 == 0
                        and push[1] % 32 == 0
                        and "moe_expert_map" in builder.names
                    ):
                        experts = image["buffers"][builder.names[emit_args[0]]]["size"] // push[5]
                        builder.emit_dispatch(
                            "q3moe_build_expert_map",
                            ["expert_ids", "moe_h", "moe_expert_map"],
                            [1, 1, 1],
                            slices={
                                "expert_ids": (0, width * row_bytes["expert_ids"]),
                                "moe_h": (0, width * row_bytes["moe_h"]),
                                "moe_expert_map": (0, 18432 * 4),
                            },
                            push=[width, push[2], experts, push[0]],
                            push_patches=[(0, "seq_len")],
                        )
                        sfx = emit_kernel.rsplit("_", 1)[1]
                        emit_kernel = f"q3moe_fgu_tensor_{sfx}"
                        emit_args[3] = "moe_expert_map"
                        grid = [push[1] // 32, experts, 1]
                        push[3] = width
                        patches = [(3, "seq_len")]
                    else:
                        grid = [grid[0], grid[1], width]
                        push[3] = width
                        patches = [(3, "seq_len")]
                elif emit_kernel in ("q3moe_down_res_q4k", "q3moe_down_res_q5k", "q3moe_down_res_q6k"):
                    if (
                        tensor_prefill
                        and width in (32, 64, 128, 256, 512)
                        and push[0] % 32 == 0
                        and push[1] % 32 == 0
                        and "moe_expert_map" in builder.names
                    ):
                        sfx = emit_kernel.rsplit("_", 1)[1]
                        emit_kernel = f"q3moe_down_tensor_{sfx}"
                        emit_args[2] = "moe_expert_map"
                        grid = [push[0] // 32, 1, 1]
                        push[3] = width
                        patches = [(3, "seq_len")]
                    else:
                        grid = [grid[0], width, 1]
                        push[3] = width
                        patches = [(3, "seq_len")]

            slices = {}
            for name, offset, length in zip(emit_args, offsets_in, lengths_in):
                if name == "ids":
                    slices[name] = (0, 4 * width) if multirow else (4 * row, 4)
                elif name in row_bytes:
                    stride = row_bytes[name]
                    if name in (norm, f16_bufs.get("norm"), f16_bufs.get("act"), f16_bufs.get("h")):
                        offset = 0
                        length = stride
                    size = length + (width - 1) * stride if multirow else length
                    slices[name] = (offset + row * stride, size)

            op = builder.emit_dispatch(
                emit_kernel,
                emit_args,
                grid,
                slices=slices,
                push=push,
                push_patches=patches,
            )
            if not multirow and width > 1:
                for patch in op.get("pushPatches", ()):
                    if patch["var"] == "position":
                        patch["offset"] = row
    return program


def add_verify(builder, body, hidden, base_row_bytes, max_drafts=4, tail=None):
    """Compile a shared-weight (1 + max_drafts)-row speculative verification program
    with per-step recurrent state checkpointing and all-position greedy argmax."""
    if not 1 <= max_drafts <= 7:
        raise ValueError(f"Speculative verify max_drafts must be in 1..7, got {max_drafts}")
    max_rows = max_drafts + 1
    image = builder.data
    names = {index: name for name, index in builder.names.items()}
    verify_body = _expand_fused_body(image, builder, body, names)

    row_bytes = dict(base_row_bytes)
    for name in ("x", "h", "qkv_buf", "mlp_act", "mlp_up", "attention_partials"):
        if name in builder.names and name in row_bytes:
            buf = image["buffers"][builder.names[name]]
            need_rows = ((max_rows + 3) // 4) * 4 if name == "attention_partials" else max_rows
            buf["size"] = max(buf["size"], need_rows * row_bytes[name])

    norm = "prefill_normalized"
    row_bytes[norm] = hidden * 4
    if norm in builder.names:
        nbuf = image["buffers"][builder.names[norm]]
        nbuf["size"] = max(nbuf["size"], max_rows * hidden * 4)
    else:
        builder.buffer(norm, max_rows * hidden * 4)

    ckpt_slices = {}
    snapshot_bytes = 0
    for cmd in verify_body:
        k, a, _, _ = _cmd_info(image, names, cmd)
        if k in ("q35_conv", "q35_delta") and a[1] not in ckpt_slices:
            st_name = a[1]
            st_sz = image["buffers"][builder.names[st_name]]["size"]
            ckpt_slices[st_name] = (snapshot_bytes, st_sz)
            snapshot_bytes += st_sz

    ckpt_buf_id = None
    if snapshot_bytes > 0:
        ckpt_buf_id = builder.buffer("verify_ckpt", max_drafts * snapshot_bytes)

    program = []
    builder.begin_batch(program)
    pending_attn_kv = None
    pending_tile_sz = 128

    for cmd in verify_body:
        kernel, args, offsets_in, lengths_in = _cmd_info(image, names, cmd)
        cmd_push = list(cmd["push"])

        if kernel == "q35_attention_tile":
            pending_attn_kv = args[1]
            pending_tile_sz = cmd_push[7]
            continue
        if kernel == "q35_attention_merge":
            if pending_attn_kv is None:
                raise ValueError("q35_attention_merge without preceding q35_attention_tile")
            _emit_chunked_attention(
                builder, args[0], pending_attn_kv, args[2],
                cmd_push[0], cmd_push[1], cmd_push[2], cmd_push[5],
                pending_tile_sz, max_rows, row_bytes, False,
            )
            pending_attn_kv = None
            continue
        if kernel == "q35_attention":
            _emit_chunked_attention(
                builder, args[0], args[1], args[2],
                cmd_push[0], cmd_push[1], cmd_push[2], cmd_push[5],
                128, max_rows, row_bytes, False,
            )
            continue

        if kernel in ("embed_q4k", "embed_q6k"):
            builder.emit_dispatch(
                kernel,
                args,
                [cmd["grid"][0], max_rows, 1],
                slices={
                    "ids": (0, max_rows * 4),
                    "x": (0, max_rows * row_bytes["x"]),
                },
                push=[cmd_push[0], cmd_push[1], row_bytes["x"] // 4, max_rows],
                push_patches=[(3, "seq_len")],
            )
        elif kernel == "rms_norm":
            builder.emit_dispatch(
                "rms_norm",
                [args[0], args[1], norm],
                [max_rows, 1, 1],
                slices={
                    args[0]: (0, max_rows * row_bytes[args[0]]),
                    norm: (0, max_rows * hidden * 4),
                },
                push=cmd_push,
            )
        elif kernel in _VERIFY_BY_GEMV:
            v_kernel = _VERIFY_BY_GEMV[kernel]
            rows_out, cols_in, row_b = cmd_push[0], cmd_push[1], cmd_push[2]
            out_name = args[2]
            out_off = offsets_in[2]
            out_len = lengths_in[2] + (max_rows - 1) * row_bytes[out_name]
            builder.emit_dispatch(
                v_kernel,
                [args[0], norm, out_name],
                [(rows_out + 3) // 4, 1, 1],
                slices={
                    norm: (0, max_rows * hidden * 4),
                    out_name: (out_off, out_len),
                },
                push=[rows_out, cols_in, row_b, max_rows, hidden, row_bytes[out_name] // 4, 0, 0],
                push_patches=[(3, "seq_len")],
            )
        elif kernel in _VERIFY_BY_RESIDUAL:
            v_kernel, blk_b = _VERIFY_BY_RESIDUAL[kernel]
            in_dim, out_dim = cmd_push[1], cmd_push[2]
            src_name, dst_name = args[1], args[2]
            builder.emit_dispatch(
                v_kernel,
                [args[0], src_name, dst_name],
                [(out_dim + 3) // 4, 1, 1],
                slices={
                    src_name: (0, max_rows * row_bytes[src_name]),
                    dst_name: (0, max_rows * row_bytes[dst_name]),
                },
                push=[
                    out_dim, in_dim, (in_dim // 256) * blk_b, max_rows,
                    row_bytes[src_name] // 4, out_dim, 1, 0,
                ],
                push_patches=[(3, "seq_len")],
            )
        elif kernel == "silu_mul":
            total = max_rows * cmd_push[0]
            builder.emit_dispatch(
                "silu_mul",
                args,
                [(total + 127) // 128, 1, 1],
                slices={
                    args[0]: (0, max_rows * row_bytes[args[0]]),
                    args[1]: (0, max_rows * row_bytes[args[1]]),
                },
                push=[total, 0, 0, 0],
            )
        elif kernel == "q35_conv":
            st_name = args[1]
            off, sz = ckpt_slices[st_name]
            ckpt_len = (max_drafts - 1) * snapshot_bytes + sz
            builder.emit_dispatch(
                "q35_conv_verify",
                [args[0], st_name, args[2], "verify_ckpt"],
                list(cmd["grid"]),
                slices={
                    args[0]: (0, max_rows * row_bytes[args[0]]),
                    "verify_ckpt": (off, ckpt_len),
                },
                push=[
                    cmd_push[0], cmd_push[1], max_rows, row_bytes["qkv_buf"] // 4,
                    snapshot_bytes // 4, 0, 0, 0,
                ],
                push_patches=[(2, "seq_len")],
            )
        elif kernel == "q35_delta":
            st_name = args[1]
            off, sz = ckpt_slices[st_name]
            ckpt_len = (max_drafts - 1) * snapshot_bytes + sz
            builder.emit_dispatch(
                "q35_delta_verify",
                [*args, "verify_ckpt"],
                list(cmd["grid"]),
                slices={
                    args[0]: (0, max_rows * row_bytes[args[0]]),
                    args[5]: (0, max_rows * row_bytes[args[5]]),
                    "verify_ckpt": (off, ckpt_len),
                },
                push=[
                    cmd_push[0], cmd_push[1], cmd_push[2], max_rows,
                    row_bytes["qkv_buf"] // 4, row_bytes["h"] // 4,
                    snapshot_bytes // 4, 0,
                ],
                push_patches=[(3, "seq_len")],
            )
        elif kernel == "q35_qk":
            builder.emit_dispatch(
                "q35_qk_batch",
                args,
                [cmd["grid"][0], max_rows, 1],
                slices={args[0]: (0, max_rows * row_bytes[args[0]])},
                push=[*cmd_push[:7], row_bytes["qkv_buf"] // 4, max_rows, 0, 0, 0],
                push_patches=[(3, "position"), (8, "seq_len")],
            )
        else:
            raise ValueError(f"Unsupported kernel in speculative verify lowering: {kernel!r}")

    tokens_buf_id = None
    if tail:
        first_cmd, head_cmd = tail[0], tail[1]
        fk, fargs, _, _ = _cmd_info(image, names, first_cmd)
        hk, hargs, _, _ = _cmd_info(image, names, head_cmd)
        if fk != "rms_norm" or hk not in _VERIFY_BY_GEMV:
            raise ValueError(f"Unexpected verify tail ops: {fk!r}, {hk!r}")
        vocab, cols_in, head_row_b = head_cmd["push"][0], head_cmd["push"][1], head_cmd["push"][2]
        logits_buf = image["buffers"][builder.names["logits"]]
        logits_buf["size"] = max(logits_buf["size"], max_rows * vocab * 4)
        tokens_buf_id = builder.buffer("verify_tokens", max_rows * 4)

        builder.emit_dispatch(
            "rms_norm",
            ["x", fargs[1], norm],
            [max_rows, 1, 1],
            slices={
                "x": (0, max_rows * row_bytes["x"]),
                norm: (0, max_rows * hidden * 4),
            },
            push=list(first_cmd["push"]),
        )
        builder.emit_dispatch(
            _VERIFY_BY_GEMV[hk],
            [hargs[0], norm, "logits"],
            [(vocab + 3) // 4, 1, 1],
            slices={
                norm: (0, max_rows * hidden * 4),
                "logits": (0, max_rows * vocab * 4),
            },
            push=[vocab, cols_in, head_row_b, max_rows, hidden, vocab, 0, 0],
            push_patches=[(3, "seq_len")],
        )
        builder.emit_dispatch(
            "argmax_vocab",
            ["logits", "verify_tokens"],
            [max_rows, 1, 1],
            slices={
                "logits": (0, max_rows * vocab * 4),
                "verify_tokens": (0, max_rows * 4),
            },
            push=[vocab, 0, 0, 0],
        )

    image["verify"] = {
        "maxDrafts": max_drafts,
        "maxTokens": max_rows,
        "program": program,
        "ckptBuffer": ckpt_buf_id,
        "snapshotBytes": snapshot_bytes,
        "tokensBuffer": tokens_buf_id,
        "rollback": [
            {
                "stateBuffer": builder.names[st_name],
                "offset": off,
                "bytes": sz,
            }
            for st_name, (off, sz) in ckpt_slices.items()
        ],
    }
