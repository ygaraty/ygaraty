"""Declarative layer-by-layer JSON/TOML recipe compiler for ShapeTape.

Compiles an explicit model specification (``inputs``, ``layers`` with ``repeat``
and ``residual`` blocks, ``loss``, and ``optimizer``) directly onto a
``ShapeTape`` without any per-model hardcoded class.

The resulting ``CompiledDeclarativeTape`` can be:
- Differentiated via ``tape.backward(loss)`` (pass ``backward=True``)
- Executed forward-only for inference (omit ``loss`` or pass ``backward=False``)
- Lowered to a tiled ``Task`` DAG + optimizer via ``split()`` & ``with_optimizer()``
- Summarized for Alpa / 1F1B / DiLoCo planners & native Metal/Vulkan/HIP runners
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ygaraty.compiler.graph.shapes import ShapeTape


@dataclass(frozen=True)
class CompiledDeclarativeTape:
    """Result of lowering a declarative recipe dict onto a ``ShapeTape``."""

    name: str
    tape: ShapeTape
    output: str
    loss: str | None
    parameters: tuple[str, ...]
    inputs: dict[str, dict[str, Any]]
    loss_spec: dict[str, Any] | list[dict[str, Any]] | None
    optimizer_spec: dict[str, Any]
    summary: dict[str, Any] = field(default_factory=dict)
    wires: dict[str, str] = field(default_factory=dict)
    stage_boundaries: tuple[dict[str, Any], ...] = ()


def is_declarative_graph_spec(data: Mapping[str, Any]) -> bool:
    """Return True if ``data`` declares an explicit layer-by-layer graph."""
    return isinstance(data.get("layers"), list)


def _norm_shape(raw: Any) -> tuple[int, ...]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"Expected non-empty shape list, got {raw!r}")
    return tuple(int(d) for d in raw)


def _rows_for_input(input_spec: Mapping[str, Any]) -> tuple[int, int | None]:
    """Return (total_rows, seq_len_if_2d_int) for a declared input tensor."""
    shape = _norm_shape(input_spec["shape"])
    dtype = str(input_spec.get("dtype", "float32")).lower()
    if len(shape) == 2 and dtype in ("int32", "int64", "uint32", "int"):
        return shape[0] * shape[1], shape[1]
    if len(shape) == 1:
        return shape[0], None
    return shape[0], None


def build_shape_tape_from_spec(
    spec: Mapping[str, Any],
    *,
    backward: bool = False,
    ids_override: Mapping[str, Any] | None = None,
    targets_override: Any = None,
) -> CompiledDeclarativeTape:
    """Compile a declarative JSON/TOML recipe dict onto a ``ShapeTape``.

    Parameters
    ----------
    spec:
        Dict with ``inputs``, ``layers`` (list of layer/block specs), optional
        ``loss``, and optional ``optimizer``.
    backward:
        If True and a ``loss`` is declared, run ``tape.backward(loss)`` so
        reverse-mode gradient nodes are populated on the returned ``ShapeTape``.
    ids_override:
        Optional mapping of input name -> 1D integer array of token IDs to bind
        on ``embedding`` ops (defaults to zero IDs of the declared length).
    targets_override:
        Optional 1D integer array of target class/token IDs for ``cross_entropy``.
    """
    if not is_declarative_graph_spec(spec):
        raise ValueError(
            "Declarative recipe must define a list of layers under 'layers'"
        )

    name = str(spec.get("name", "declarative-model"))
    raw_inputs = dict(spec.get("inputs") or {})
    if not raw_inputs:
        raise ValueError(f"Recipe {name!r} must declare at least one entry in 'inputs'")

    tape = ShapeTape()
    env: dict[str, str] = {}
    spatial: dict[str, int] = {}
    default_seq_len: int | None = None
    default_batch: int | None = None
    inferred_vocab: int | None = None
    inferred_hidden: int | None = None
    inferred_ffn: int | None = None
    inferred_heads: int | None = None
    inferred_kv_heads: int | None = None
    inferred_layers = 0
    inferred_enc_layers = 0
    inferred_src_seq_len: int | None = None
    inferred_dropout = 0.0
    inferred_channels: list[int] = []
    input_vocabs: dict[str, int] = {}
    target_classes: dict[str, int] = {}
    cur: str | None = None
    input_seq_lens: dict[str, int] = {}
    stage_boundaries: list[dict[str, Any]] = []

    # Declare continuous (float) inputs directly on the ShapeTape; keep integer
    # index inputs (tokens, targets) as metadata for embedding / cross_entropy.
    for inp_name, inp_meta in raw_inputs.items():
        if not isinstance(inp_meta, Mapping):
            raise ValueError(f"Input {inp_name!r} must be a mapping with 'shape'")
        shape = _norm_shape(inp_meta["shape"])
        dtype = str(inp_meta.get("dtype", "float32")).lower()
        if dtype in ("int32", "int64", "uint32", "int"):
            if len(shape) == 2:
                input_seq_lens[inp_name] = shape[1]
                if default_batch is None:
                    default_batch, default_seq_len = shape[0], shape[1]
                elif inp_name in ("src_tokens", "source", "src"):
                    inferred_src_seq_len = shape[1]
                else:
                    default_seq_len = shape[1]
            elif len(shape) == 1 and default_batch is None:
                default_batch = shape[0]
            continue
        if len(shape) == 4:
            # NCHW image input -> flattened (N, C*H*W) for Tape conv2d/pool2d
            n, c, h, w = shape
            if default_batch is None:
                default_batch = n
            spatial = {"channels": c, "height": h, "width": w}
            tid = tape.declare(inp_name, (n, c * h * w), dict(kind="zeros"))
        elif len(shape) == 2:
            if default_batch is None:
                default_batch = shape[0]
            tid = tape.declare(inp_name, shape, dict(kind="zeros"))
        else:
            raise ValueError(
                f"Float input {inp_name!r} must be rank-2 [N, D] or rank-4 [N, C, H, W], got {shape}"
            )
        env[inp_name] = tid
        if cur is None and inp_name != "targets":
            cur = tid

    tag_counter = [0]

    def _next_name(prefix: str, base: str | None, fallback: str) -> str:
        raw = base or fallback
        full = f"{prefix}{raw}" if prefix else raw
        if full not in tape.shapes:
            return full
        i = 0
        while f"{full}_{i}" in tape.shapes:
            i += 1
        return f"{full}_{i}"

    def _resolve_wire(alias: str, *, op_label: str) -> str:
        if alias not in env:
            raise ValueError(
                f"Layer {op_label!r} references undefined tensor wire {alias!r}; "
                f"available wires: {sorted(env)}"
            )
        return env[alias]

    def _bind_output(layer: Mapping[str, Any], op: str, tensor_id: str) -> None:
        alias = layer.get("as")
        if alias is None and op != "linear" and isinstance(layer.get("out"), str):
            alias = layer["out"]
        if alias is not None:
            env[str(alias)] = tensor_id

    def _emit_layers(layers: list[Mapping[str, Any]], *, prefix: str, current: str | None) -> str:
        nonlocal inferred_vocab, inferred_hidden, inferred_ffn, inferred_heads, inferred_kv_heads
        nonlocal inferred_layers, inferred_enc_layers, inferred_src_seq_len, inferred_dropout

        h = current
        for idx, layer in enumerate(layers):
            if not isinstance(layer, Mapping):
                raise ValueError(f"Layer entry must be a mapping, got {layer!r}")

            if "repeat" in layer:
                count = int(layer["repeat"])
                if count < 1:
                    raise ValueError(f"repeat must be >= 1, got {count}")
                sub_layers = layer.get("layers")
                if not isinstance(sub_layers, list) or not sub_layers:
                    raise ValueError("repeat block must define a non-empty 'layers' list")
                blk_prefix = str(layer.get("prefix", "l"))
                raw_in = layer.get("in", layer.get("inputs"))
                if isinstance(raw_in, str):
                    h = _resolve_wire(raw_in, op_label="repeat")
                if blk_prefix.startswith("e") and any(
                    isinstance(sl, Mapping) and sl.get("op") != "mha_causal"
                    for sl in sub_layers
                ):
                    inferred_enc_layers += count
                else:
                    inferred_layers += count
                for r in range(count):
                    h = _emit_layers(
                        sub_layers,
                        prefix=f"{prefix}{blk_prefix}{r}_",
                        current=h,
                    )
                    stage_boundaries.append(
                        {
                            "name": f"{prefix}{blk_prefix}{r}",
                            "node_index": len(tape.nodes),
                            "tensor": h,
                        }
                    )
                _bind_output(layer, "repeat", h)
                continue

            op = str(layer.get("op", "")).strip().lower()
            if not op:
                raise ValueError(f"Layer missing 'op' field: {layer!r}")
            lname = layer.get("name")

            # Optional named wire input selection (`in` or `inputs`)
            raw_in = layer.get("in", layer.get("inputs"))
            multi_inputs: list[str] | None = None
            if isinstance(raw_in, str):
                h = _resolve_wire(raw_in, op_label=op)
            elif isinstance(raw_in, (list, tuple)):
                multi_inputs = [_resolve_wire(str(a), op_label=op) for a in raw_in]
                if multi_inputs:
                    h = multi_inputs[0]

            if op == "stage_boundary":
                if h is None:
                    raise ValueError("stage_boundary requires an active input tensor")
                bname = str(lname or f"boundary_{len(stage_boundaries)}")
                stage_boundaries.append(
                    {
                        "name": bname,
                        "node_index": len(tape.nodes),
                        "tensor": h,
                    }
                )
                _bind_output(layer, op, h)
                continue

            if op == "residual":
                if h is None:
                    raise ValueError("residual block requires an active input tensor")
                sub_layers = layer.get("layers")
                if not isinstance(sub_layers, list) or not sub_layers:
                    raise ValueError("residual block must define a non-empty 'layers' list")
                h_in = h
                h_out = _emit_layers(sub_layers, prefix=prefix, current=h_in)
                h = tape.add(h_in, h_out)
                _bind_output(layer, op, h)
                continue

            if op == "parallel":
                if h is None:
                    raise ValueError("parallel block requires an active input tensor")
                branches = layer.get("branches")
                if not isinstance(branches, list) or len(branches) < 2:
                    raise ValueError("parallel block requires at least 2 branches")
                merge = str(layer.get("merge", "add")).strip().lower()
                h_in = h
                outs = [
                    _emit_layers(
                        branch,
                        prefix=f"{prefix}b{b_idx}_",
                        current=h_in,
                    )
                    for b_idx, branch in enumerate(branches)
                ]
                if merge == "add":
                    h = tape.add(outs[0], outs[1]) if len(outs) == 2 else tape.add_many(outs)
                elif merge == "mul":
                    h = outs[0]
                    for other in outs[1:]:
                        h = tape.mul(h, other)
                elif merge in ("concat", "concat_columns"):
                    h = tape.concat_columns(outs)
                else:
                    raise ValueError(
                        f"Unsupported parallel merge {merge!r}; supported: add, mul, concat"
                    )
                _bind_output(layer, op, h)
                continue

            if op == "embedding":
                inp_key = str(layer.get("input", "tokens"))
                if inp_key not in raw_inputs:
                    raise ValueError(f"embedding references undeclared input {inp_key!r}")
                vocab = int(layer["vocab"])
                dim = int(layer["dim"])
                inferred_vocab = vocab
                inferred_hidden = dim
                input_vocabs[inp_key] = vocab
                rows, seq_len = _rows_for_input(raw_inputs[inp_key])
                if seq_len is not None and inp_key in ("src_tokens", "source", "src"):
                    inferred_src_seq_len = seq_len
                tie = layer.get("tie")
                if tie is not None:
                    w = str(tie)
                    if w not in tape.shapes:
                        raise ValueError(
                            f"embedding tie={w!r} references undeclared parameter; "
                            f"declared parameters: {tape.parameters}"
                        )
                    if tape.shapes[w] != (vocab, dim):
                        raise ValueError(
                            f"embedding tie={w!r} shape {tape.shapes[w]} != {(vocab, dim)}"
                        )
                else:
                    w_name = _next_name(prefix, lname, "tok_emb")
                    w = tape.declare(
                        w_name,
                        (vocab, dim),
                        dict(kind="normal", std=1.0 / math.sqrt(dim)),
                        parameter=True,
                    )
                if ids_override and inp_key in ids_override:
                    ids = np.asarray(ids_override[inp_key], dtype=np.int64).ravel()
                else:
                    ids = np.zeros(rows, dtype=np.int64)
                h = tape.embedding(
                    w,
                    ids,
                    padding_idx=layer.get("padding_idx"),
                    input_name=inp_key,
                )
                _bind_output(layer, op, h)
                continue

            if op in ("add", "mul", "concat_columns"):
                if multi_inputs is None or len(multi_inputs) < 2:
                    raise ValueError(
                        f"Layer {op!r} requires at least 2 named inputs via 'in': [a, b, ...]"
                    )
                if op == "add":
                    h = (
                        tape.add(multi_inputs[0], multi_inputs[1])
                        if len(multi_inputs) == 2
                        else tape.add_many(multi_inputs)
                    )
                elif op == "mul":
                    h = multi_inputs[0]
                    for other in multi_inputs[1:]:
                        h = tape.mul(h, other)
                else:
                    h = tape.concat_columns(multi_inputs)
                _bind_output(layer, op, h)
                continue

            if op == "mha_cross":
                if multi_inputs is not None and len(multi_inputs) == 2:
                    q_in, kv_in = multi_inputs[0], multi_inputs[1]
                elif h is not None and layer.get("kv") is not None:
                    q_in = h
                    kv_in = _resolve_wire(str(layer["kv"]), op_label="mha_cross")
                else:
                    raise ValueError(
                        "mha_cross requires two inputs via 'in': [q_wire, kv_wire] (or active tensor + 'kv': kv_wire)"
                    )
                q_rows, d = tape.shapes[q_in]
                kv_rows, d_kv_in = tape.shapes[kv_in]
                heads = int(layer["heads"])
                if d % heads != 0:
                    raise ValueError(f"mha_cross hidden {d} not divisible by heads {heads}")
                kv_heads = int(layer.get("kv_heads") or heads)
                if kv_heads < 1 or heads % kv_heads != 0:
                    raise ValueError(
                        f"mha_cross heads ({heads}) must be divisible by kv_heads ({kv_heads})"
                    )
                batch = default_batch or 1
                seq_len = int(layer.get("seq_len") or (q_rows // batch) or q_rows)
                src_seq_len = int(
                    layer.get("src_seq_len")
                    or inferred_src_seq_len
                    or (kv_rows // batch)
                    or kv_rows
                )
                inferred_src_seq_len = src_seq_len
                inferred_heads = inferred_heads or heads
                inferred_kv_heads = inferred_kv_heads or kv_heads
                inferred_hidden = inferred_hidden or d
                head_dim = d // heads
                d_kv = kv_heads * head_dim
                base = lname or f"xattn{idx}"
                wq = tape.declare(
                    _next_name(prefix, f"{base}_wq", f"xattn{idx}_wq"),
                    (d, d),
                    dict(kind="normal", std=1.0 / math.sqrt(d)),
                    parameter=True,
                )
                wkv = tape.declare(
                    _next_name(prefix, f"{base}_wkv", f"xattn{idx}_wkv"),
                    (d_kv_in, 2 * d_kv),
                    dict(kind="normal", std=1.0 / math.sqrt(d_kv_in)),
                    parameter=True,
                )
                wo = tape.declare(
                    _next_name(prefix, f"{base}_wo", f"xattn{idx}_wo"),
                    (d, d),
                    dict(kind="normal", std=1.0 / math.sqrt(d)),
                    parameter=True,
                )
                q = tape.matmul(q_in, wq)
                kv = tape.matmul(kv_in, wkv)
                ctx = tape.mha_cross(
                    q,
                    kv,
                    seq_len=seq_len,
                    src_seq_len=src_seq_len,
                    head_dim=head_dim,
                    kv_heads=kv_heads,
                )
                h = tape.matmul(ctx, wo)
                drop = float(layer.get("dropout", 0.0))
                if drop > 0.0:
                    inferred_dropout = max(inferred_dropout, drop)
                    tag_counter[0] += 1
                    h = tape.dropout(h, prob=drop, tag=tag_counter[0], seed=1)
                _bind_output(layer, op, h)
                continue

            if h is None:
                raise ValueError(
                    f"Layer {op!r} has no input tensor (declare a float input or start with 'embedding')"
                )

            if op == "linear":
                in_dim = tape.shapes[h][1]
                out_dim = int(layer["out"])
                use_bias = bool(layer.get("bias", True))
                base = lname or f"linear{idx}"
                tie = layer.get("tie")
                if tie is not None:
                    w = str(tie)
                    if w not in tape.shapes:
                        raise ValueError(
                            f"linear tie={w!r} references undeclared parameter; "
                            f"declared parameters: {tape.parameters}"
                        )
                    w_shape = tape.shapes[w]
                    if w_shape == (in_dim, out_dim):
                        w_eff = w
                    elif w_shape == (out_dim, in_dim):
                        w_eff = tape.transpose(w)
                    else:
                        raise ValueError(
                            f"linear tie={w!r} shape {w_shape} incompatible with ({in_dim}, {out_dim})"
                        )
                else:
                    w_eff = tape.declare(
                        _next_name(prefix, f"{base}_w" if use_bias else base, f"linear{idx}_w"),
                        (in_dim, out_dim),
                        dict(kind="normal", std=1.0 / math.sqrt(in_dim)),
                        parameter=True,
                    )
                h = tape.matmul(h, w_eff)
                if use_bias:
                    b = tape.declare(
                        _next_name(prefix, f"{base}_b", f"linear{idx}_b"),
                        (1, out_dim),
                        dict(kind="zeros"),
                        parameter=True,
                    )
                    h = tape.add_bias(h, b)
                if inferred_hidden is not None and out_dim > inferred_hidden and out_dim != inferred_vocab:
                    inferred_ffn = max(inferred_ffn or 0, out_dim)
                _bind_output(layer, op, h)
                continue

            if op == "layer_norm":
                d = tape.shapes[h][1]
                eps = float(layer.get("eps", layer.get("epsilon", 1e-5)))
                base = lname or f"ln{idx}"
                g = tape.declare(
                    _next_name(prefix, f"{base}_g", f"ln{idx}_g"),
                    (1, d),
                    dict(kind="ones"),
                    parameter=True,
                )
                b = tape.declare(
                    _next_name(prefix, f"{base}_b", f"ln{idx}_b"),
                    (1, d),
                    dict(kind="zeros"),
                    parameter=True,
                )
                h = tape.layer_norm(h, g, b, epsilon=eps)
                _bind_output(layer, op, h)
                continue

            if op == "rms_norm":
                d = tape.shapes[h][1]
                eps = float(layer.get("eps", layer.get("epsilon", 1e-5)))
                base = lname or f"rmsnorm{idx}"
                w = tape.declare(
                    _next_name(prefix, f"{base}_w", f"rmsnorm{idx}_w"),
                    (1, d),
                    dict(kind="ones"),
                    parameter=True,
                )
                h = tape.rms_norm(h, w, epsilon=eps)
                _bind_output(layer, op, h)
                continue

            if op == "rope":
                rows, d = tape.shapes[h]
                heads = layer.get("heads")
                head_dim = int(layer["head_dim"]) if layer.get("head_dim") is not None else (
                    d // int(heads) if heads is not None else d
                )
                batch = default_batch or 1
                seq_len = int(layer.get("seq_len") or (rows // batch) or default_seq_len or rows)
                theta = float(layer.get("theta", 10000.0))
                h = tape.rope(h, seq_len=seq_len, head_dim=head_dim, theta=theta)
                _bind_output(layer, op, h)
                continue

            if op == "mha_causal":
                rows, d = tape.shapes[h]
                heads = int(layer["heads"])
                if d % heads != 0:
                    raise ValueError(f"mha_causal hidden {d} not divisible by heads {heads}")
                kv_heads = int(layer.get("kv_heads") or heads)
                if kv_heads < 1 or heads % kv_heads != 0:
                    raise ValueError(
                        f"mha_causal heads ({heads}) must be divisible by kv_heads ({kv_heads})"
                    )
                batch = default_batch or 1
                seq_len = int(layer.get("seq_len") or (rows // batch) or default_seq_len or rows)
                head_dim = d // heads
                d_kv = kv_heads * head_dim
                inferred_heads = heads
                inferred_kv_heads = kv_heads
                inferred_hidden = inferred_hidden or d
                base = lname or f"attn{idx}"
                rope_theta = layer.get("rope_theta")
                if rope_theta is not None:
                    theta_f = float(rope_theta)
                    if theta_f <= 0.0:
                        raise ValueError(f"mha_causal rope_theta must be positive, got {theta_f}")
                    wq = tape.declare(
                        _next_name(prefix, f"{base}_wq", f"attn{idx}_wq"),
                        (d, d),
                        dict(kind="normal", std=1.0 / math.sqrt(d)),
                        parameter=True,
                    )
                    wk = tape.declare(
                        _next_name(prefix, f"{base}_wk", f"attn{idx}_wk"),
                        (d, d_kv),
                        dict(kind="normal", std=1.0 / math.sqrt(d)),
                        parameter=True,
                    )
                    wv = tape.declare(
                        _next_name(prefix, f"{base}_wv", f"attn{idx}_wv"),
                        (d, d_kv),
                        dict(kind="normal", std=1.0 / math.sqrt(d)),
                        parameter=True,
                    )
                    q_proj = tape.rope(
                        tape.matmul(h, wq),
                        seq_len=seq_len,
                        head_dim=head_dim,
                        theta=theta_f,
                    )
                    k_proj = tape.rope(
                        tape.matmul(h, wk),
                        seq_len=seq_len,
                        head_dim=head_dim,
                        theta=theta_f,
                    )
                    v_proj = tape.matmul(h, wv)
                    qkv = tape.concat_columns([q_proj, k_proj, v_proj])
                else:
                    wqkv = tape.declare(
                        _next_name(prefix, f"{base}_wqkv", f"attn{idx}_wqkv"),
                        (d, d + 2 * d_kv),
                        dict(kind="normal", std=1.0 / math.sqrt(d)),
                        parameter=True,
                    )
                    qkv = tape.matmul(h, wqkv)
                wo = tape.declare(
                    _next_name(prefix, f"{base}_wo", f"attn{idx}_wo"),
                    (d, d),
                    dict(kind="normal", std=1.0 / math.sqrt(d)),
                    parameter=True,
                )
                ctx = tape.mha_causal(
                    qkv, seq_len=seq_len, head_dim=head_dim, kv_heads=kv_heads
                )
                h = tape.matmul(ctx, wo)
                drop = float(layer.get("dropout", 0.0))
                if drop > 0.0:
                    inferred_dropout = max(inferred_dropout, drop)
                    tag_counter[0] += 1
                    h = tape.dropout(h, prob=drop, tag=tag_counter[0], seed=1)
                _bind_output(layer, op, h)
                continue

            if op == "conv2d":
                in_c = int(layer.get("in_channels") or spatial.get("channels", 0))
                out_c = int(layer["out_channels"])
                height = int(layer.get("height") or spatial.get("height", 0))
                width = int(layer.get("width") or spatial.get("width", 0))
                if in_c < 1 or height < 1 or width < 1:
                    raise ValueError(
                        "conv2d requires in_channels, height, width (or a rank-4 image input)"
                    )
                base = lname or f"conv{idx}"
                w = tape.declare(
                    _next_name(prefix, f"{base}_w", f"conv{idx}_w"),
                    (out_c, in_c * 9),
                    dict(kind="normal", std=math.sqrt(2.0 / (in_c * 9))),
                    parameter=True,
                )
                b = tape.declare(
                    _next_name(prefix, f"{base}_b", f"conv{idx}_b"),
                    (1, out_c),
                    dict(kind="zeros"),
                    parameter=True,
                )
                h = tape.conv2d(h, w, b, channels=in_c, height=height, width=width)
                spatial["channels"] = out_c
                spatial["height"] = height
                spatial["width"] = width
                inferred_channels.append(out_c)
                _bind_output(layer, op, h)
                continue

            if op in ("maxpool2d", "avgpool2d"):
                c = int(layer.get("channels") or spatial.get("channels", 0))
                height = int(layer.get("height") or spatial.get("height", 0))
                width = int(layer.get("width") or spatial.get("width", 0))
                if c < 1 or height < 1 or width < 1:
                    raise ValueError(f"{op} requires channels, height, width")
                avg = op == "avgpool2d"
                h = tape.pool2d(h, channels=c, height=height, width=width, average=avg)
                spatial["channels"] = c
                spatial["height"] = 1 if avg else height // 2
                spatial["width"] = 1 if avg else width // 2
                _bind_output(layer, op, h)
                continue

            if op == "relu":
                h = tape.relu(h)
                _bind_output(layer, op, h)
                continue
            if op == "silu":
                h = tape.silu(h)
                _bind_output(layer, op, h)
                continue
            if op == "sigmoid":
                h = tape.sigmoid(h)
                _bind_output(layer, op, h)
                continue
            if op == "tanh":
                h = tape.tanh(h)
                _bind_output(layer, op, h)
                continue
            if op == "softmax":
                h = tape.softmax(h)
                _bind_output(layer, op, h)
                continue
            if op == "scale":
                h = tape.scale(h, float(layer["factor"]))
                _bind_output(layer, op, h)
                continue
            if op == "dropout":
                drop = float(layer.get("prob", 0.0))
                if drop > 0.0:
                    inferred_dropout = max(inferred_dropout, drop)
                    tag_counter[0] += 1
                    h = tape.dropout(
                        h,
                        prob=drop,
                        tag=int(layer.get("tag", tag_counter[0])),
                        seed=int(layer.get("seed", 1)),
                    )
                _bind_output(layer, op, h)
                continue

            raise ValueError(f"Unsupported declarative layer op {op!r} in recipe {name!r}")

        assert h is not None
        return h

    output_id = _emit_layers(list(spec["layers"]), prefix="", current=cur)

    # Optional explicit loss section (single dict or list of dicts for multi-loss DAGs)
    loss_spec_raw = spec.get("loss")
    loss_spec: dict[str, Any] | list[dict[str, Any]] | None
    if isinstance(loss_spec_raw, Mapping):
        loss_spec = dict(loss_spec_raw)
        loss_items = [loss_spec]
    elif isinstance(loss_spec_raw, list):
        loss_spec = [dict(item) for item in loss_spec_raw]
        loss_items = loss_spec
    else:
        loss_spec = None
        loss_items = []

    loss_id: str | None = None
    label_smoothing = 0.0

    def _emit_single_loss(ls: Mapping[str, Any]) -> str:
        nonlocal label_smoothing
        loss_op = str(ls.get("op", "")).strip().lower()
        src_wire = ls.get("input", ls.get("in"))
        pred_id = (
            _resolve_wire(str(src_wire), op_label=f"loss:{loss_op}")
            if src_wire is not None
            else output_id
        )
        if loss_op == "cross_entropy":
            tgt_key = str(ls.get("targets", "targets"))
            if targets_override is not None:
                targets = np.asarray(targets_override, dtype=np.int64).ravel()
            elif tgt_key in raw_inputs:
                t_rows, _ = _rows_for_input(raw_inputs[tgt_key])
                targets = np.zeros(t_rows, dtype=np.int64)
            else:
                targets = np.zeros(tape.shapes[pred_id][0], dtype=np.int64)
            ls_val = float(ls.get("label_smoothing", 0.0))
            label_smoothing = max(label_smoothing, ls_val)
            target_classes[tgt_key] = int(tape.shapes[pred_id][1])
            term = tape.cross_entropy(
                pred_id,
                targets,
                label_smoothing=ls_val,
                ignore_index=ls.get("ignore_index"),
                target_name=tgt_key,
            )
        elif loss_op == "mse":
            tgt_key = str(ls.get("targets", "targets"))
            if tgt_key in env:
                tgt_id = env[tgt_key]
            else:
                tgt_id = tape.declare(
                    tgt_key, tape.shapes[pred_id], dict(kind="zeros")
                )
                env[tgt_key] = tgt_id
            neg_tgt = tape.scale(tgt_id, -1.0)
            diff = tape.add(pred_id, neg_tgt)
            sq = tape.mul(diff, diff)
            rows, cols = tape.shapes[pred_id]
            term = tape.scale(tape.sum(sq), 1.0 / float(rows * cols))
        elif loss_op == "sum":
            term = tape.sum(pred_id)
        else:
            raise ValueError(
                f"Unsupported loss op {loss_op!r} in recipe {name!r}; "
                "supported: cross_entropy, mse, sum"
            )
        weight = float(ls.get("weight", 1.0))
        if weight != 1.0:
            term = tape.scale(term, weight)
        return term

    if loss_items:
        loss_terms = [_emit_single_loss(item) for item in loss_items]
        if len(loss_terms) == 1:
            loss_id = loss_terms[0]
        elif len(loss_terms) == 2:
            loss_id = tape.add(loss_terms[0], loss_terms[1])
        else:
            loss_id = tape.add_many(loss_terms)

        if backward:
            tape.backward(loss_id)

    opt_raw = spec.get("optimizer")
    optimizer_spec = dict(opt_raw) if isinstance(opt_raw, Mapping) else {"kind": "adam", "lr": 1e-3}

    summary: dict[str, Any] = {
        "name": name,
        "layers": inferred_layers,
        "enc_layers": inferred_enc_layers,
        "hidden": inferred_hidden,
        "ffn": inferred_ffn,
        "heads": inferred_heads,
        "kv_heads": inferred_kv_heads,
        "vocab": inferred_vocab,
        "batch": default_batch,
        "seq_len": default_seq_len,
        "src_seq_len": inferred_src_seq_len or 0,
        "dropout": inferred_dropout,
        "label_smoothing": label_smoothing,
        "channels": inferred_channels,
        "input_vocabs": input_vocabs,
        "target_classes": target_classes,
        "num_parameters": sum(
            int(math.prod(tape.shapes[p])) for p in tape.parameters
        ),
        "num_nodes": len(tape.nodes),
    }
    if "num_microbatches" in spec:
        summary["num_microbatches"] = int(spec["num_microbatches"])
    if "dataset" in spec:
        summary["dataset"] = str(spec["dataset"])

    return CompiledDeclarativeTape(
        name=name,
        tape=tape,
        output=output_id,
        loss=loss_id,
        parameters=tuple(tape.parameters),
        inputs={k: dict(v) for k, v in raw_inputs.items()},
        loss_spec=loss_spec,
        optimizer_spec=optimizer_spec,
        summary=summary,
        wires=dict(env),
        stage_boundaries=tuple(stage_boundaries),
    )


def init_weights_from_tape(
    compiled: CompiledDeclarativeTape,
    *,
    seed: int = 2026,
    dtype: Any = np.float32,
) -> dict[str, np.ndarray]:
    """Deterministically initialize all parameters declared on a ``CompiledDeclarativeTape``."""
    rng = np.random.default_rng(seed)
    weights: dict[str, np.ndarray] = {}
    for p in compiled.parameters:
        meta = compiled.tape.values[p]
        shape = tuple(meta["shape"])
        kind = meta.get("kind", "normal")
        if kind == "ones":
            arr = np.ones(shape, dtype=dtype)
        elif kind == "zeros":
            arr = np.zeros(shape, dtype=dtype)
        elif kind == "uniform":
            bound = float(meta.get("bound", 0.05))
            arr = rng.uniform(-bound, bound, shape).astype(dtype)
        else:
            std = float(meta.get("std", 0.02))
            arr = rng.normal(0.0, std, shape).astype(dtype)
        weights[p] = arr
    return weights


def lower_shape_tape_to_step_plan(
    compiled: CompiledDeclarativeTape,
    *,
    seed: int = 2026,
    dtype: Any = np.float32,
):
    """Lower any differentiable ``CompiledDeclarativeTape`` directly to a native ``StepPlan``.

    Produces a whole-tensor ``Task`` DAG (forward + reverse-mode backward +
    AdamW / Muon / SGD optimizer updates) ready for ``NativeTrainingExecutor``
    (Metal, Vulkan, ROCm/HIP) or CPU ``execute_plan``.
    """
    from ygaraty.compiler.graph.optimizer import append_whole_tensor_optimizer
    from ygaraty.compiler.graph.tasks import Input as TaskInput
    from ygaraty.compiler.graph.tasks import StepPlan, Task

    if compiled.loss is None:
        raise ValueError(
            f"Recipe {compiled.name!r} has no 'loss' and cannot be lowered to a training StepPlan"
        )

    tape = compiled.tape
    if tape.loss is None:
        tape.backward(compiled.loss, input_gradients=False)

    tasks: list[Task] = [
        Task(
            node.id,
            node.op,
            [TaskInput(inp) for inp in node.inputs],
            tuple(node.shape),
            dict(node.attrs),
        )
        for node in tape.nodes
    ]

    weights = init_weights_from_tape(compiled, seed=seed, dtype=dtype)
    param_set = set(compiled.parameters)
    constants: dict[str, np.ndarray] = {}
    for name, meta in tape.values.items():
        if name in param_set:
            continue
        if isinstance(meta, Mapping) and meta.get("kind") == "constant":
            constants[name] = np.asarray(meta["data"], dtype=dtype)
        elif isinstance(meta, Mapping) and "shape" in meta:
            constants[name] = np.zeros(tuple(meta["shape"]), dtype=dtype)

    parameters = {p: p for p in compiled.parameters}
    grads = {p: tape.gradients[p] for p in compiled.parameters if p in tape.gradients}

    opt = compiled.optimizer_spec or {}
    opt_kind = str(opt.get("kind", opt.get("optimizer", "adam"))).strip().lower()
    if opt_kind == "adamw":
        opt_kind = "adam"
    lr = float(opt.get("lr", opt.get("learning_rate", 1e-3)))
    weight_decay = float(opt.get("weight_decay", 0.0))
    clip_norm = float(opt.get("clip_norm", 0.0))
    muon_lr_mult = float(opt.get("muon_lr_mult", 20.0))
    muon_momentum = float(opt.get("muon_momentum", 0.95))
    muon_ns_steps = int(opt.get("muon_ns_steps", opt.get("muon_steps", 5)))

    raw_state_params = {
        "m": {p: f"adam_m_{p}" for p in compiled.parameters},
        "v": {p: f"adam_v_{p}" for p in compiled.parameters},
    }
    updates = append_whole_tensor_optimizer(
        tasks,
        {p: weights[p].shape for p in compiled.parameters},
        parameters,
        raw_state_params,
        grads,
        learning_rate=lr,
        optimizer=opt_kind,
        beta1=float(opt.get("beta1", 0.9)),
        beta2=float(opt.get("beta2", 0.98)),
        epsilon=float(opt.get("epsilon", 1e-8)),
        weight_decay=weight_decay,
        clip_norm=clip_norm,
        step=1,
        muon_momentum=muon_momentum,
        muon_ns_steps=muon_ns_steps,
        muon_lr_mult=muon_lr_mult,
    )

    state_parameters = {
        kind: {
            p: sid
            for p, sid in raw_state_params[kind].items()
            if sid in updates
        }
        for kind in ("m", "v")
    }
    moments = {
        kind: {p: np.zeros_like(weights[p]) for p in state_parameters[kind]}
        for kind in ("m", "v")
    }
    plan = StepPlan(
        tasks,
        constants,
        parameters,
        updates,
        compiled.loss,
        1,
        state_parameters,
    )
    return plan, weights, moments

