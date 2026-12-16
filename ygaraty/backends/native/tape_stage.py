"""Compile one quantized Qwen3.5 session assignment to a native Metal Tape image."""

from ygaraty.backends.webgpu.checkpoints.gguf_remote import GGML_TYPES
from ygaraty.compiler.kernel_registry import DENSE_GEMV, link_stage_image
from ygaraty.compiler.stage_ir import _ceildiv
from ygaraty.compiler.tape_inference import lower_tape_to_stage_ir
from ygaraty.models.qwen import build_qwen35_tape


_BLOCK = {kind: (count, size) for kind, count, size in GGML_TYPES.values()}


def _row_bytes(kind, cols):
    block, size = _BLOCK[kind]
    if cols <= 0 or cols % block:
        raise ValueError(f"Invalid {kind} row width {cols}")
    return cols // block * size


def add_admission(builder, recipe):
    builder.data["cases"] = recipe["cases"]
    for i, case in enumerate(recipe["cases"]):
        rows, cols = case["shape"]
        n = case["tokens"]
        if not (1 <= rows <= 4096 and 1 <= cols <= 32768 and 1 <= n <= 64
                and case["row_bytes"] == _row_bytes(case["kind"], cols)):
            raise ValueError("Invalid native admission matrix")
        w, x, y = [f"admission_{i}_{key}" for key in ("w", "x", "y")]
        builder.buffer(w, rows * case["row_bytes"], test=case["file"])
        builder.buffer(x, n * cols * 4, test=case["x"])
        output = builder.buffer(y, n * rows * 4)
        program = []
        builder.begin_batch(program)
        builder.emit_dispatch(DENSE_GEMV[case["kind"]], [w, x, y], (_ceildiv(rows, 4), n, 1),
                              push=[rows, cols, case["row_bytes"], n, 0, 0, 0, 0])
        builder.data["tests"].append(dict(program=program, output=output, bytes=n*rows*4))
    size = recipe["half_bytes"]
    if size % 8:
        raise ValueError("Invalid half conversion fixture size")
    builder.buffer("half_input", size, test=recipe["f16"])
    bits = builder.buffer("half_bits", size//2)
    back = builder.buffer("half_back", size)
    program = []
    builder.begin_batch(program)
    builder.emit_dispatch("q35_half_check", ["half_input", "half_bits", "half_back"],
                          (_ceildiv(size//4, 128), 1, 1), push=[size//4, 0, 0, 0])
    builder.data.update(f16=dict(program=program, file=recipe["f16"], bytes=size,
                                 bits=bits, back=back), testBuffers=len(builder.data["buffers"]))


def compile_session_image(recipe, *, backend="metal", projection_tile=None, tensor_prefill=False,
                          local_gguf=None, verify_drafts=0):
    if backend not in ("metal", "vulkan"):
        raise ValueError(f"Unsupported native Tape backend: {backend!r}")
    stage = recipe["stage"]
    manifest = stage["manifest"]
    cfg = manifest["config"]
    fixture = stage["fixture"]
    sections = {}
    tensors = {}

    def add(name, parts):
        first = parts[0]
        rows = 0
        for part in parts:
            shape = part["shape"]
            if (not shape or min(shape) <= 0 or part["kind"] != first["kind"]
                    or shape[1:] != first["shape"][1:] or part.get("first", rows) != rows):
                raise ValueError(f"Inconsistent tensor parts for {name}")
            row = _row_bytes(part["kind"], shape[-1])
            length = row * (shape[0] if len(shape) == 2 else 1)
            if len(shape) > 2 or recipe["files"][part["file"]]["length"] != length:
                raise ValueError(f"Invalid tensor length for {name}")
            rows += shape[0]
        size = sum(recipe["files"][t["file"]]["length"] for t in parts)
        tensors[name] = dict(kind=first["kind"], shape=[rows, *first["shape"][1:]], nbytes=size)
        sections[name] = [t["file"] for t in parts]

    total_layers = cfg["layers"]
    first, last = stage.get("layers") or [0, total_layers]
    is_inkling2 = cfg.get("family") == "inkling2"
    if is_inkling2:
        from ygaraty.models.inkling2_tape import lower_inkling2_to_stage_ir

        for tname, info in manifest["tensors"].items():
            tensors[tname] = dict(kind=info["kind"], shape=list(info["shape"]), nbytes=int(info["bytes"]))
            sections[tname] = [info["file"]]
        model = dict(config=dict(cfg), tensors=tensors)
        capacity = fixture["max_positions"]
        ir = lower_inkling2_to_stage_ir(
            model,
            first=first,
            last=last,
            context=capacity,
            admission=recipe,
            sections=sections,
        )
        is_moe = False
        is_bienenelfe = False
        config = dict(cfg)
    else:
        if first == 0 and manifest.get("embed"):
            add("token_embd.weight", manifest["embed"]["chunks"])
        head_info = manifest.get("head") or {}
        if last == total_layers and head_info:
            if not head_info.get("shared_embedding"):
                add("output.weight", head_info["chunks"])
            add("output_norm.weight", [head_info["norm"]])
        for layer in manifest["layers"]:
            grouped_exps = {}
            for name, info in layer["tensors"].items():
                if cfg.get("family") in ("qwen3moe", "kolibri1", "bienenelfe1") and name.startswith(("ffn_gate_exps.", "ffn_up_exps.", "ffn_down_exps.")):
                    parts_tok = name.split(".")
                    if len(parts_tok) == 3 and parts_tok[1].isdigit() and parts_tok[2] == "weight":
                        grouped_exps.setdefault(parts_tok[0], []).append((int(parts_tok[1]), info))
                        continue
                add(f"blk.{layer['index']}.{name}", [info])
            for kind_prefix, indexed_parts in grouped_exps.items():
                ordered = [p for _, p in sorted(indexed_parts, key=lambda x: x[0])]
                full_name = f"blk.{layer['index']}.{kind_prefix}.weight"
                add(full_name, ordered)
                flat_rows, cols = tensors[full_name]["shape"]
                experts = int(cfg["experts"])
                tensors[full_name]["shape"] = [experts, flat_rows // experts, cols]

        is_bienenelfe = cfg.get("family") in ("kolibri1", "bienenelfe1")
        is_moe = cfg.get("family") == "qwen3moe"
        if is_bienenelfe:
            from ygaraty.models.bienenelfe_tape import build_bienenelfe_tape
            config = dict(
                cfg,
                family="bienenelfe1",
                hc=1,
                rope_base=float(cfg.get("rope_theta", cfg.get("rope_base", 2000.0))),
                rotary=int(cfg.get("rotary", cfg.get("head_dim", 128))),
                tied_embeddings=bool(head_info.get("shared_embedding", cfg.get("tied_embeddings", False))),
                recurrent=[False] * total_layers,
            )
            model = dict(config=config, tensors=tensors)
            capacity = fixture["max_positions"]
            can_tensor = False
            tile_width = None
            tape = build_bienenelfe_tape(
                model,
                first,
                last,
                context=capacity,
                fold_rms_norm=True,
            )
            v_drafts = 0
        elif is_moe:
            from ygaraty.models.qwen import build_qwen3moe_tape
            config = dict(
                cfg,
                family="qwen3moe",
                hc=1,
                rope_base=float(cfg.get("rope_theta", cfg.get("rope_base", 10000000.0))),
                rotary=int(cfg.get("rotary", cfg.get("head_dim", 128))),
                tied_embeddings=bool(head_info.get("shared_embedding", cfg.get("tied_embeddings", False))),
                recurrent=[False] * total_layers,
            )
            model = dict(config=config, tensors=tensors)
            capacity = fixture["max_positions"]
            can_tensor = bool(tensor_prefill and backend in ("metal", "vulkan"))
            default_tile = 512 if (can_tensor and backend == "metal") else (256 if can_tensor else None)
            tile_width = projection_tile or default_tile
            tape = build_qwen3moe_tape(
                model,
                first,
                last,
                context=capacity,
                fold_rms_norm=True,
            )
            v_drafts = 0
        else:
            from ..webgpu.memory import qwen_geometry
            geometry = qwen_geometry(cfg)
            recurrent_by_idx = {l["index"]: l["type"] == "linear" for l in manifest["layers"]}
            config = dict(cfg, family="qwen35", hc=1, heads=geometry["heads"],
                          kv_heads=geometry["kv_heads"], head_dim=256, dh=128,
                          kh=cfg.get("linear_k_heads", 16), vh=geometry["linear_v"], kernel=4,
                          tied_embeddings=bool(head_info.get("shared_embedding", cfg.get("tied_embeddings", False))),
                          recurrent=[recurrent_by_idx.get(i, (i % 4) != 3) for i in range(total_layers)])
            model = dict(config=config, tensors=tensors)
            capacity = fixture["max_positions"]
            can_tensor = bool(tensor_prefill and backend in ("metal", "vulkan"))
            tile_width = projection_tile
            if can_tensor and tile_width is None and recipe.get("stages", 1) > 1:
                max_tok = int(fixture["max_tokens"])
                tile_width = next((w for w in (32, 64, 128, 256, 512) if w >= max_tok), 512)
            fuse_decode = bool(
                (can_tensor or not tensor_prefill)
                and config["hidden"] >= 1024
                and config["hidden"] <= 5120
                and config["hidden"] % 256 == 0
                and config["intermediate"] % 256 == 0
            )
            tape = build_qwen35_tape(
                model,
                first,
                last,
                context=capacity,
                fuse_projections=fuse_decode,
                fold_rms_norm=fuse_decode,
            )
            draft_cfg = fixture.get("draft") or {}
            v_drafts = int(verify_drafts or draft_cfg.get("k", 0))
        ir = lower_tape_to_stage_ir(tape, model, first=first, last=last, context=capacity,
                                    admission=recipe, tile_attention=True, projection_tile=tile_width,
                                    tensor_prefill=can_tensor, verify_drafts=v_drafts)
    if last < total_layers and fixture["max_tokens"] > 1:
        x_buf = ir["buffers"][ir["x"]]
        wire_hidden = ir.get("hidden", config["hidden"])
        x_buf["size"] = max(x_buf["size"], fixture["max_tokens"] * wire_hidden * 4)
    if local_gguf is not None:
        import hashlib
        from pathlib import Path
        from ygaraty.models.bienenelfe_tape import inspect_bienenelfe_gguf
        from ygaraty.models.inkling2_tape import inspect_inkling2_gguf
        from ygaraty.models.qwen import inspect_qwen3moe_gguf, inspect_qwen35_gguf

        gguf_path = Path(local_gguf).expanduser().resolve()
        if is_inkling2:
            inspector = inspect_inkling2_gguf
        elif is_bienenelfe:
            inspector = inspect_bienenelfe_gguf
        elif is_moe:
            inspector = inspect_qwen3moe_gguf
        else:
            inspector = inspect_qwen35_gguf
        gguf_tensors = inspector(gguf_path)["tensors"]
        with gguf_path.open("rb") as handle:
            for buffer in ir["buffers"]:
                if "gguf" not in buffer:
                    continue
                tname = buffer["gguf"]["tensor"]
                ginfo = gguf_tensors.get(tname)
                parts = sections[tname]
                total = sum(recipe["files"][p]["length"] for p in parts)
                if ginfo is None or ginfo["nbytes"] != total:
                    raise ValueError(f"Local GGUF tensor mismatch for {tname}")
                cursor = ginfo["offset"]
                for p in parts:
                    spec = recipe["files"][p]
                    handle.seek(cursor)
                    chunk = handle.read(spec["length"])
                    if len(chunk) != spec["length"] or hashlib.sha256(chunk).hexdigest() != spec["sha256"]:
                        raise ValueError(f"Local GGUF SHA-256 mismatch for {tname} ({p})")
                    cursor += spec["length"]
                buffer["gguf"] = dict(
                    tensor=tname,
                    shard=int(ginfo.get("shard", 0)),
                    path=str(gguf_path),
                    offset=ginfo["offset"],
                    length=total,
                )
    else:
        for buffer in ir["buffers"]:
            if "gguf" in buffer:
                buffer["files"] = sections[buffer.pop("gguf")["tensor"]]
    image = link_stage_image(ir, target=backend, compile_spirv=(backend == "vulkan"))
    if backend == "vulkan" and any("spirv" not in s for s in image["shaders"]):
        raise ValueError("Vulkan Tape compilation requires glslc to emit SPIR-V")
    image.update(files=recipe["files"], manifest=manifest, serialChunk=fixture["max_tokens"])
    if recipe.get("stages", 1) > 1:
        image.update(range=[first, last], stages=recipe["stages"])
    return image
