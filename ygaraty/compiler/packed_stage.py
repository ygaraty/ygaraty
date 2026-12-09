"""Compile resident dispatch programs for packed Qwen and S5 assignments."""

import struct
from pathlib import Path

SHADERS = Path(__file__).with_name("qwen9b_wgsl")
RMS_EPSILON_BITS = struct.unpack("<I", struct.pack("<f", 1e-6))[0]
CONFIG = dict(
    hidden=4096,
    intermediate=12288,
    layers=32,
    attention_heads=16,
    attention_kv_heads=4,
    linear_k_heads=16,
    linear_v_heads=32,
    tied_embeddings=False,
)


# Shapes are part of the ABI of the specialized shaders. Route other packings
# through the general recorder until they have their own lowering.
COMMON = {
    "attn_norm.weight": (4096,),
    "post_attention_norm.weight": (4096,),
    "ffn_gate.weight": (12288, 4096),
    "ffn_up.weight": (12288, 4096),
    "ffn_down.weight": (4096, 12288),
}
LAYER_SHAPES = {
    "linear": {
        **COMMON,
        "attn_gate.weight": (4096, 4096),
        "attn_qkv.weight": (8192, 4096),
        "ssm_a": (32,),
        "ssm_dt.bias": (32,),
        "ssm_alpha.weight": (32, 4096),
        "ssm_beta.weight": (32, 4096),
        "ssm_conv1d.weight": (8192, 4),
        "ssm_norm.weight": (128,),
        "ssm_out.weight": (4096, 4096),
    },
    "full": {
        **COMMON,
        "attn_k.weight": (1024, 4096),
        "attn_v.weight": (1024, 4096),
        "attn_k_norm.weight": (256,),
        "attn_q_norm.weight": (256,),
        "attn_q.weight": (8192, 4096),
        "attn_output.weight": (4096, 4096),
    },
}


def supports(stage, count):
    m, f = stage["manifest"], stage["fixture"]
    hidden = m["config"]["hidden"]
    s5 = hidden == 2560
    config = dict(
        hidden=2560, intermediate=9216, layers=32, tied_embeddings=True
    )
    if (
        m["config"] != (config if s5 else CONFIG)
        or not m["layers"]
        or count > 1
        and f["wire"] != "f32"
        or m.get("plan", {}).get("family") != "qwen35"
        or f["kv"] != "f16"
        or not 1 <= f["max_tokens"] <= min(64, f["max_positions"])
        or f["max_positions"] > (16384 if s5 else 512)
    ):
        return False
    indices = [layer["index"] for layer in m["layers"]]
    if (
        indices != list(range(indices[0], indices[-1] + 1))
        or stage["layers"] != [indices[0], indices[-1] + 1]
        or not 0 <= indices[0] <= indices[-1] < 32
        or bool(m.get("embed")) != (indices[0] == 0)
        or bool(m.get("head")) != (indices[-1] == 31)
        or count == 1
        and len(indices) != 32
    ):
        return False
    for layer in m["layers"]:
        shapes = LAYER_SHAPES.get(layer["type"], {})
        if shapes.keys() != layer["tensors"].keys():
            return False
        for role, shape in shapes.items():
            t = layer["tensors"][role]
            floating = len(shape) == 1 or role == "ssm_conv1d.weight"
            if s5:
                # The residual and MLP dimensions change. Attention and SSM
                # dimensions stay fixed, including the SSM output input width.
                if role in ("attn_norm.weight", "post_attention_norm.weight"):
                    shape = (hidden,)
                elif not floating:
                    rows, cols = shape
                    rows = {
                        "ssm_out.weight": hidden,
                        "attn_output.weight": hidden,
                        "ffn_down.weight": hidden,
                        "ffn_up.weight": 9216,
                        "ffn_gate.weight": 9216,
                    }.get(role, rows)
                    cols = (
                        4096
                        if role in ("ssm_out.weight", "attn_output.weight")
                        else (9216 if role == "ffn_down.weight" else hidden)
                    )
                    shape = (rows, cols)
            kinds = (
                {"F32": 4 * shape[-1]}
                if floating
                else (
                    {
                        "Q4_K": shape[-1] // 256 * 144,
                        "Q6_K": shape[-1] // 256 * 210,
                    }
                    if s5
                    else {"Q4_0": shape[-1] // 32 * 18}
                )
            )
            if (
                tuple(t["shape"]) != shape
                or kinds.get(t["kind"]) != t["row_bytes"]
            ):
                return False
    return all(
        c["kind"] == ("Q6_K" if s5 else "Q8_0")
        and c["shape"][1] == hidden
        and c["row_bytes"] == (2100 if s5 else 4352)
        for part in ("embed", "head")
        for c in (m.get(part) or {}).get("chunks", [])
    )


def ceildiv(x, y):
    return (x + y - 1) // y


class Image:
    def __init__(self, manifest, cases, shaders, half_bytes):
        self.data = dict(
            format=1,
            manifest=manifest,
            cases=cases,
            files={},
            buffers=[],
            shaders=[],
            bindings=[],
            tests=[],
            programs=[],
            pool=0,
            reset=[],
        )
        self.sources = {
            p.stem: p.read_text() for p in SHADERS.glob("[a-z]*.wgsl")
        }
        self.sources["conversion"] = self.sources["conversion"].replace(
            "{{pairs}}", str(half_bytes // 8)
        )
        self.sources.update(shaders)
        self.hidden = manifest["config"]["hidden"]
        self.intermediate = manifest["config"]["intermediate"]
        self.tensors = {}
        self.names = {}
        self.shader_ids = {}
        self.binding_ids = {}
        self.buffer("uniform", 1 << 20, usage=72)

    def buffer(self, name, size, usage=140, **extra):
        buffers = self.data["buffers"]
        self.names[name] = len(buffers)
        buffers.append(
            dict(
                id=len(buffers),
                size=max(16, 16 * ceildiv(size, 16)),
                usage=usage,
                **extra,
            )
        )
        return self.names[name]

    def gguf_buffer(self, name, *, shard, path, tensor, offset, length, quant, usage=140):
        """Declare a buffer backed by a direct GGUF tensor slice (upgrades image to format 2)."""
        self.data["format"] = max(self.data.get("format", 1), 2)
        return self.buffer(
            name,
            length,
            usage=usage,
            gguf=dict(
                shard=int(shard),
                path=str(path),
                tensor=str(tensor),
                offset=int(offset),
                length=int(length),
                quant=str(quant),
            ),
        )

    def begin(self, program):
        self.batch = dict(commands=[], words=[], positions=[])
        program.append(self.batch)

    def emit(self, kernel, names, x, y=1, uniform=(), position=None):
        if kernel not in self.shader_ids:
            self.shader_ids[kernel] = len(self.data["shaders"])
            self.data["shaders"].append(self.sources[kernel])
        entries = []
        for name in names:
            idx = self.names[name]
            entries.extend((idx, 0, self.data["buffers"][idx]["size"]))
        if uniform:
            words = self.batch["words"]
            offset = len(words)
            if position is not None:
                self.batch["positions"].append(offset + position)
            entries.extend((0, offset * 4, ceildiv(len(uniform), 4) * 16))
            words.extend(uniform)
            words.extend([0] * (-len(words) % 64))
        descriptor = (self.shader_ids[kernel], tuple(entries))
        if descriptor not in self.binding_ids:
            self.binding_ids[descriptor] = len(self.data["bindings"])
            self.data["bindings"].append([descriptor[0], entries])
        self.batch["commands"].append([self.binding_ids[descriptor], x, y, 1])

    def norm(
        self,
        src,
        weight,
        dest,
        n,
        width=4096,
        heads=1,
        in_stride=4096,
        head_stride=4096,
        out_stride=4096,
        gate=None,
        offset=0,
    ):
        self.emit(
            "norm",
            [src, weight, gate or weight, dest],
            heads * n,
            uniform=[
                width,
                heads,
                in_stride,
                head_stride,
                out_stride,
                width,
                4096 if gate else 0,
                width,
                offset,
                0,
                0,
                int(bool(gate)),
                RMS_EPSILON_BITS,
            ],
        )

    def projection(
        self,
        w,
        src,
        dst,
        n,
        *,
        stride=None,
        offset=0,
        add=0,
        row_base=0,
        forced=None,
        decode_head=False,
    ):
        tensor = self.tensors[w]
        rows, cols = tensor["shape"]
        kind = tensor["kind"]
        if kind == "Q4_0":
            kernel, tile_rows, tile_tokens = "matmul", 1, 8
        elif kind == "Q8_0":
            kernel = "matvecC16x4" if n == 1 else "matvecB16x4x8"
            tile_rows, tile_tokens = 4, 8
        elif n <= 4 or forced == "matvec":
            kernel, tile_rows, tile_tokens = (
                ("matvec1", 4, 1) if n == 1 else ("matvec4", 4, 4)
            )
        elif n >= 16:
            kernel, tile_rows, tile_tokens = "gemm64x64_4x8", 64, 64
        else:
            kernel, tile_rows, tile_tokens = "tiled", 16, 16
        name = f"{kernel}_{kind}"
        if decode_head and "s5_q6_head" in self.sources:
            name = "s5_q6_head"
        elif (
            n == 1
            and w.endswith(".ffn_down.weight")
            and f"s5_down_{kind.lower()}" in self.sources
        ):
            name = f"s5_down_{kind.lower()}"
        self.emit(
            name,
            [w, src, dst],
            ceildiv(rows, tile_rows),
            ceildiv(n, tile_tokens),
            [
                rows,
                cols,
                n,
                tensor["row_bytes"],
                cols,
                0,
                stride or rows,
                offset,
                add,
                row_base,
                0,
                0,
            ],
        )

    def residual_norm(self, weight, n, offset=0):
        h = self.hidden
        self.norm("x", weight, "h", n, h, 1, h, h, h, offset=offset)

    def layer(self, layer, n, capacity):
        prefix = f"L{layer['index']}."

        def weight(role):
            return prefix + role + ".weight"

        self.residual_norm(weight("attn_norm"), n)
        if layer["type"] == "linear":
            roles = ["attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta"]
            if n == 1 and "q4DeltaShader" in self.sources:
                self.emit(
                    "q4DeltaShader",
                    [*map(weight, roles), "h", "big", "z", "ab"],
                    4128,
                )
            else:
                for role, dst, stride, offset in zip(
                    roles,
                    ["big", "z", "ab", "ab"],
                    [8192, 4096, 64, 64],
                    [0, 0, 0, 32],
                ):
                    self.projection(
                        weight(role),
                        "h",
                        dst,
                        n,
                        stride=stride,
                        offset=offset,
                    )
            state = prefix + "convState"
            self.emit(
                "conv",
                ["big", prefix + "conv", state, "big2"],
                32,
                n,
                [n, 8192],
            )
            self.emit("conv_state", ["big", state], 32, uniform=[n, 8192])
            self.emit(
                "delta",
                ["big2", "ab", prefix + "head", prefix + "S", "mid"],
                32,
                uniform=[n],
            )
            self.norm(
                "mid", weight("ssm_norm"), "h", n, 128, 32, 4096, 128, gate="z"
            )
            output, kernel, groups = "ssm_out", "q4DeltaOutShader", 4096
        else:
            if n == 1 and "q4QueryShader" in self.sources:
                self.emit(
                    "q4QueryShader", [weight("attn_q"), "h", "big"], 4096
                )
            else:
                self.projection(weight("attn_q"), "h", "big", n)
            if n == 1 and "q4AttentionKvShader" in self.sources:
                self.emit(
                    "q4AttentionKvShader",
                    [weight("attn_k"), weight("attn_v"), "h", "k", "v"],
                    512,
                )
            else:
                for role, dst in [("attn_k", "k"), ("attn_v", "v")]:
                    self.projection(weight(role), "h", dst, n)
            self.norm(
                "big", weight("attn_q_norm"), "mid", n, 256, 16, 8192, 512
            )
            self.norm(
                "k", weight("attn_k_norm"), "kn", n, 256, 4, 1024, 256, 1024
            )
            for dst, heads in [("mid", 16), ("kn", 4)]:
                self.emit(
                    "rope",
                    [dst, "invFreq"],
                    n * heads,
                    uniform=[n, heads, heads * 256, 256, 0],
                    position=4,
                )
            for src, dst in [("kn", "K"), ("v", "V")]:
                self.emit(
                    "store_f16",
                    [src, prefix + dst],
                    2,
                    n,
                    [n, 0, capacity],
                    position=1,
                )
            command = len(self.batch["commands"])
            word = len(self.batch["words"])
            self.emit(
                "attention_f16",
                ["mid", prefix + "K", prefix + "V", "part", "ml"],
                4 * n,
                uniform=[n, 0, 1, capacity],
                position=1,
            )
            self.emit(
                "combine", ["part", "ml", "big", "h"], 16 * n, uniform=[n, 1]
            )
            if capacity > 512:
                self.batch.setdefault("attentionSplits", []).append(
                    dict(
                        command=command,
                        tokens=n,
                        tile=512,
                        splitsWord=word + 2,
                        combineWord=word + 65,
                    )
                )
            output, kernel, groups = (
                "attn_output",
                "q4AttentionOutShader",
                2048,
            )
        if n == 1 and kernel in self.sources:
            self.emit(kernel, [weight(output), "h", "x"], groups)
        else:
            self.projection(weight(output), "h", "x", n, add=1)
        self.residual_norm(weight("post_attention_norm"), n)
        gate = [weight("ffn_gate"), weight("ffn_up"), "h", "f1", "f2"]
        down = [weight("ffn_down"), "f2", "x"]
        if n == 1 and "s5_q4_gate_up" in self.sources:
            # Retain the grouped matvec descriptor layout, including unused rows.
            unused = 0xFFFFFFFF
            params = [
                2560,
                0,
                0,
                0,
                9216,
                1440,
                0,
                0,
                9216,
                1440,
                0,
                0,
                0,
                0,
                0,
                unused,
                0,
                0,
                0,
                unused,
            ]
            self.emit("s5_q4_gate_up", gate, 2304, uniform=params)
        elif n == 1 and "q4GateUpShader" in self.sources:
            self.emit("q4GateUpShader", gate, 3072)
        elif n > 1 and "q4PrefillGateUpShader" in self.sources:
            self.emit("q4PrefillGateUpShader", gate, 6144, ceildiv(n, 4), [n])
        else:
            for role, dst in [("ffn_gate", "f1"), ("ffn_up", "f2")]:
                self.projection(weight(role), "h", dst, n)
            size = n * self.intermediate
            self.emit(
                "silu_mul", ["f1", "f2"], ceildiv(size, 256), uniform=[size]
            )
        if n == 1 and "q4DownShader" in self.sources:
            self.emit("q4DownShader", down, 4096)
        elif n > 1 and "q4PrefillDownShader" in self.sources:
            self.emit("q4PrefillDownShader", down, 2048, ceildiv(n, 4), [n])
        else:
            self.projection(weight("ffn_down"), "f2", "x", n, add=1)


def compile_stage(data, manifest, shaders, half_bytes, stage_index=0):
    assignment = data["stages"][stage_index]
    fixture = assignment["fixture"]
    capacity, limit = fixture["max_positions"], fixture["max_tokens"]
    cases = data["selftest"]["cases"]
    builder = Image(manifest, cases, shaders, half_bytes)
    image = builder.data
    for case in cases:
        rows, cols = case["shape"]
        n = case["tokens"]
        builder.buffer("w", rows * case["row_bytes"], test=case["file"])
        builder.buffer("input", n * cols * 4, test=case["x"])
        output = builder.buffer("result", n * rows * 4)
        program = []
        builder.begin(program)
        builder.tensors["w"] = case
        builder.projection(
            "w", "input", "result", n, forced=case.get("kernel")
        )
        image["tests"].append(
            dict(program=program, output=output, bytes=n * rows * 4)
        )
    half = data["selftest"]["f16"]
    builder.buffer("input", half_bytes, test=half)
    bits = builder.buffer("bits", half_bytes // 2)
    back = builder.buffer("back", half_bytes)
    program = []
    builder.begin(program)
    builder.emit(
        "conversion", ["input", "bits", "back"], ceildiv(half_bytes // 8, 256)
    )
    image.update(
        f16=dict(
            program=program, file=half, bytes=half_bytes, bits=bits, back=back
        ),
        testBuffers=len(image["buffers"]),
    )

    def upload(name, *tensors):
        builder.tensors[name] = tensors[0]
        files = [t["file"] for t in tensors]
        for file in files:
            meta = data["files"][file]
            image["files"][file] = dict(
                length=meta["length"], sha256=meta["sha256"]
            )
        builder.buffer(
            name, sum(image["files"][f]["length"] for f in files), files=files
        )

    embeddings = (manifest.get("embed") or {}).get("chunks", [])
    for chunk in embeddings:
        upload(chunk["file"], chunk)
    for layer in manifest["layers"]:
        prefix = f"L{layer['index']}."
        tensors = layer["tensors"]
        for role, tensor in tensors.items():
            upload(prefix + role, tensor)
        if layer["type"] == "linear":
            conv = builder.buffer(prefix + "convState", 3 * 8192 * 4)
            state = builder.buffer(prefix + "S", 32 * 128 * 128 * 4)
            image["reset"].extend([state, conv])
            upload(prefix + "head", tensors["ssm_a"], tensors["ssm_dt.bias"])
            upload(prefix + "conv", tensors["ssm_conv1d.weight"])
        elif layer["type"] == "full":
            for role in ("K", "V"):
                builder.buffer(prefix + role, capacity * 1024 * 2)
        else:
            raise ValueError(f"Unsupported layer {layer['type']}")
    head = manifest.get("head")
    vocab = sum(c["shape"][0] for c in embeddings)
    if head:
        upload("outputNorm", head["norm"])
        outputs = head["chunks"]
        if embeddings and head["shared_embedding"]:
            outputs = embeddings
        else:
            for chunk in outputs:
                upload(chunk["file"], chunk)
        vocab = head["vocab"]
        builder.buffer("logits", vocab * 4)
        image["token"] = builder.buffer("token", 256)
    freq = struct.pack("<32f", *(1e7 ** (-i / 32) for i in range(32)))
    builder.buffer("invFreq", len(freq), bytes=list(freq))
    ids = builder.buffer("ids", limit * 4)
    for name, width in dict(
        x=builder.hidden,
        h=4096,
        big=8192,
        big2=8192,
        mid=4096,
        z=4096,
        ab=64,
        k=1024,
        kn=1024,
        v=1024,
        f1=builder.intermediate,
        f2=builder.intermediate,
    ).items():
        builder.buffer(name, limit * width * 4)
    if any(layer["type"] == "full" for layer in manifest["layers"]):
        splits = ceildiv(capacity, 512)
        builder.buffer("part", limit * splits * 4096 * 4)
        builder.buffer("ml", limit * splits * 32 * 4)
    image.update(ids=ids, vocab=vocab, capacity=capacity)
    if len(data["stages"]) > 1:
        image.update(
            x=builder.names["x"],
            range=assignment["layers"],
            stages=len(data["stages"]),
        )
    for n in range(1, limit + 1):
        program = []
        builder.begin(program)
        for chunk in embeddings:
            rows, cols = chunk["shape"]
            builder.emit(
                "gather_" + chunk["kind"],
                [chunk["file"], "ids", "x"],
                n,
                uniform=[chunk["first"], rows, cols, chunk["row_bytes"], n],
            )
        layers_per_submit = max(
            1, manifest["plan"]["submit_token_layers"] // n
        )
        for i, layer in enumerate(manifest["layers"]):
            if i and i % layers_per_submit == 0:
                builder.begin(program)
            builder.layer(layer, n, capacity)
        if head:
            builder.residual_norm("outputNorm", 1, (n - 1) * builder.hidden)
            for chunk in outputs:
                builder.projection(
                    chunk["file"],
                    "h",
                    "logits",
                    1,
                    stride=vocab,
                    row_base=chunk["first"],
                    decode_head=n == 1,
                )
            builder.emit(
                "argmax", ["logits", "token"], 1, uniform=[vocab, 0, 0, 0]
            )
        image["programs"].append(program)
    return image
