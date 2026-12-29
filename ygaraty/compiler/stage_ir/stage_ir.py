"""Stage Image IR v2: dynamic dispatch, direct GGUF slices, MoE, and in-stage sampling.

Backwards-compatible extension of the format-1 resident dispatch image emitted by
``ygaraty.compiler.packed_stage``:

1. Direct GGUF tensor slices on buffers (``gguf`` descriptor) so native agents
   load weights directly from local GGUF / HF_HOME shards via ``pread``/``mmap``.
2. Push constants & per-step scalar patches (``push``, ``pushPatches``) so
   Metal (``setBytes``) and Vulkan (``vkCmdPushConstants``) update ``position``,
   ``seq_len``, ``layer_idx``, ``slot_idx``, and ``expert_slot`` without
   re-binding buffers.
3. Indirect and indexed MoE dispatch commands (``dispatch_indirect``,
   ``indexed_dispatch``) so router top-K -> expert GEMV -> combine executes
   inside a single GPU command buffer with zero CPU round-trips.
4. In-stage sampling (``sample``) and speculative verification descriptors
   (``speculative``: MTP / DFlash2) so only token IDs leave the final stage.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FORMAT_V1 = 1
FORMAT_V2 = 2

RUNTIME_PUSH_VARS = frozenset(
    {
        "position",
        "seq_len",
        "layer_idx",
        "slot_idx",
        "expert_slot",
        "temperature_bits",
        "top_p_bits",
        "top_k",
        "seed",
        "n_patches",
        "n_merged",
        "grid_h",
        "grid_w",
        "total_ffn",
        "total_merged",
    }
)

EXTENDED_COMMAND_OPS = frozenset(
    {
        "dispatch",
        "dispatch_indirect",
        "indexed_dispatch",
        "sample",
    }
)

SPECULATIVE_MODES = frozenset({"none", "mtp", "dflash"})
SAMPLE_MODES = frozenset({"greedy", "top_k_top_p"})


def _ceildiv(x: int, y: int) -> int:
    return (x + y - 1) // y


class StageImageV2Builder:
    """Builder for format-2 Stage Images with GGUF slices, push constants, MoE, and sampling."""

    def __init__(
        self,
        manifest: Mapping[str, Any],
        *,
        target: str = "portable-ir-v2",
        layers: tuple[int, int] | list[int] | None = None,
        capacity: int = 32768,
        vocab: int = 0,
        uniform_pool_bytes: int = 1 << 20,
    ) -> None:
        self.data: dict[str, Any] = {
            "format": FORMAT_V2,
            "target": target,
            "manifest": dict(manifest),
            "layers": list(layers) if layers is not None else [0, 0],
            "capacity": int(capacity),
            "vocab": int(vocab),
            "cases": [],
            "files": {},
            "buffers": [],
            "shaders": [],
            "bindings": [],
            "tests": [],
            "programs": [],
            "pool": 0,
            "reset": [],
            "speculative": {"mode": "none", "draftCount": 0},
        }
        self.names: dict[str, int] = {}
        self.shader_ids: dict[str, int] = {}
        self.binding_ids: dict[tuple[int, tuple[int, ...]], int] = {}
        self.batch: dict[str, Any] | None = None
        self.buffer("uniform", uniform_pool_bytes, usage=72)

    def buffer(self, name: str, size: int, usage: int = 140, **extra: Any) -> int:
        if name in self.names:
            raise ValueError(f"Duplicate buffer name: {name}")
        buffers = self.data["buffers"]
        buf_id = len(buffers)
        self.names[name] = buf_id
        buffers.append(
            {
                "id": buf_id,
                "size": max(16, 16 * _ceildiv(int(size), 16)),
                "usage": int(usage),
                **extra,
            }
        )
        return buf_id

    def gguf_buffer(
        self,
        name: str,
        *,
        shard: int,
        path: str,
        tensor: str,
        offset: int,
        length: int,
        quant: str,
        usage: int = 140,
    ) -> int:
        """Declare a device buffer backed directly by a local GGUF tensor slice."""
        if offset < 0 or length <= 0:
            raise ValueError(f"Invalid GGUF slice for {tensor}: offset={offset}, length={length}")
        return self.buffer(
            name,
            length,
            usage=usage,
            gguf={
                "shard": int(shard),
                "path": str(path),
                "tensor": str(tensor),
                "offset": int(offset),
                "length": int(length),
                "quant": str(quant),
            },
        )

    def safetensors_buffer(
        self,
        name: str,
        *,
        shard: int,
        path: str,
        tensor: str,
        offset: int,
        length: int,
        dtype: str,
        usage: int = 140,
    ) -> int:
        """Declare a device buffer backed directly by a local `.safetensors` tensor slice."""
        if offset < 0 or length <= 0:
            raise ValueError(f"Invalid safetensors slice for {tensor}: offset={offset}, length={length}")
        return self.buffer(
            name,
            length,
            usage=usage,
            safetensors={
                "shard": int(shard),
                "path": str(path),
                "tensor": str(tensor),
                "offset": int(offset),
                "length": int(length),
                "dtype": str(dtype),
            },
        )

    def mark_reset(self, name: str) -> None:
        buf_id = self.names[name]
        if buf_id not in self.data["reset"]:
            self.data["reset"].append(buf_id)

    def register_shader(self, kernel_id: str, spec: Any | None = None) -> int:
        if kernel_id not in self.shader_ids:
            self.shader_ids[kernel_id] = len(self.data["shaders"])
            self.data["shaders"].append(
                spec if spec is not None else {"kernel": kernel_id}
            )
        return self.shader_ids[kernel_id]

    def _bind(self, kernel_id: str, buffer_names: Sequence[str], *,
              slices: Mapping[str, tuple[int, int]] | None = None) -> int:
        shader_id = self.register_shader(kernel_id)
        entries: list[int] = []
        for name in buffer_names:
            idx = self.names[name]
            capacity = self.data["buffers"][idx]["size"]
            offset, length = (slices or {}).get(name, (0, capacity))
            if offset < 0 or length <= 0 or offset + length > capacity:
                raise ValueError(f"Invalid binding range for {name}: {offset}+{length}/{capacity}")
            entries.extend((idx, offset, length))
        descriptor = (shader_id, tuple(entries))
        if descriptor not in self.binding_ids:
            self.binding_ids[descriptor] = len(self.data["bindings"])
            self.data["bindings"].append([shader_id, entries])
        return self.binding_ids[descriptor]

    def begin_batch(self, program: list[dict[str, Any]]) -> dict[str, Any]:
        self.batch = {"commands": [], "words": [], "positions": []}
        program.append(self.batch)
        return self.batch

    def emit_dispatch(
        self,
        kernel_id: str,
        buffer_names: Sequence[str],
        grid: tuple[int, int, int] | list[int],
        *,
        slices: Mapping[str, tuple[int, int]] | None = None,
        push: Sequence[int] = (),
        push_patches: Sequence[tuple[int, str]] = (),
        grid_patches: Sequence[dict[str, Any]] = (),
        active_tile_size: int | None = None,
    ) -> dict[str, Any]:
        """Emit a compute dispatch with optional push constants and runtime var patches."""
        if self.batch is None:
            raise RuntimeError("Call begin_batch() before emitting commands")
        binding_id = self._bind(kernel_id, buffer_names, slices=slices)
        if not push and not push_patches and not grid_patches and active_tile_size is None:
            cmd: Any = [binding_id, int(grid[0]), int(grid[1]), int(grid[2])]
            self.batch["commands"].append(cmd)
            return {"op": "dispatch", "binding": binding_id, "grid": list(grid)}
        for word_idx, var_name in push_patches:
            if var_name not in RUNTIME_PUSH_VARS:
                raise ValueError(f"Unknown push patch variable: {var_name}")
            if not 0 <= word_idx < len(push):
                raise ValueError(f"Push patch word {word_idx} out of range for {len(push)} words")
        cmd = {
            "op": "dispatch",
            "binding": binding_id,
            "grid": [int(grid[0]), int(grid[1]), int(grid[2])],
            "push": [int(w) for w in push],
        }
        if push_patches:
            cmd["pushPatches"] = [
                {"word": int(w), "var": str(v)} for w, v in push_patches
            ]
        if grid_patches:
            validated_gp = []
            for gp in grid_patches:
                axis = int(gp["axis"])
                var = str(gp["var"])
                if axis not in (0, 1, 2) or var not in RUNTIME_PUSH_VARS:
                    raise ValueError(f"Invalid grid patch: {gp!r}")
                item: dict[str, Any] = {"axis": axis, "var": var}
                if "div" in gp:
                    item["div"] = int(gp["div"])
                validated_gp.append(item)
            cmd["gridPatches"] = validated_gp
        if active_tile_size is not None:
            if active_tile_size < 1:
                raise ValueError("active_tile_size must be positive")
            cmd["gridXActiveTiles"] = int(active_tile_size)
        self.batch["commands"].append(cmd)
        return cmd

    def emit_indirect(
        self,
        kernel_id: str,
        buffer_names: Sequence[str],
        args_buffer: str,
        *,
        args_offset: int = 0,
        push: Sequence[int] = (),
        push_patches: Sequence[tuple[int, str]] = (),
    ) -> dict[str, Any]:
        """Emit a GPU-indirect compute dispatch reading (x, y, z) from args_buffer."""
        if self.batch is None:
            raise RuntimeError("Call begin_batch() before emitting commands")
        binding_id = self._bind(kernel_id, buffer_names)
        cmd: dict[str, Any] = {
            "op": "dispatch_indirect",
            "binding": binding_id,
            "argsBuffer": self.names[args_buffer],
            "argsOffset": int(args_offset),
        }
        if push:
            cmd["push"] = [int(w) for w in push]
        if push_patches:
            for word_idx, var_name in push_patches:
                if var_name not in RUNTIME_PUSH_VARS:
                    raise ValueError(f"Unknown push patch variable: {var_name}")
                if not 0 <= word_idx < len(push):
                    raise ValueError("Push patch word out of range")
            cmd["pushPatches"] = [
                {"word": int(w), "var": str(v)} for w, v in push_patches
            ]
        self.batch["commands"].append(cmd)
        return cmd

    def emit_indexed_moe(
        self,
        kernel_id: str,
        buffer_names: Sequence[str],
        index_buffer: str,
        *,
        count: int,
        grid: tuple[int, int, int] | list[int],
        index_offset: int = 0,
        push: Sequence[int] = (),
        push_patches: Sequence[tuple[int, str]] = (),
    ) -> dict[str, Any]:
        """Emit an indexed MoE dispatch driven by GPU-resident top-K expert IDs."""
        if self.batch is None:
            raise RuntimeError("Call begin_batch() before emitting commands")
        if count < 1:
            raise ValueError("indexed_dispatch count must be >= 1")
        binding_id = self._bind(kernel_id, buffer_names)
        cmd: dict[str, Any] = {
            "op": "indexed_dispatch",
            "binding": binding_id,
            "indexBuffer": self.names[index_buffer],
            "indexOffset": int(index_offset),
            "count": int(count),
            "grid": [int(grid[0]), int(grid[1]), int(grid[2])],
        }
        if push:
            cmd["push"] = [int(w) for w in push]
        if push_patches:
            for word_idx, var_name in push_patches:
                if var_name not in RUNTIME_PUSH_VARS:
                    raise ValueError(f"Unknown push patch variable: {var_name}")
                if not 0 <= word_idx < len(push):
                    raise ValueError("Push patch word out of range")
            cmd["pushPatches"] = [
                {"word": int(w), "var": str(v)} for w, v in push_patches
            ]
        self.batch["commands"].append(cmd)
        return cmd

    def emit_sample(
        self,
        logits_buffer: str,
        token_buffer: str,
        *,
        vocab: int,
        mode: str = "top_k_top_p",
    ) -> dict[str, Any]:
        """Emit an in-stage terminal sampling op (qwen4_sampler.h / GPU argmax)."""
        if self.batch is None:
            raise RuntimeError("Call begin_batch() before emitting commands")
        if mode not in SAMPLE_MODES:
            raise ValueError(f"Unsupported sample mode: {mode}")
        if vocab < 1:
            raise ValueError("vocab must be >= 1")
        argmax_binding = self._bind("argmax_vocab", [logits_buffer, token_buffer])
        cmd = {
            "op": "sample",
            "logitsBuffer": self.names[logits_buffer],
            "tokenBuffer": self.names[token_buffer],
            "vocab": int(vocab),
            "mode": mode,
            "argmaxBinding": argmax_binding,
        }
        self.batch["commands"].append(cmd)
        return cmd

    def set_speculative(
        self,
        *,
        mode: str,
        draft_count: int,
        accept_buffer: str | None = None,
        draft_program: list[dict[str, Any]] | None = None,
        verify_program: list[dict[str, Any]] | None = None,
    ) -> None:
        """Configure optional MTP or DFlash2 speculative decoding inside the stage image."""
        if mode not in SPECULATIVE_MODES:
            raise ValueError(f"Unsupported speculative mode: {mode}")
        if draft_count < 0:
            raise ValueError("draft_count must be >= 0")
        spec: dict[str, Any] = {
            "mode": mode,
            "draftCount": int(draft_count),
        }
        if accept_buffer is not None:
            spec["acceptBuffer"] = self.names[accept_buffer]
        if draft_program is not None:
            spec["draftProgram"] = draft_program
        if verify_program is not None:
            spec["verifyProgram"] = verify_program
        self.data["speculative"] = spec

    def finish(self) -> dict[str, Any]:
        validate_stage_image(self.data)
        return self.data


def _validate_command(
    cmd: Any,
    *,
    num_bindings: int,
    num_buffers: int,
    fmt: int,
) -> None:
    if isinstance(cmd, list):
        if len(cmd) != 4 or not all(isinstance(v, int) for v in cmd):
            raise ValueError(f"Legacy dispatch command must be [binding, x, y, z]: {cmd}")
        if not 0 <= cmd[0] < num_bindings:
            raise ValueError(f"Command binding {cmd[0]} out of range")
        if any(v < 1 for v in cmd[1:]):
            raise ValueError(f"Dispatch grid dimensions must be >= 1: {cmd}")
        return
    if not isinstance(cmd, dict):
        raise ValueError(f"Invalid command entry: {cmd!r}")
    if fmt < FORMAT_V2:
        raise ValueError("Extended dict commands require Stage Image format >= 2")
    op = cmd.get("op")
    if op not in EXTENDED_COMMAND_OPS:
        raise ValueError(f"Unsupported command op: {op!r}")

    if op in ("dispatch", "dispatch_indirect", "indexed_dispatch"):
        binding = cmd.get("binding")
        if not isinstance(binding, int) or not 0 <= binding < num_bindings:
            raise ValueError(f"Invalid binding on {op}: {binding!r}")
        push = cmd.get("push", [])
        if not isinstance(push, list) or not all(isinstance(w, int) for w in push):
            raise ValueError(f"push must be a list of ints on {op}")
        for patch in cmd.get("pushPatches", []):
            if not isinstance(patch, dict):
                raise ValueError("pushPatches entry must be an object")
            if patch.get("var") not in RUNTIME_PUSH_VARS:
                raise ValueError(f"Unknown push patch var: {patch.get('var')!r}")
            if "offset" in patch and (patch.get("var") != "position"
                    or type(patch["offset"]) is not int or not 0 <= patch["offset"] < 64):
                raise ValueError("Invalid prompt row offset")
            w = patch.get("word")
            if not isinstance(w, int) or not 0 <= w < len(push):
                raise ValueError(f"Push patch word {w!r} out of range")

    if op == "dispatch":
        grid = cmd.get("grid")
        if not isinstance(grid, list) or len(grid) != 3 or any(not isinstance(v, int) or v < 1 for v in grid):
            raise ValueError(f"Invalid dispatch grid: {grid!r}")
    elif op == "dispatch_indirect":
        buf = cmd.get("argsBuffer")
        off = cmd.get("argsOffset", 0)
        if not isinstance(buf, int) or not 0 <= buf < num_buffers:
            raise ValueError(f"Invalid argsBuffer: {buf!r}")
        if not isinstance(off, int) or off < 0:
            raise ValueError(f"Invalid argsOffset: {off!r}")
    elif op == "indexed_dispatch":
        buf = cmd.get("indexBuffer")
        cnt = cmd.get("count")
        grid = cmd.get("grid")
        if not isinstance(buf, int) or not 0 <= buf < num_buffers:
            raise ValueError(f"Invalid indexBuffer: {buf!r}")
        if not isinstance(cnt, int) or cnt < 1:
            raise ValueError(f"Invalid indexed_dispatch count: {cnt!r}")
        if not isinstance(grid, list) or len(grid) != 3 or any(not isinstance(v, int) or v < 1 for v in grid):
            raise ValueError(f"Invalid indexed_dispatch grid: {grid!r}")
    elif op == "sample":
        lb = cmd.get("logitsBuffer")
        tb = cmd.get("tokenBuffer")
        vocab = cmd.get("vocab")
        mode = cmd.get("mode")
        if not isinstance(lb, int) or not 0 <= lb < num_buffers:
            raise ValueError(f"Invalid logitsBuffer: {lb!r}")
        if not isinstance(tb, int) or not 0 <= tb < num_buffers:
            raise ValueError(f"Invalid tokenBuffer: {tb!r}")
        if not isinstance(vocab, int) or vocab < 1:
            raise ValueError(f"Invalid sample vocab: {vocab!r}")
        if mode not in SAMPLE_MODES:
            raise ValueError(f"Invalid sample mode: {mode!r}")
        if "argmaxBinding" in cmd:
            ab = cmd["argmaxBinding"]
            if not isinstance(ab, int) or not 0 <= ab < num_bindings:
                raise ValueError(f"Invalid sample argmaxBinding: {ab!r}")


def validate_stage_image(image: Mapping[str, Any]) -> None:
    """Validate a format-1 or format-2 Stage Image structure."""
    fmt = image.get("format")
    if fmt not in (FORMAT_V1, FORMAT_V2):
        raise ValueError(f"Unsupported Stage Image format: {fmt!r}")
    buffers = image.get("buffers")
    bindings = image.get("bindings")
    shaders = image.get("shaders")
    programs = image.get("programs")
    if not isinstance(buffers, list) or not isinstance(bindings, list) or not isinstance(shaders, list):
        raise ValueError("Stage Image requires buffers, bindings, and shaders lists")
    if not isinstance(programs, list):
        raise ValueError("Stage Image requires programs list")

    num_buffers = len(buffers)
    num_bindings = len(bindings)
    num_shaders = len(shaders)

    for idx, buf in enumerate(buffers):
        if not isinstance(buf, dict) or buf.get("size", 0) <= 0:
            raise ValueError(f"Invalid buffer entry at {idx}")
        for slice_key in ("gguf", "safetensors"):
            if slice_key in buf:
                if fmt < FORMAT_V2:
                    raise ValueError(f"{slice_key} buffer slices require Stage Image format >= 2")
                g = buf[slice_key]
                if (
                    not isinstance(g, dict)
                    or not isinstance(g.get("shard"), int)
                    or g["shard"] < 0
                    or not isinstance(g.get("path"), str)
                    or not g["path"]
                    or not isinstance(g.get("offset"), int)
                    or g["offset"] < 0
                    or not isinstance(g.get("length"), int)
                    or g["length"] <= 0
                    or g["length"] > buf["size"]
                ):
                    raise ValueError(f"Invalid {slice_key} descriptor on buffer {idx}: {g!r}")

    for idx, b in enumerate(bindings):
        if not isinstance(b, list) or len(b) != 2:
            raise ValueError(f"Invalid binding descriptor at {idx}")
        shader_id, entries = b
        if not isinstance(shader_id, int) or not 0 <= shader_id < num_shaders:
            raise ValueError(f"Binding {idx} references invalid shader {shader_id}")
        if not isinstance(entries, list) or len(entries) % 3 != 0:
            raise ValueError(f"Binding {idx} entries must be triples")
        for j in range(0, len(entries), 3):
            if not 0 <= entries[j] < num_buffers:
                raise ValueError(f"Binding {idx} references invalid buffer {entries[j]}")

    def _validate_program(program: Any) -> None:
        if not isinstance(program, list):
            raise ValueError("Program must be a list of batches")
        for batch in program:
            if not isinstance(batch, dict) or not isinstance(batch.get("commands"), list):
                raise ValueError("Batch must be an object with a commands list")
            for cmd in batch["commands"]:
                _validate_command(
                    cmd,
                    num_bindings=num_bindings,
                    num_buffers=num_buffers,
                    fmt=fmt,
                )

    for prog in programs:
        _validate_program(prog)

    for width, prog in image.get("prefillTiles", {}).items():
        if width not in ("16", "32", "64", "128", "256", "512"):
            raise ValueError("Invalid prompt tile width")
        _validate_program(prog)

    for key in ("prefillFour", "prefillSingle", "prefillHead"):
        if key in image:
            _validate_program(image[key])

    if "speculative" in image:
        spec = image["speculative"]
        if not isinstance(spec, dict) or spec.get("mode") not in SPECULATIVE_MODES:
            raise ValueError(f"Invalid speculative descriptor: {spec!r}")
        if not isinstance(spec.get("draftCount"), int) or spec["draftCount"] < 0:
            raise ValueError("speculative.draftCount must be a non-negative int")
        if "acceptBuffer" in spec:
            ab = spec["acceptBuffer"]
            if not isinstance(ab, int) or not 0 <= ab < num_buffers:
                raise ValueError(f"Invalid speculative acceptBuffer: {ab!r}")
        if "draftProgram" in spec:
            _validate_program(spec["draftProgram"])
        if "verifyProgram" in spec:
            _validate_program(spec["verifyProgram"])


def compile_qwen4_stage_ir(
    manifest: Mapping[str, Any],
    first: int,
    last: int,
    *,
    context: int | None = None,
    slots: int = 1,
    mtp_drafts: int = 0,
    dflash_drafts: int = 0,
    target: str = "qwen4-ir-v2",
) -> dict[str, Any]:
    """Lower a Qwen4 GGUF manifest slice [first, last) into a validated Stage Image IR v2.

    Demonstrates direct GGUF tensor slices, push constants, indexed MoE expert
    dispatch, QSA/DeltaNet ops, terminal in-stage sampling, and optional
    MTP / DFlash2 speculative programs in one unified IR.
    """
    cfg = manifest["config"]
    tensors = manifest["tensors"]
    paths = [str(Path(p).name) for p in manifest.get("paths", ("model.gguf",))]
    num_layers = int(cfg["layers"])
    if not 0 <= first < last <= num_layers:
        raise ValueError(f"Invalid Qwen4 stage bounds [{first}, {last}) for {num_layers} layers")
    ctx = int(context if context is not None else cfg.get("context", 32768))
    hidden = int(cfg["hidden"])
    hc = int(cfg.get("hc", 4))
    top_k = int(cfg.get("top_k", 8))
    experts = int(cfg.get("experts", 256))
    recurrent = list(cfg["recurrent"])
    vocab = int(tensors["token_embd.weight"]["shape"][0]) if "token_embd.weight" in tensors else 0

    builder = StageImageV2Builder(
        manifest,
        target=target,
        layers=(first, last),
        capacity=ctx,
        vocab=vocab,
    )

    def _add_gguf_tensor(buf_name: str, tensor_name: str) -> str | None:
        meta = tensors.get(tensor_name)
        if not meta:
            return None
        shard = int(meta.get("shard", 0))
        shard_path = paths[shard] if shard < len(paths) else paths[0]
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

    # Activation and control buffers
    builder.buffer("ids", 64 * 4)
    builder.buffer("x", hidden * hc * 4)
    builder.buffer("h", hidden * 4)
    builder.buffer("router_logits", experts * 4)
    builder.buffer("expert_ids", top_k * 4)
    builder.buffer("expert_weights", top_k * 4)
    builder.buffer("moe_fgu_out", top_k * hidden * 4)
    builder.buffer("moe_down_out", top_k * hidden * 4)
    builder.buffer("qsa_indirect_args", 16)
    builder.buffer("token", 4)
    if last == num_layers and vocab > 0:
        builder.buffer("logits", vocab * 4)

    builder.data["ids"] = builder.names["ids"]
    builder.data["x"] = builder.names["x"]
    builder.data["token"] = builder.names["token"]

    decode_program: list[dict[str, Any]] = []
    builder.begin_batch(decode_program)

    if first == 0:
        emb = _add_gguf_tensor("w_token_embd", "token_embd.weight")
        if emb:
            builder.emit_dispatch(
                "embed_hc_init",
                ["ids", emb, "x"],
                (hidden, 1, 1),
                push=[0, 1, hidden, hc],
                push_patches=[(0, "position"), (1, "seq_len")],
            )

    for layer in range(first, last):
        prefix = f"blk.{layer}."
        is_rec = bool(recurrent[layer])

        # Mixer (DeltaNet recurrent or QSA sparse attention)
        if is_rec:
            state_name = f"delta_state_{layer}"
            vh = int(cfg.get("vh", 32))
            dh = int(cfg.get("dh", 128))
            builder.buffer(state_name, slots * vh * dh * dh * 4)
            builder.mark_reset(state_name)
            mixer_bufs = ["x", "h", state_name]
            qkv = _add_gguf_tensor(f"w_{layer}_qkv", prefix + "attn_qkv.weight")
            if qkv:
                mixer_bufs.append(qkv)
            builder.emit_dispatch(
                "deltanet_step",
                mixer_bufs,
                (vh, 1, 1),
                push=[layer, 0, 0, dh],
                push_patches=[(1, "position"), (2, "slot_idx")],
            )
        else:
            kv_name = f"kv_q8_{layer}"
            kv_heads = int(cfg.get("kv_heads", 2))
            head_dim = int(cfg.get("head_dim", 256))
            q8_bytes = _ceildiv(head_dim, 32) * 34
            builder.buffer(kv_name, slots * ctx * kv_heads * q8_bytes * 2)
            builder.mark_reset(kv_name)
            q_w = _add_gguf_tensor(f"w_{layer}_q", prefix + "attn_q.weight")
            qsa_bufs = ["h", kv_name, "qsa_indirect_args"]
            if q_w:
                qsa_bufs.append(q_w)
            builder.emit_dispatch(
                "qsa_select_pools",
                qsa_bufs,
                (kv_heads, 1, 1),
                push=[layer, 0, 0, ctx],
                push_patches=[(1, "position"), (2, "slot_idx")],
            )
            builder.emit_indirect(
                "qsa_sparse_attn",
                ["h", kv_name, "x"],
                "qsa_indirect_args",
                push=[layer, 0, 0, head_dim],
                push_patches=[(1, "position"), (2, "slot_idx")],
            )

        # Routed MoE block: router -> top-K -> indexed fgu -> indexed down -> combine
        router_w = _add_gguf_tensor(f"w_{layer}_router", prefix + "ffn_gate_inp.weight")
        gate_w = _add_gguf_tensor(f"w_{layer}_gate_exps", prefix + "ffn_gate_exps.weight")
        up_w = _add_gguf_tensor(f"w_{layer}_up_exps", prefix + "ffn_up_exps.weight")
        down_w = _add_gguf_tensor(f"w_{layer}_down_exps", prefix + "ffn_down_exps.weight")
        if router_w and gate_w and down_w:
            builder.emit_dispatch(
                "moe_router_topk",
                ["h", router_w, "router_logits", "expert_ids", "expert_weights"],
                (1, 1, 1),
                push=[layer, experts, top_k, hidden],
            )
            fgu_bufs = ["h", gate_w, "expert_ids", "moe_fgu_out"]
            if up_w:
                fgu_bufs.insert(2, up_w)
            builder.emit_indexed_moe(
                "moe_fgu_quant",
                fgu_bufs,
                "expert_ids",
                count=top_k,
                grid=(top_k, _ceildiv(hidden, 64), 1),
                push=[layer, top_k, hidden, 0],
                push_patches=[(3, "expert_slot")],
            )
            builder.emit_indexed_moe(
                "moe_down_quant",
                ["moe_fgu_out", down_w, "expert_ids", "moe_down_out"],
                "expert_ids",
                count=top_k,
                grid=(top_k, _ceildiv(hidden, 64), 1),
                push=[layer, top_k, hidden, 0],
                push_patches=[(3, "expert_slot")],
            )
            builder.emit_dispatch(
                "moe_combine_hc",
                ["moe_down_out", "expert_weights", "x"],
                (_ceildiv(hidden, 64), 1, 1),
                push=[layer, top_k, hidden, hc],
            )

    if last == num_layers and vocab > 0:
        head_w = _add_gguf_tensor("w_output", "output.weight")
        if head_w:
            builder.emit_dispatch(
                "lm_head_gemv",
                ["x", head_w, "logits"],
                (_ceildiv(vocab, 64), 1, 1),
                push=[vocab, hidden, 0, 0],
            )
        builder.emit_sample(
            "logits",
            "token",
            vocab=vocab,
            mode="top_k_top_p",
        )

    builder.data["programs"].append(decode_program)

    # Optional speculative descriptor (MTP or DFlash2)
    if mtp_drafts > 0 or dflash_drafts > 0:
        mode = "dflash" if dflash_drafts > 0 else "mtp"
        draft_k = dflash_drafts if dflash_drafts > 0 else mtp_drafts
        builder.buffer("spec_accept", (draft_k + 1) * 4)
        draft_prog: list[dict[str, Any]] = []
        builder.begin_batch(draft_prog)
        builder.emit_dispatch(
            f"{mode}_draft_step",
            ["x", "ids", "token", "spec_accept"],
            (draft_k, 1, 1),
            push=[draft_k, 0, hidden, vocab],
            push_patches=[(1, "position")],
        )
        builder.set_speculative(
            mode=mode,
            draft_count=draft_k,
            accept_buffer="spec_accept",
            draft_program=draft_prog,
        )

    return builder.finish()


# GGML quantization block sizes: kind -> (elements_per_block, bytes_per_block)
_GGML_BLOCK_SIZES: dict[str, tuple[int, int]] = {
    "F32": (1, 4),
    "F16": (1, 2),
    "BF16": (1, 2),
    "Q4_0": (32, 18),
    "Q4_1": (32, 20),
    "Q5_0": (32, 22),
    "Q5_1": (32, 24),
    "Q8_0": (32, 34),
    "Q8_1": (32, 36),
    "Q2_K": (256, 84),
    "Q3_K": (256, 110),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66),
    "IQ2_XS": (256, 74),
    "IQ3_XXS": (256, 98),
    "IQ1_S": (256, 50),
    "IQ4_NL": (32, 18),
    "IQ3_S": (256, 110),
    "IQ2_S": (256, 82),
    "IQ4_XS": (256, 136),
    "IQ1_M": (256, 56),
    "I8": (1, 1),
    "I16": (1, 2),
    "I32": (1, 4),
    "I64": (1, 8),
    "F64": (1, 8),
}


def _gguf_row_bytes(kind: str, cols: int) -> int:
    block, size = _GGML_BLOCK_SIZES[kind]
    if cols <= 0 or cols % block:
        raise ValueError(f"Invalid {kind} row width {cols}")
    return cols // block * size


def add_admission(
    builder: StageImageV2Builder, recipe: Mapping[str, Any]
) -> None:
    """Attach native GEMV and F16 round-trip admission test programs to a StageImageV2."""
    from .kernel_registry import DENSE_GEMV

    builder.data["cases"] = recipe["cases"]
    for i, case in enumerate(recipe["cases"]):
        rows, cols = case["shape"]
        n = case["tokens"]
        if not (
            1 <= rows <= 4096
            and 1 <= cols <= 32768
            and 1 <= n <= 64
            and case["row_bytes"] == _gguf_row_bytes(case["kind"], cols)
        ):
            raise ValueError("Invalid native admission matrix")
        w, x, y = (f"admission_{i}_{key}" for key in ("w", "x", "y"))
        builder.buffer(w, rows * case["row_bytes"], test=case["file"])
        builder.buffer(x, n * cols * 4, test=case["x"])
        output = builder.buffer(y, n * rows * 4)
        program: list[dict[str, Any]] = []
        builder.begin_batch(program)
        builder.emit_dispatch(
            DENSE_GEMV[case["kind"]],
            [w, x, y],
            (_ceildiv(rows, 4), n, 1),
            push=[rows, cols, case["row_bytes"], n, 0, 0, 0, 0],
        )
        builder.data["tests"].append(
            {"program": program, "output": output, "bytes": n * rows * 4}
        )
    size = recipe["half_bytes"]
    if size % 8:
        raise ValueError("Invalid half conversion fixture size")
    builder.buffer("half_input", size, test=recipe["f16"])
    bits = builder.buffer("half_bits", size // 2)
    back = builder.buffer("half_back", size)
    program = []
    builder.begin_batch(program)
    builder.emit_dispatch(
        "q35_half_check",
        ["half_input", "half_bits", "half_back"],
        (_ceildiv(size // 4, 128), 1, 1),
        push=[size // 4, 0, 0, 0],
    )
    builder.data.update(
        f16={
            "program": program,
            "file": recipe["f16"],
            "bytes": size,
            "bits": bits,
            "back": back,
        },
        testBuffers=len(builder.data["buffers"]),
    )
