"""Qwen2.5-VL / Qwen3.5 / Qwen4 Vision Encoder + 3D MRoPE Position & Embedding Merger."""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from .image import decode_image_source, extract_qwen_patches
from .mmproj import MmprojModel


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


def _layer_norm(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None, eps: float = 1e-6
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    out = (x - mean) / np.sqrt(var + eps) * weight
    return out + bias if bias is not None else out


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    y = x @ weight.T
    return y + bias if bias is not None else y


def _build_vision_2d_rope(
    grid_h: int,
    grid_w: int,
    spatial_merge_size: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2D rotary (cos, sin) for Qwen-VL patches in spatial-merge order."""
    half = head_dim // 2
    quarter = half // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, 2, dtype=np.float32) / float(half)))

    m = spatial_merge_size
    h_pos = np.arange(grid_h, dtype=np.int32)[:, None].repeat(grid_w, axis=1)
    w_pos = np.arange(grid_w, dtype=np.int32)[None, :].repeat(grid_h, axis=0)
    h_pos = h_pos.reshape(grid_h // m, m, grid_w // m, m).transpose(0, 2, 1, 3).reshape(-1)
    w_pos = w_pos.reshape(grid_h // m, m, grid_w // m, m).transpose(0, 2, 1, 3).reshape(-1)

    angles_h = np.outer(h_pos.astype(np.float32), inv_freq[:quarter])
    angles_w = np.outer(w_pos.astype(np.float32), inv_freq[:quarter])
    freqs = np.concatenate([angles_h, angles_w], axis=-1)  # (N, half)
    emb = np.concatenate([freqs, freqs], axis=-1)  # (N, head_dim)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def _apply_rope_neox(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply NEOX-style rotary embedding to `x` of shape `(N, heads, head_dim)`."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = np.concatenate([-x2, x1], axis=-1)
    return x * cos[:, None, :] + rot * sin[:, None, :]


class QwenVisionEncoder:
    """NumPy forward pass for Qwen2.5-VL / Qwen3.5 / Qwen4 `mmproj` vision encoders."""

    def __init__(self, mmproj: MmprojModel):
        if not mmproj.config.has_vision:
            raise ValueError(f"mmproj {mmproj.path} has no vision encoder")
        self.mmproj = mmproj
        self.cfg = mmproj.config

    def _norm(self, x: np.ndarray, w_name: str, b_name: str) -> np.ndarray:
        w = self.mmproj.get(w_name)
        b = self.mmproj.get(b_name, required=False)
        if b is not None or not self.cfg.use_rms_norm:
            return _layer_norm(x, w, b, self.cfg.eps)
        return _rms_norm(x, w, self.cfg.eps)

    def encode_patches(
        self, patches: np.ndarray, grid_thw: tuple[int, int, int]
    ) -> np.ndarray:
        """Run ViT + spatial merger on preprocessed patches -> `[N_merged, projection_dim]`."""
        cfg = self.cfg
        grid_t, grid_h, grid_w = grid_thw
        n_patches = patches.shape[0]
        if n_patches != grid_t * grid_h * grid_w:
            raise ValueError(f"Patch count {n_patches} does not match grid {grid_thw}")

        # 1. Patch embedding (Conv3D split into v.patch_embd.weight + v.patch_embd.weight.1 in llama.cpp GGUF,
        #    or single flattened Conv3D/Conv2D weight).
        pe_w0 = self.mmproj.get("v.patch_embd.weight")
        pe_w1 = self.mmproj.get("v.patch_embd.weight.1", required=False)
        pe_b = self.mmproj.get("v.patch_embd.bias", required=False)
        if pe_w1 is not None:
            # GGUF splits temporal_patch_size=2 into two (hidden, C, P, P) tensors.
            # patches layout is (N, C, T, P, P) -> split along T and sum both frames.
            c = 3
            t = cfg.temporal_patch_size
            p_sz = cfg.patch_size
            p5 = patches.reshape(n_patches, c, t, p_sz, p_sz)
            f0 = p5[:, :, 0, :, :].reshape(n_patches, -1)
            f1 = p5[:, :, 1, :, :].reshape(n_patches, -1) if t > 1 else f0
            w0 = pe_w0.reshape(cfg.hidden_size, -1)
            w1 = pe_w1.reshape(cfg.hidden_size, -1)
            x = _linear(f0, w0, pe_b) + _linear(f1, w1, None)
        else:
            pe_w_2d = pe_w0.reshape(cfg.hidden_size, -1)
            if patches.shape[1] != pe_w_2d.shape[1]:
                if patches.shape[1] == 2 * pe_w_2d.shape[1]:
                    patches = patches[:, : pe_w_2d.shape[1]]
                else:
                    raise ValueError(
                        f"Patch feature width {patches.shape[1]} != weight input {pe_w_2d.shape[1]}"
                    )
            x = _linear(patches, pe_w_2d, pe_b)  # (N, hidden)

        # Optional 2D bilinearly interpolated learned position embedding (Qwen3-VL / Qwen3.5)
        pos_emb = self.mmproj.get("v.position_embd.weight", required=False)
        if pos_emb is not None:
            base_side = int(round(math.sqrt(pos_emb.shape[0])))
            if base_side * base_side == pos_emb.shape[0]:
                grid_emb = pos_emb.reshape(base_side, base_side, cfg.hidden_size)
                ys = np.linspace(0.0, base_side - 1.0, grid_h, dtype=np.float32)
                xs = np.linspace(0.0, base_side - 1.0, grid_w, dtype=np.float32)
                y0 = np.floor(ys).astype(np.int32)
                x0 = np.floor(xs).astype(np.int32)
                y1 = np.minimum(y0 + 1, base_side - 1)
                x1 = np.minimum(x0 + 1, base_side - 1)
                wy = (ys - y0)[:, None, None]
                wx = (xs - x0)[None, :, None]
                top = grid_emb[y0][:, x0] * (1.0 - wx) + grid_emb[y0][:, x1] * wx
                bot = grid_emb[y1][:, x0] * (1.0 - wx) + grid_emb[y1][:, x1] * wx
                interp = top * (1.0 - wy) + bot * wy  # (grid_h, grid_w, hidden)
                m = cfg.spatial_merge_size
                interp = (
                    interp.reshape(grid_h // m, m, grid_w // m, m, cfg.hidden_size)
                    .transpose(0, 2, 1, 3, 4)
                    .reshape(grid_h * grid_w, cfg.hidden_size)
                )
                if grid_t > 1:
                    interp = np.tile(interp, (grid_t, 1))
                x = x + interp
            elif pos_emb.shape[0] >= n_patches:
                x = x + pos_emb[:n_patches]

        head_dim = cfg.hidden_size // cfg.num_heads
        cos, sin = _build_vision_2d_rope(
            grid_h, grid_w, cfg.spatial_merge_size, head_dim
        )
        scale = 1.0 / math.sqrt(head_dim)

        # 2. Vision Transformer blocks
        for layer in range(cfg.num_layers):
            p = f"v.blk.{layer}."
            h = self._norm(x, p + "ln1.weight", p + "ln1.bias")

            # QKV projection (either fused attn_qkv or separate q/k/v)
            qkv_w = self.mmproj.get(p + "attn_qkv.weight", required=False)
            if qkv_w is not None:
                qkv_b = self.mmproj.get(p + "attn_qkv.bias", required=False)
                qkv = _linear(h, qkv_w, qkv_b).reshape(n_patches, 3, cfg.num_heads, head_dim)
                q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            else:
                q = _linear(h, self.mmproj.get(p + "attn_q.weight"), self.mmproj.get(p + "attn_q.bias", required=False))
                k = _linear(h, self.mmproj.get(p + "attn_k.weight"), self.mmproj.get(p + "attn_k.bias", required=False))
                v = _linear(h, self.mmproj.get(p + "attn_v.weight"), self.mmproj.get(p + "attn_v.bias", required=False))
                q = q.reshape(n_patches, cfg.num_heads, head_dim)
                k = k.reshape(n_patches, cfg.num_heads, head_dim)
                v = v.reshape(n_patches, cfg.num_heads, head_dim)

            q = _apply_rope_neox(q, cos, sin)
            k = _apply_rope_neox(k, cos, sin)

            # Full bidirectional self-attention: (H, N, D) @ (H, D, N)
            qh = np.transpose(q, (1, 0, 2))
            kh = np.transpose(k, (1, 0, 2))
            vh = np.transpose(v, (1, 0, 2))
            scores = np.matmul(qh, np.transpose(kh, (0, 2, 1))) * scale
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            attn_out = np.matmul(probs, vh)  # (H, N, D)
            attn_out = np.transpose(attn_out, (1, 0, 2)).reshape(n_patches, cfg.hidden_size)

            out_w = self.mmproj.get(p + "attn_out.weight")
            out_b = self.mmproj.get(p + "attn_out.bias", required=False)
            x = x + _linear(attn_out, out_w, out_b)

            # FFN (SwiGLU if ffn_gate exists, otherwise GELU MLP)
            h2 = self._norm(x, p + "ln2.weight", p + "ln2.bias")
            gate_w = self.mmproj.get(p + "ffn_gate.weight", required=False)
            if gate_w is not None:
                gate_b = self.mmproj.get(p + "ffn_gate.bias", required=False)
                up_w = self.mmproj.get(p + "ffn_up.weight")
                up_b = self.mmproj.get(p + "ffn_up.bias", required=False)
                down_w = self.mmproj.get(p + "ffn_down.weight")
                down_b = self.mmproj.get(p + "ffn_down.bias", required=False)
                ffn = _linear(_silu(_linear(h2, gate_w, gate_b)) * _linear(h2, up_w, up_b), down_w, down_b)
            else:
                up_w = self.mmproj.get(p + "ffn_up.weight")
                up_b = self.mmproj.get(p + "ffn_up.bias", required=False)
                down_w = self.mmproj.get(p + "ffn_down.weight")
                down_b = self.mmproj.get(p + "ffn_down.bias", required=False)
                act = _gelu(_linear(h2, up_w, up_b)) if cfg.use_gelu else _silu(_linear(h2, up_w, up_b))
                ffn = _linear(act, down_w, down_b)
            x = x + ffn

        # 3. Post-norm + spatial merge (2x2 -> 1) + 2-layer MLP projector
        if self.mmproj.get("v.post_ln.weight", required=False) is not None:
            x = self._norm(x, "v.post_ln.weight", "v.post_ln.bias")

        merge_area = cfg.spatial_merge_size * cfg.spatial_merge_size
        n_merged = n_patches // merge_area
        merged = x.reshape(n_merged, merge_area * cfg.hidden_size)

        mm0_w = self.mmproj.get("mm.0.weight")
        mm0_b = self.mmproj.get("mm.0.bias", required=False)
        mm2_w = self.mmproj.get("mm.2.weight")
        mm2_b = self.mmproj.get("mm.2.bias", required=False)
        projected = _linear(_gelu(_linear(merged, mm0_w, mm0_b)), mm2_w, mm2_b)
        return projected.astype(np.float32, copy=False)

    def encode_image(self, url_or_path: str) -> tuple[np.ndarray, tuple[int, int, int]]:
        """Decode, preprocess, and encode one image into `(embeddings, grid_thw)`."""
        cfg = self.cfg
        rgb = decode_image_source(url_or_path)
        patches, grid_thw = extract_qwen_patches(
            rgb,
            patch_size=cfg.patch_size,
            spatial_merge_size=cfg.spatial_merge_size,
            temporal_patch_size=cfg.temporal_patch_size,
            min_pixels=cfg.min_pixels,
            max_pixels=cfg.max_pixels,
            image_mean=cfg.image_mean,
            image_std=cfg.image_std,
        )
        return self.encode_patches(patches, grid_thw), grid_thw


def compute_mrope_positions(
    token_ids: Sequence[int],
    image_grids: Sequence[tuple[int, int, int]],
    *,
    image_pad_id: int,
    spatial_merge_size: int = 2,
    start_pos: int = 0,
) -> tuple[np.ndarray, int]:
    """Compute Qwen3.5 / Qwen4 3D MRoPE position IDs `(3, seq_len)` and next decode position.

    Text tokens receive `(p, p, p)` advancing by 1.
    Each contiguous block of `<|image_pad|>` tokens corresponding to `(grid_t, grid_h, grid_w)`
    receives 3D `(t, h, w)` coordinates over `(grid_t, grid_h // m, grid_w // m)` anchored at `p`,
    and subsequent text resumes at `p + max(grid_t, grid_h // m, grid_w // m)`.
    """
    n = len(token_ids)
    pos = np.zeros((3, n), dtype=np.int32)
    cur = int(start_pos)
    img_idx = 0
    i = 0
    while i < n:
        if token_ids[i] != image_pad_id:
            pos[0, i] = cur
            pos[1, i] = cur
            pos[2, i] = cur
            cur += 1
            i += 1
            continue
        if img_idx >= len(image_grids):
            raise ValueError("More image_pad spans in token_ids than encoded images")
        gt, gh, gw = image_grids[img_idx]
        img_idx += 1
        mh = gh // spatial_merge_size
        mw = gw // spatial_merge_size
        span = gt * mh * mw
        if i + span > n or any(token_ids[j] != image_pad_id for j in range(i, i + span)):
            raise ValueError(
                f"Expected {span} contiguous image_pad tokens at index {i} for grid {(gt, gh, gw)}"
            )
        k = i
        for t in range(gt):
            for h in range(mh):
                for w in range(mw):
                    pos[0, k] = cur + t
                    pos[1, k] = cur + h
                    pos[2, k] = cur + w
                    k += 1
        cur += max(gt, mh, mw)
        i += span
    if img_idx != len(image_grids):
        raise ValueError(f"Unused image_grids: consumed {img_idx} of {len(image_grids)}")
    return pos, cur


def merge_multimodal_embeddings(
    token_ids: Sequence[int],
    text_embed_fn: Callable[[Sequence[int]], np.ndarray],
    image_embeddings: Sequence[np.ndarray],
    *,
    image_pad_id: int,
) -> np.ndarray:
    """Build `[seq_len, hidden]` float32 prefill embeddings with image spans injected."""
    embeds = np.asarray(text_embed_fn(token_ids), dtype=np.float32).copy()
    if embeds.ndim != 2 or embeds.shape[0] != len(token_ids):
        raise ValueError(f"Expected text embeddings of shape ({len(token_ids)}, hidden), got {embeds.shape}")
    if not image_embeddings:
        return embeds

    concat_img = np.concatenate([np.asarray(e, dtype=np.float32) for e in image_embeddings], axis=0)
    pad_positions = [i for i, tid in enumerate(token_ids) if tid == image_pad_id]
    if len(pad_positions) != concat_img.shape[0]:
        raise ValueError(
            f"image_pad token count ({len(pad_positions)}) != total vision tokens ({concat_img.shape[0]})"
        )
    if concat_img.shape[1] != embeds.shape[1]:
        raise ValueError(
            f"Vision embedding dim ({concat_img.shape[1]}) != LLM hidden dim ({embeds.shape[1]})"
        )
    embeds[pad_positions] = concat_img
    return embeds
