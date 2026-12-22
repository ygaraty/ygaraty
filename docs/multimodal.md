# Multimodal Support (Vision) & Qwen3-MoE Speedups

> **Branches:** `feat/multimodal-vision-qwen` (merged in PR #34), `native_vision_encoder` (live Metal vision encoder + Qwen4 `prefill-hidden`)

This document summarizes the initial vision-input architecture for **Qwen3.5 (`0.8B`, `2B`, `4B`, `9B`)** and **Qwen4 (`qwen4-35b-a3b`)**, along with shared Metal/Stage-IR speedups that accelerate **Qwen3-Coder-30B (`qwen3moe`)** and **Qwen3.5**.

---

## Target Models

| Model | Family | Modalities | Sidecar | Notes |
| --- | --- | --- | --- | --- |
| `qwen3.5-0.8b` | `qwen35` | `text`, `image` | `mmproj-BF16.gguf` | End-to-end coordinator → Stage-0 `prompt_hidden` wired |
| `qwen3.5-2b` | `qwen35` | `text`, `image` | `mmproj-BF16.gguf` | 24-layer hybrid `qwen35` + 24-layer 1024d `qwen3vl_merger` ViT (`proj=2048`) |
| `qwen3.5-4b` | `qwen35` | `text`, `image` | `mmproj-BF16.gguf` | 32-layer hybrid `qwen35` + 24-layer 1024d `qwen3vl_merger` ViT (`proj=2560`) |
| `qwen3.5-9b` | `qwen35` | `text`, `image` | `mmproj-BF16.gguf` | Same `qwen35` pipeline as `0.8b` |
| `qwen4-35b-a3b` | `qwen4` | `text`, `image` | `mmproj-BF16.gguf` | End-to-end `NativeMetalVisionEncoder` + Stage-0 `prefill-hidden` wired in `qwen4_worker.c`, `qwen4_metal_stage.m`, `qwen4_vulkan_stage.c`, `qwen4_native_host.py`, and `qwen4_session.py` |
| `qwen3-coder-30b` | `qwen3moe` | `text` | — | Prefill tile `512`, `gridXActiveTiles` clamping, single-tile attention merge fast path, hardware `sincos` |

Audio inputs are validated in the OpenAI request schema (`input_audio`) and cleanly rejected with `unsupported_capability` until an audio-capable model family is added.

---

## Architecture Overview

1. **OpenAI Multipart API & Capabilities**
   - `ygaraty/backend_contracts/chat.py` & `models.py`: `TextPart`, `ImagePart`, `AudioPart`, `Message.content: str | tuple[ContentPart, ...]`, and `EffectiveCapabilities.modalities`.
   - `ygaraty/backends/webgpu/http_api.py`, `server.py`, `session.py`, and `qwen4_session.py`: expose `modalities` on `GET /v1/models`, `GET /v1/status`, and `GET /v1/session`; accept multipart `content` (up to 32 MiB) on `POST /v1/chat/completions` when non-text modalities are enabled.
2. **Coordinator & Distributable Vision Encoder (`ygaraty/multimodal/` + `qwen_vision_tape.py`)**
   - `mmproj.py`: reads `clip.vision.*` metadata and `F32` / `F16` / `BF16` / `Q8_0` tensors directly from `mmproj-*.gguf` via `gguf_remote`.
   - `image.py`: decodes `data:image/...;base64,...` URIs and local files (Pillow when installed, pure-Python PNG fallback), applies Qwen-VL `smart_resize`, normalizes, and extracts spatial-merge patches.
   - `qwen_vision.py`: CPU/NumPy reference `QwenVisionEncoder` (patch embed + split `v.patch_embd.weight.1`, 2D interpolated `v.position_embd.weight`, 2D RoPE ViT, spatial 2×2 merger), 3D MRoPE `(t, h, w)` position generator (`compute_mrope_positions`), and `[T, hidden]` embedding merger (`merge_multimodal_embeddings`).
   - `ygaraty/models/qwen/qwen_vision_tape.py` + `ygaraty/compiler/metal_kernels/qwen_vision.metal`: compiles `mmproj-*.gguf` via `build_qwen_vision_tape()` → `compile_qwen_vision_stage()` into a distributable **StageImageV2** (`stageRole="vision"`, direct GGUF `pread()` slices) with native Metal kernels (`vision_layernorm`, `vision_bf16_gemm`, `vision_f32_gemm`, `vision_add_pos_embd`, `vision_2d_rope`, `vision_bidir_attn`, `vision_gelu`).
   - `ygaraty/compiler/gguf_planner.py` (`plan_vision_placement`, `plan_execution_dag`, `ExecutionDAG`) & `--vision-placement {auto,coordinator,stage0,worker}`: selects co-location on native Stage 0 (when VRAM headroom permits), offload to a dedicated vision contributor (`RemoteVisionClient` + `/api/native-stage?role=vision`), or coordinator CPU fallback. See [docs/heterogeneous-dag.md](heterogeneous-dag.md) for the full multi-role DAG architecture and wire protocol.
3. **Stage-0 Hidden Prefill (`prompt_hidden`)**
   - `ygaraty/compiler/tape_inference.py` emits companion `prefillHiddenTiles` / `prefillHiddenFour` / `prefillHiddenSingle` programs on Stage 0 (with `embed_q4k` / `embed_q6k` stripped).
   - `ygaraty/backends/webgpu/factory.py` discovers sibling `mmproj*.gguf` (or `YGARATY_MMPROJ`) and attaches lazy `get_vision_encoder()` + row-level `embed_tokens()` lookup.
   - `conversations.py` / `qwen_protocol.py` emit `"prompt_hidden"` packets; `agent.c` + `packed_stage.inc` upload `[rows, hidden]` directly into Stage 0's `x` buffer and execute `prefillHidden*`, then decode normally.
4. **Web Chat UI**
   - `session_chat.html` & `public_chat.mjs`: enables image file selection (`+`) and clipboard paste (`Cmd+V`) with removable thumbnail chips and inline message previews whenever `/v1/session` or `/v1/models` reports `"image"` in `modalities`.
5. **Qwen3-Coder-30B & Shared Speedups**
   - `gridXActiveTiles` (`stage_ir.py`, `tape_inference.py`, `packed_stage.inc`): clamps `q3moe_attention_tile` and `q35_attention_tile` dispatch `grid.x` at runtime to `(position + seq_len - 1) / 128 + 1`, avoiding empty KV tile launches.
   - Metal `qwen3moe` default `projection_tile` raised from `256` to `512` (`qwen3moe_tape.py`, `tape_stage.py`).
   - Single-tile fast path in `q3moe_attention_merge` / `q35_attention_merge` and hardware `sincos` in Q/K RoPE kernels.

---

## Testing Locally

```sh
# Unit tests (multimodal, contracts, public API)
python -m unittest tests/test_multimodal.py tests/test_public_api.py -v
python -m unittest discover -s tests/contracts -q

# Live web chat with vision on Qwen3.5-0.8B (auto-downloads mmproj-BF16.gguf)
python -m ygaraty run qwen3.5-0.8b --mode vision --open-chat

# Text-only mode (skips downloading/loading mmproj)
python -m ygaraty run qwen3.5-0.8b --mode text --open-chat
```

---

## Known Rough Edges / Next Steps

- **Live Metal GPU Vision Encoder (`native_vision_encoder`):** `NativeMetalVisionEncoder` (`ygaraty/multimodal/metal_vision.py`) executes the compiled `StageImageV2` (`qwen_vision.metal`, `simdgroup_float8x8` 32×32 BF16 GEMM + 4-row-tiled bidirectional attention) directly on Apple Metal in one `MTLCommandBuffer`, and `agent.c` / `packed_stage.inc` support `"vision_patches"` packets for dedicated vision workers. Measured on Apple M1 (`Qwen3.5-0.8B` `mmproj-BF16.gguf`):
  - `128×128` (64 patches → 16 tokens): **40.9 ms** Metal vs 272.8 ms CPU (**6.7×**), `max_diff = 1e-5`, `cos = 1.000000`.
  - `640×480` (1,200 patches → 300 tokens): **2,042 ms** Metal vs 3,031 ms CPU (**1.5×**), `max_diff = 2.7e-4`, `cos = 1.000000`.
- **Qwen4 native vision (`prefill-hidden`):** Stage-0 hidden injection is wired end-to-end across `qwen4_session.py`, `qwen4_tokenizer.py`, `qwen4_worker.c`, `qwen4_native_host.py`, `qwen4_metal_stage.m`, and `qwen4_vulkan_stage.c`; live end-to-end verification on Qwen4-35B-A3B hardware is the next check.
- **High-res FlashAttention for `vision_bidir_attn`:** Adding shared-memory K/V tiling to `vision_bidir_attn` will further accelerate 1,000+ patch images.
- **Benchmarking `qwen3-coder-30b` & `qwen3.5-9b`:** Record live throughput numbers for `qwen3-coder-30b` (`gridXActiveTiles` + `tile=512`) and live image Q&A on `qwen3.5-9b`.
