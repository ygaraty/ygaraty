# Muse-Glimmer-1.5-30B-NVFP4 (Native Sharded Safetensors + Metal 4 + Vulkan + DFlash-2)

Ygaraty natively executes [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) directly from its sharded ModelOpt `.safetensors` files (17.4 GB total) — no GGUF conversion required — across:

- **Single-worker Apple Silicon (Metal / Metal 4 `mpp::tensor_ops::matmul2d`)** with optional **DFlash-2** speculative decoding ([`Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), 1.87 GB).
- **Heterogeneous multi-worker splits (Apple Metal + AMD Vulkan)** using `StageImageV2` direct `"safetensors"` byte-slice buffers.

## Quick Start

```bash
# 1. Pull the 17.4 GB NVFP4 checkpoint + 1.87 GB DFlash-2 assistant
ygaraty pull muse-glimmer-1.5-30b-nvfp4

# 2. Run single-worker OpenAI-compatible server (auto-detects Metal 4 + DFlash-2)
ygaraty run muse-glimmer-1.5-30b-nvfp4 --port 8080
```

### Distributed Multi-Worker (Metal + Vulkan)

```bash
# Stage 0 on Apple M5 (Metal)
python -m ygaraty.models.muse_glimmer_runner worker \
  --model-dir ~/.cache/ygaraty/models/Muse-Glimmer-1.5-30B-NVFP4 \
  --first 0 --last 38 --backend metal --context 8192 --port 8761

# Stage 1 on AMD Radeon 680M (Vulkan)
python -m ygaraty.models.muse_glimmer_runner worker \
  --model-dir ~/.cache/ygaraty/models/Muse-Glimmer-1.5-30B-NVFP4 \
  --first 38 --last 52 --backend vulkan --context 8192 --port 8762

# Generate or serve across both stages
python -m ygaraty.models.muse_glimmer_runner serve \
  --tokenizer ~/.cache/ygaraty/models/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json \
  --stages http://192.168.2.119:8761,http://127.0.0.1:18762 --port 8080
```

## Verified Benchmarks (Apple M5 24 GiB & AMD Radeon 680M, 8k ctx)

| Setup | Prefill (warm) | Decode (prose) | Decode (Python coding) |
| --- | --- | --- | --- |
| **M5 + AMD** (`[0,38)` Metal + `[38,52)` Vulkan) | 7.90 tok/s | 4.65 tok/s | — |
| **M5 Single-Worker** (`[0,52)`, no drafter) | 9.65 tok/s | 7.84 tok/s (`122.9 GB/s`) | 7.84 tok/s |
| **M5 + DFlash-2 + Metal 4 `matmul2d`** (adaptive `B=1/8/16`) | **75.14 tok/s** | **8.07–9.80 tok/s** | **26.9–27.5 tok/s** (`7.53 tok/step`) |

## Key Architecture & Kernel Details

- **NVFP4 W4A16 (`FP4 E2M1` + `FP8 E4M3FN` per-16 scale + `FP32` `weight_scale_2`):** `muse_glimmer_nvfp4.metal`, `muse_tensor_nvfp4.metal` (Metal 4 `mpp::tensor_ops::matmul2d`), and `muse_glimmer_nvfp4.comp` (Vulkan 1.1).
- **Muse-Glimmer-1.5 text specifics:** weightless RMSNorm on `embed_tokens`, Gemma-style `(1 + w)` sandwich RMSNorms (`rms_norm_eps=1e-5`, `post_norm_eps=1e-8`), 3:1 sliding-window (`2048`, NEOX RoPE $\theta=500{,}000$) / global NoPE attention, weightless FP32 QK-norm + `qk_scale_factor / sqrt(head_dim)`, per-element sigmoid attention gate (`self_attn.gate_proj`), and scaled tanh logit softcapping.
- **Vision tower (`MXFP8`):** OCP `MXFP8` (`F8_E4M3` + `E8M0` per-32 scale) dequantizer (`safetensors_index.py`), Metal `muse_mxfp8_gemm` (`muse_vision_mxfp8.metal`), and `inspect_muse_vision_safetensors` (`ygaraty/multimodal/muse_vision.py`).
