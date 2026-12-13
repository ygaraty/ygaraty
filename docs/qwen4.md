# Qwen4-35B-A3B Guide

Ygaraty runs **Qwen4-35B-A3B** (35B sparse MoE, 3B active parameters, 32K–128K QSA sparse attention) with **zero-config native GPU stages**:

- **Apple Silicon (Native Metal):** Single-`MTLCommandBuffer` 40/40 resident IQ MoE + native `Q4_0` MTP & DFlash2 drafters — **38.6 tok/s** plain, **44.9 tok/s** with MTP `K=1` on a 24 GB Apple M5.
- **Linux AMD / Intel / NVIDIA (Native Vulkan 1.2/1.3):** Zero-ROCm C99 + GLSL 450 compute stage with forced wave32 and MoE specialization constants — **13.7–14.8 tok/s** full 40/40 resident on an AMD Radeon 680M laptop iGPU with `0.00` memory pressure.
- **WebGPU fallback (`--backend webgpu`):** Cross-platform hybrid GPU + CPU experts for environments without a local C/shader compiler.

## Quickest Way to Run (1 Laptop)

Requires `clang` (macOS) or `glslc` + `gcc` + `libvulkan` (Linux) — **no Deno required** (and native contributors run as a standalone zero-Python C binary `ygaraty-qwen4-worker` when `libcurl` + `json-c` + `libcrypto` headers are present). Check your setup with `ygaraty doctor`.

```sh
# Run directly from Hugging Face (auto-builds Metal/Vulkan stage on first run)
ygaraty run unsloth/Qwen4-35B-A3B-GGUF:IQ2_S --open-chat

# Or run from a local folder of GGUF shards you already downloaded
ygaraty run ./my-qwen4-folder/ --open-chat

# Background server for Cursor / Continue / Python OpenAI SDK (no auth on 127.0.0.1)
ygaraty run unsloth/Qwen4-35B-A3B-GGUF:IQ2_S --no-auth --bg
ygaraty connect
```

### Auto-Discovered Sidecars

If you place any of these next to your GGUF shards in the same folder, Ygaraty discovers and uses them automatically:

- `mtp-*.gguf` — Native `Q4_0` Multi-Token Prediction (MTP) speculative head (`--speculative auto`, `--draft-tokens 1`)
- `dflash/` (`config.json` + `model.safetensors`) — DFlash2 speculative drafter (`--drafter ./dflash --draft-tokens 3`)
- `*-ngram*.gguf` — Per-Layer Embedding (PLE) n-gram shard

## Split Across 2 Laptops Over Wi-Fi

Laptop 1 hosts the coordinator and runs the first worker. Laptop 2 runs
the second worker. Both need the same model. Preview the download and disk
requirements first.

On laptop 1, start the coordinator and keep this terminal open.

```sh
ygaraty launch unsloth/Qwen4-35B-A3B-GGUF:IQ2_S --workers 2 --splits auto --lan --warmup --show-invite --open-chat
```

In a second terminal on laptop 1, join as worker 0.

```sh
ygaraty join --runtime native --slot 0
```

On laptop 2, join as worker 1.

```sh
ygaraty join --runtime native --slot 1
```

Paste the complete contributor invitation at each hidden prompt. It includes
the model reference and TLS certificate pin. Keep it private. When both
workers finish loading and chat shows **Ready**, send a message on laptop 1.

Pass `--model ./local-folder/` on `ygaraty join` if the weights are already on disk, `--splits 0,16,40` to override `--splits auto`, or `--backend metal|vulkan|webgpu` to override auto-detection.

## Useful Options

- `--splits auto` (or `0,16,40`) — automatically balance layers across heterogeneous workers based on reported RAM and bandwidth
- `--quant IQ2_S` / `Q4_K_M` — select a quantization when pointing at a multi-quant repo or folder
- `--context 32768` (up to `131072` with QSA sparse attention)
- `--max-tokens 4096` — default reply cap
- `--speculative off` — disable speculative decoding (`K=0`)
- `--backend auto|metal|vulkan|webgpu` — force a specific compute backend
- **Sampling & Tool Calling:** `/v1/chat/completions` supports `temperature` (`0.0`–`2.0`), `top_p`, `top_k`, `seed`, and OpenAI `tools` / `tool_choice` (`<tool_call>` parsing).

## Benchmark Locally

```sh
ygaraty bench unsloth/Qwen4-35B-A3B-GGUF:IQ2_S
```

## Research & Performance Details

- [Qwen4-35B-A3B over Wi-Fi: 31.95 tok/s aggregate, 13.03 tok/s single-chat (MTP), and 32K context](../research/qwen4-hybrid-moe-mtp-32k.md)
- [Qwen4 inference performance development](../research/qwen4-performance-development.md)
