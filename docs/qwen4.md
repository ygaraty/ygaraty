# Qwen4-35B-A3B with `ygaraty launch`

Ygaraty runs **Qwen4-35B-A3B (`Q4_K_M`)** through the standard `ygaraty launch`
and `ygaraty contribute --runtime native` workflow, serving both the built-in
web chat UI and the OpenAI-compatible `/v1` API.

By default, `ygaraty launch qwen4-35B-A3B` configures:

- **2 native contributors** with a **16 / 24** layer split (`[0, 16)` on slot 0, `[16, 40)` on slot 1)
- **Hybrid GPU-resident `Q4_K` MoE** (up to 10 GPU MoE layers on Linux Vulkan / 20 GPU MoE layers on macOS Metal, remaining layers on packed CPU experts)
- **32,768-token context** using FP16 KV caches and 32K QSA sparse attention (**2,048** default / up to **8,192** max output tokens)
- **Native `Q4_0` MTP speculative decoding** (`--mtp-drafts 1`, auto-discovered when `mtp-Qwen4-35B-A3B-Q4_0.gguf` sits next to the shards; `--mtp-drafts 0` disables)
- **Optional startup warmup** (`--warmup`) so WGSL shaders and OS page caches are hot before the first chat
- **True 2-row microbatching** (`YGARATY_DECODE_BATCH_MAX=2`) when serving multiple concurrent chats (`--slots 2` or `--slots 4`)
- **Built-in Web Chat UI** with streaming Markdown, copyable code blocks, inline/display LaTeX (KaTeX), live `tok/s`, and a 32K context meter

## Prerequisites

Install the optional tokenizer dependency from this checkout:

```bash
python -m pip install -e '.[qwen4]'
```

Each contributor machine needs:
- **Deno 2** with hardware WebGPU support (tested with 2.9.8)
- The local C/wgpu native library (`libygaraty.dylib` on macOS, `libygaraty.so` on Linux) and optional packed CPU expert library
- All three `Qwen4-35B-A3B-Q4_K_M-*.gguf` shards from the
  [pinned GGUF release](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/06c1bf24df22f0045948928730f4ac8169a81f30)
  (32.90 GB total), placed in `~/.cache/ygaraty/models/qwen4-35b-a3b/06c1bf24df22f0045948928730f4ac8169a81f30/`
  or passed via `--checkpoint FIRST_SHARD.gguf`.

## Launch on a LAN

Start the coordinator on the host machine (for example, an Apple M5 on your LAN):

```bash
ygaraty launch qwen4-35B-A3B --lan auto --port 18888 --warmup
```

This prints:
- A contributor invitation URL (`https://<host>:18888/qwen4#family=qwen4&key=...`)
- Once both contributors join, a private **Web chat** URL (`https://<host>:18888/chat#key=...`) and `/v1` API endpoint.

## Connect Contributors

On **Worker 0** (e.g., Linux Radeon 680M, layers `[0, 16)`):

```bash
YGARATY_LAN_CERT=/path/to/cert.pem \
ygaraty contribute "https://<host>:18888/qwen4#family=qwen4&key=..." \
  --runtime native \
  --qwen4-gguf /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --native-library /path/to/libygaraty.so \
  --cpu-expert-library /path/to/libexpert-batch.so \
  --cpu-expert-threads 8 \
  --slot 0
```

On **Worker 1** (e.g., Apple M5, layers `[16, 40)`):

```bash
YGARATY_LAN_CERT=/path/to/cert.pem \
ygaraty contribute "https://<host>:18888/qwen4#family=qwen4&key=..." \
  --runtime native \
  --qwen4-gguf /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --native-library /path/to/libygaraty.dylib \
  --cpu-expert-library /path/to/cpu-pool.dylib \
  --cpu-expert-threads 4 \
  --slot 1
```

## Research & Performance

- [Qwen4-35B-A3B over Wi-Fi: 31.95 tok/s aggregate, 13.03 tok/s single-chat (MTP), and 32K context](../research/qwen4-hybrid-moe-mtp-32k.md)
- [Qwen4 inference performance development](../research/qwen4-performance-development.md)
