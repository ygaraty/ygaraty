# Welcome to Ygaraty

**Ygaraty lets you run fast, private open-weight AI models on the laptops and desktops you already own — on a single machine, or pooled together across your Wi-Fi.**

You get a built-in web chat (with Markdown, code blocks, LaTeX math, and collapsible `<think>` blocks) and a standard OpenAI-compatible `/v1` API (with streaming, sampling, and tool calling) — without needing CUDA, ROCm, or cloud GPUs.

## Start in 2 minutes

1. **[Quickstart](quickstart.md)** — Install Ygaraty, run `ygaraty doctor`, and start chatting with one command (`ygaraty run`).
2. **[Qwen4-35B-A3B Guide](qwen4.md)** — Run a 35B MoE model at up to **44.9 tok/s** on Apple Silicon (Native Metal) or **14.8 tok/s** on AMD Linux laptops (Native Vulkan), or split it across two laptops over Wi-Fi.
3. **[Connect Your Apps](api.md)** — Use `ygaraty connect` to wire Ygaraty into `curl`, Python (`openai`), Cursor, Cline, or Continue.
4. **[Share GPUs Across Devices](contributing-gpu.md)** — Pool multiple laptops over `--lan` or `--public`, or invite browser WebGPU contributors with one link.

## Everyday use

- [Manage chats, sessions and cached models](daily-use.md)
- [Open a remote chat through SSH](ssh.md)

## Go Deeper

- **Architecture:** [Compiler, Distributed Planner, Kernel Registry & Zero-Python Contributors](architecture.md)
- **Reference:** [CLI commands](commands.md) · [Advanced settings](advanced.md) · [Troubleshooting](troubleshooting.md)
- **Model sources & preparation:** [Hugging Face models](public-bundles.md) · [Model bundles](model-bundles.md) · [WebRTC & TURN](turn.md) · [Kyse models](kyse.md)
- **Framework & Training Research:** [Python API & Tape IR](python-api.md) · [DiLoCo distributed training](distributed-training.md) · [Native peer-tree training](native-training.md)
