# Quickstart

This guide takes you from zero to a working local chat and OpenAI-compatible API in a few minutes.

## 1. Install

Requires **Python 3.12+**, **Git**, and **curl** on macOS or Linux.

```sh
curl -fsSL https://raw.githubusercontent.com/ygaraty/ygaraty/main/install.sh | bash -s -- --install-only
export PATH="$HOME/.local/share/ygaraty/venv/bin:$PATH"
```

Add the `export PATH=...` line to `~/.zshrc` (macOS/Zsh) or `~/.bashrc` (Linux/Bash) so `ygaraty` works in new terminals.

Run a quick hardware check:

```sh
ygaraty doctor
```

`ygaraty doctor` checks your GPU backend (Apple Metal or Linux Vulkan) and RAM, and prints the exact command recommended for your machine. Native Metal and Vulkan workers run without Deno.

## 2. Run a model on one machine

Point `ygaraty run` at a Hugging Face GGUF repository (`org/repo:QUANT`) or any local folder where you already downloaded `.gguf` files:

```sh
# Pull from Hugging Face (reuses HF_HOME automatically if already downloaded)
ygaraty run unsloth/Qwen4-35B-A3B-GGUF:IQ2_S --open-chat

# Or point directly at a local folder or .gguf file
ygaraty run ./my-models/qwen4/ --open-chat
```

On first run, Ygaraty automatically compiles and caches its native Metal (Apple Silicon) or Vulkan (Linux) compute engine in `~/.cache/ygaraty/native/`, starts the local worker, and opens the web chat.

## 3. Run in the background & connect coding tools

To keep Ygaraty running cleanly in the background as a local OpenAI API server (plain `http://127.0.0.1:8765/v1`, no TLS cert warnings, auto-wrapped in `caffeinate` on macOS):

```sh
ygaraty run unsloth/Qwen4-35B-A3B-GGUF:IQ2_S --no-auth --bg
```

Then manage it from any terminal:

```sh
ygaraty open        # open the web chat in your browser
ygaraty connect     # print copy-paste configs for curl, Python OpenAI SDK, Cursor, Continue
ygaraty ps          # list running sessions and URLs
ygaraty logs -f     # follow live logs
ygaraty stop        # stop the background session cleanly
```

## 4. Pool two laptops over Wi-Fi

If a model is larger than one laptop's memory, split it across two devices on your local network:

**On Laptop 1 (coordinator):**
```sh
ygaraty launch unsloth/Qwen4-35B-A3B-GGUF:IQ2_S --workers 2 --splits auto --lan --warmup
```

**On Laptop 2 (worker):**
```sh
ygaraty join 'https://192.168.x.x:8765/qwen4#family=qwen4&key=...'
```

The contributor link embeds both the model's Hugging Face reference and the server's TLS certificate pin (`tls-spki`), so Laptop 2 verifies the connection, reports its hardware capabilities, receives its automatically balanced layer split, and joins without copying certificate files.

## 5. Try a tiny browser-only model (optional)

No native toolchain or local GGUF download required — runs inside Chrome or Edge WebGPU with ~1 GB GPU memory:

```sh
ygaraty launch --model qwen3.5-0.8b --num-workers 1 --open-chat
```

Open the printed contributor link in Chrome or Edge and click **Accept and contribute**. See [Public bundles](public-bundles.md) for all browser-runnable models.

## Manage cached models & benchmarks

```sh
ygaraty pull unsloth/Qwen4-35B-A3B-GGUF:IQ2_S   # pre-download without starting a server
ygaraty ls                                       # list cached GGUF models & disk usage
ygaraty bench unsloth/Qwen4-35B-A3B-GGUF:IQ2_S  # run a quick local decode speed benchmark
ygaraty rm unsloth/Qwen4-35B-A3B-GGUF           # delete a model from Ygaraty's cache
```

## Update Ygaraty

Stop any running sessions (`ygaraty stop --all`), then update without deleting cached models or workspaces:

```sh
ygaraty update
```
