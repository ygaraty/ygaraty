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

Try Qwen3.5-0.8B first. Its quantized weights are about 530 MB. The preview
estimates additional disk space for the download and prepared model.

```sh
ygaraty run qwen3.5-0.8b --dry-run
ygaraty run qwen3.5-0.8b --open-chat
```

Wait for **Ready**, then ask **What is 7 times 8?** in the browser or
terminal. Type `/exit` in the terminal to stop before trying another example.
The first run downloads weights and builds the native GPU engine. Later
runs reuse those files.

For larger models, see the [Qwen4 guide](qwen4.md). You can also pass a
local folder or a GGUF file to `ygaraty run`.

## 3. Run in the background & connect coding tools

To keep Ygaraty running cleanly in the background as a local OpenAI API server (plain `http://127.0.0.1:8765/v1`, no TLS cert warnings, auto-wrapped in `caffeinate` on macOS):

```sh
ygaraty run qwen3.5-0.8b --no-auth --bg
```

Then manage it from any terminal:

```sh
ygaraty ps          # wait for ready, then open chat
ygaraty open
ygaraty connect     # print copy-paste configs for curl, Python OpenAI SDK, Cursor, Continue
ygaraty logs -f     # follow live logs
ygaraty stop        # stop the background session cleanly
```

## 4. Pool two laptops over Wi-Fi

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

## 5. Try a tiny browser-only model (optional)

No native toolchain or local GGUF download required — runs inside Chrome or Edge WebGPU with ~1 GB GPU memory:

```sh
ygaraty launch --model qwen3.5-0.8b --num-workers 1 --show-invite --open-chat
```

Open the printed contributor link in Chrome or Edge and click **Accept and contribute**. See [Public bundles](public-bundles.md) for all browser-runnable models.

## Manage cached models & benchmarks

```sh
ygaraty pull unsloth/Qwen4-35B-A3B-GGUF:IQ2_S   # pre-download without starting a server
ygaraty ls                                       # list cached GGUF models & disk usage
ygaraty bench unsloth/Qwen4-35B-A3B-GGUF:IQ2_S  # run a quick local decode speed benchmark
ygaraty rm unsloth/Qwen4-35B-A3B-GGUF           # delete a model from Ygaraty's cache
```

To preview a broader cleanup on this computer, run `ygaraty cache clear --dry-run`.
Run `ygaraty cache clear` to review the same categories and confirm deletion.
See [Free disk space](daily-use.md#free-disk-space) for example output and SSH options.

## Update Ygaraty

Stop any running sessions (`ygaraty stop --all`), then update without deleting cached models or workspaces:

```sh
ygaraty update
```
