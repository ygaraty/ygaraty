<p align="center">
  <img src="assets/ygaraty-horizontal-black.svg" alt="Ygaraty" width="640">
</p>

<p align="center">
  <a href="https://ygaraty.github.io/ygaraty/">Documentation</a> ·
  <a href="docs/quickstart.md">Quickstart</a> ·
  <a href="docs/qwen4.md">Qwen4-35B Guide</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="TESTED.md">Benchmarks</a> ·
  <a href="research/README.md">Research</a>
</p>

**Run open-weight models on one computer or share the work across several.**

Start a terminal chat, use the built-in web interface, or connect an
OpenAI-compatible client. Ygaraty uses Metal on Apple silicon and Vulkan
on supported Linux GPUs. You can also invite browser workers over WebGPU.

![Ygaraty web chat showing a Python answer from Qwen3.5-0.8B](docs/assets/web-chat.png)

[First chat recording](docs/assets/first-run.cast) (cached weights, replay with `asciinema play docs/assets/first-run.cast`)

[Remote workers](docs/ssh.md) · [Hardware calculator](docs/commands.md#plan-hardware-and-manage-transfers) · [Chat tools](docs/daily-use.md#compare-two-sessions)

## Install

Install the coordinator CLI with **Python 3.12+**, **Git**, and **curl**.
For [managed SSH runs](docs/ssh.md), install Python and Ygaraty on each
worker too.
Standalone native Metal and Vulkan contributor binaries can run without
Python or Deno.

```sh
curl -fsSL https://raw.githubusercontent.com/ygaraty/ygaraty/main/install.sh | bash -s -- --install-only
export PATH="$HOME/.local/share/ygaraty/venv/bin:$PATH"
```

*(Add the `export PATH=...` line to `~/.zshrc` or `~/.bashrc` to keep `ygaraty` available in new terminals. Run `ygaraty update` anytime to upgrade without deleting cached models.)*

Run `ygaraty` for a short guide, `ygaraty --help` for all commands or `ygaraty --version` to check your installation. See the [command reference](docs/commands.md) for examples.

## Your first conversation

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

Use `ygaraty doctor` to check your hardware or `ygaraty models` to compare
models. Run `ygaraty run` in a terminal to pick one interactively.

---

![A terminal conversation with Qwen3.5-0.8B and its exit summary](docs/assets/terminal.png)

## Choose a model for your hardware

Run `ygaraty doctor` for current memory and toolchain information. Leave
room for the OS and other apps. These estimates come from the
[registry](ygaraty/backends/webgpu/models.toml) with one worker, one chat
and the default context. Check free disk separately with `ygaraty run MODEL --dry-run`.

| Model | Quantization | Weights | Estimated RAM |
| --- | --- | ---: | ---: |
| `qwen3.5-0.8b` | Q4_K_M | 0.53 GB | 1.03 GiB |
| `s5-nano` | Q4_K_M | 2.78 GB | 3.17 GiB |
| `qwen3.5-9b` | Q4_K_M | 5.68 GB | 6.08 GiB |
| `qwen3.8-27b` | Q4_K_M | 16.81 GB | 18.18 GiB |
| `qwen3-coder-30b` | Q4_K_M | 18.56 GB | 19.39 GiB |
| `qwen4-35b-a3b` | IQ2_S | 25.54 GB | 26.48 GiB |

Individual configurations can use less memory. For example, the
[Qwen4 run on a 24 GB M5](docs/qwen4.md) keeps the large n-gram table
on disk. See [measured performance](TESTED.md) for tested configurations.

## More ways to run

### 1. Run a 35B model on one laptop (Chat + OpenAI API)

Point `ygaraty run` at a Hugging Face GGUF repo or any folder where you already downloaded `.gguf` files. Ygaraty reuses `HF_HOME` if you already have the weights, auto-builds the native Metal/Vulkan engine on first run, and opens chat:

```sh
# Directly from Hugging Face or by model registry alias (downloads once, then reuses cache)
ygaraty run unsloth/Qwen4-35B-A3B-GGUF:IQ2_S --open-chat
ygaraty run qwen3-coder-30b --open-chat

# Or from a local folder of GGUF files you already downloaded
ygaraty run ./my-hf-download-folder/ --open-chat
```

### 2. Run in the background & connect Cursor, Cline, Python, or `curl`

On loopback (`127.0.0.1`), Ygaraty serves plain HTTP — add `--no-auth` and `--bg` for a zero-friction local OpenAI server (automatically wrapped in `caffeinate` on macOS so your laptop stays awake):

```sh
ygaraty run qwen3.5-0.8b --no-auth --bg

ygaraty ps          # wait for ready, then open chat
ygaraty open
ygaraty connect     # print copy-paste configs for curl, Python OpenAI SDK, Cursor, and Continue
ygaraty ps          # see running sessions, URLs, and uptime
ygaraty logs -f     # tail live logs
ygaraty history     # find previous runs and their performance
ygaraty stop        # cleanly stop the background server & worker
```

### 3. Use SSH workers

For Qwen4 with one [trusted SSH profile](docs/ssh.md#lightweight-qwen4-coordinator),
keep the web chat and API on this computer and the weights on the worker.

```sh
ygaraty run qwen4-35b-a3b --remote studio --open-chat
```

For a terminal prompt, replace `--open-chat` with `--terminal-chat`.
This works with one or more SSH workers and needs no local model.

To split a model across [two configured profiles](docs/ssh.md#split-a-model-across-ssh-workers),
repeat `--remote` in layer order. The coordinator stays on your computer. The same command works with `qwen3-coder-30b`.

```sh
ygaraty run qwen3.8-27b --remote first --remote second --open-chat
ygaraty status 8765
ygaraty stop 8765
```

### 4. Pool two laptops over Wi-Fi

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

### 5. Try a tiny model in your browser (no native build needed)

Want to test distributed WebGPU inference right in Chrome or Edge with ~1 GB of GPU memory?

```sh
ygaraty launch --model qwen3.5-0.8b --num-workers 1 --show-invite --open-chat
```

Open the printed contributor link in Chrome or Edge and click **Accept and contribute**.

---

## Everyday CLI Commands

See [daily use and offline chat](docs/daily-use.md) or
[private access over SSH](docs/ssh.md).

| Command | What it does |
| --- | --- |
| `ygaraty run [MODEL]` | Start a one-worker chat and API session. The local worker starts automatically |
| `ygaraty launch MODEL --workers N --lan` | Start a multi-device coordinator on your LAN (`--public` for internet tunnel) |
| `ygaraty join <URL>` | Join an existing session as a GPU worker (alias for `ygaraty contribute`) |
| `ygaraty doctor` | Inspect GPU, RAM, Metal/Vulkan toolchain, and recommended model/quant |
| `ygaraty bench MODEL` | Run a quick local decode benchmark (`tok/s`, latency, memory pressure) |
| `ygaraty models` | Compare default quantizations, download sizes and estimated RAM |
| `ygaraty models info NAME` | Show the Hugging Face source and validation evidence |
| `ygaraty pull / ls / rm` | Download, list, or remove locally cached GGUF models |
| `ygaraty workspace list` | [Inspect local workspaces](docs/daily-use.md#manage-local-workspaces), shared weights and reclaimable space |
| `ygaraty workspace clear --dry-run` | Preview removal of local runs, including their keys and logs |
| `ygaraty cache clear --dry-run` | [Preview local cleanup](docs/daily-use.md#free-disk-space) with file counts and estimated space savings |
| `ygaraty cache` | Inspect disk usage, partial downloads and prepared bundles |
| `ygaraty ps / status / open / logs / stop` | Manage background (`--bg`) sessions |
| `ygaraty connect` | Print ready-to-paste client configs for `curl`, OpenAI SDK, Cursor, Continue |

---

## Measured Performance

Real measurements on consumer laptops (full details in [TESTED.md](TESTED.md), [docs/model-review.md](docs/model-review.md), and [docs/qwen4.md](docs/qwen4.md)).

### Sparse MoE models

| Model | Active / Total | Hardware | Backend | Context | Measured Speed |
| --- | :---: | --- | --- | ---: | --- |
| **Bienenelfe-Mini (`Q4_K_M`)** | 0.65B / 11.9B | Apple M5 (24 GB) | Native Metal Tape | 2,048 | **108.7 tok/s** decode |
| **Bienenelfe-Mini (`Q4_K_M`)** | 0.65B / 11.9B | AMD Radeon 680M | Native Vulkan Tape | 2,048 | **41.7 tok/s** decode |
| **Inkling-2-Mini (`IQ4_NL`)** | 3.4B / 26.4B | Apple M5 + AMD Radeon 680M (2 workers, SSH) | Native Metal + Vulkan | 2,048 | [Recovery and restart](research/qwen3-coder-ssh-recovery.md) |
| **Inkling-2-Mini (`IQ4_NL`)** | 3.4B / 26.4B | Apple M5 + AMD Radeon 680M (2 workers, LAN) | Deno WebGPU Metal + Vulkan | 1,024 | **7.2 tok/s** decode |
| **Qwen3-Coder-30B-A3B (`Q4_K_M`)** | 3.3B / 30.5B | Apple M5 (24 GB, 1 worker) | Native Metal Tape (48/48 MoE, `17.5 GiB`) | 2,048 | **47.4–48.4 tok/s** decode · **167 tok/s** short / **429 tok/s** 1K prefill (`32/32` parity; `471 tok/s` at `tile=512`) |
| **Qwen4-35B-A3B (`IQ2_S`)** | 3B / 35B | Apple M5 (24 GB, 1 worker) | Native Metal (40/40 resident MoE) | 32,768 | **38.6 tok/s** plain · **44.9 tok/s** with MTP `K=1` |
| **Qwen4-35B-A3B (`IQ2_S`)** | 3B / 35B | AMD Radeon 680M (28 GB RAM, 1 worker) | Native Vulkan (40/40 resident MoE) | 32,768 | **13.7–14.8 tok/s** (`0.00` memory pressure) |
| **Qwen4-35B-A3B (`IQ2_S`)** | 3B / 35B | AMD Linux + Apple M5 (2 workers, Wi-Fi) | Native Vulkan + Native Metal (DFlash2 `K=3` / MTP) | 32,768 | **22.9 tok/s** single-chat (DFlash2 `K=3`) · **31.95 tok/s** aggregate multi-chat |

### Dense & Hybrid Models (Qwen3.5 / S5-Nano / Qwen3.8-27B)

| Model | Hardware | Backend | Context | Measured Speed |
| --- | --- | --- | ---: | --- |
| **Qwen3.5-0.8B (`Q4_K_M`)** | Apple M5 (24 GB, 1 worker) | Native Metal Tape (tensor prefill) | 32,768 | **165.9 tok/s** decode · **4,277 tok/s** prefill (`16/16` parity) |
| **S5-Nano (`Q4_K_M`)** | Apple M5 (24 GB, 1 worker) | Native Metal Tape (tensor prefill) | 32,768 | **41.5 tok/s** decode · **790 tok/s** prefill (`16/16` parity) |
| **Qwen3.5-9B (`Q4_K_M`)** | Apple M5 (24 GB, 1 worker) | Native Metal Tape (tensor prefill) | 32,768 | **22.0 tok/s** decode · **527 tok/s** prefill (`16/16` parity) |
| **Qwen3.8-27B (`Q4_K_M`)** | Apple M5 (24 GB, 1 worker) | Native Metal Tape (`0.8B` draft + 5-tok verify) | 2,048 | **8.83–8.99 tok/s** decode (vs `llama.cpp` `7.69`) · **138 tok/s** prefill (`48/48` parity) |
| **Qwen3.8-27B (`Q4_K_M`)** | AMD Radeon 680M + Apple M5 (2 workers) | Native Vulkan + Native Metal Tape | 2,048 | **6.26 tok/s** decode · **136 tok/s** prefill |

---

## Distributed Training (Open Research)

Ygaraty also includes experimental **DiLoCo** distributed training with Adam or Muon over our Tape IR and WebGPU engine (1–4 contributors, GPU-resident local steps):

```sh
python -m pip install -e '.[server]'
ygaraty train serve --dataset fashion-mnist --num-workers 2 \
  --optimizer muon --local-steps 8 --batch-size 16 --rounds 10 \
  --run-dir runs/fashion-muon --open-browser
```

See the [DiLoCo training guide](docs/distributed-training.md) and [public research reports](research/README.md#reports) for methods, benchmarks, and limitations.

---

## Documentation & Contributing

- [Quickstart](docs/quickstart.md) · [Qwen4-35B Guide](docs/qwen4.md) · [API & SDKs](docs/api.md) · [CLI Reference](docs/commands.md)
- [Contributing a GPU](docs/contributing-gpu.md) · [Advanced Settings](docs/advanced.md) · [Troubleshooting](docs/troubleshooting.md) · [Python API](docs/python-api.md)
- Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [DEV.md](DEV.md).

[MIT Licensed](LICENSE)
