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

**Run fast, private open-weight AI models on the computers you already own — on one laptop, or pooled across several over Wi-Fi.**

Ygaraty turns a MacBook, a Linux laptop, or a group of everyday devices into a fast local chat and OpenAI-compatible API server. You don't need a cloud GPU, CUDA, ROCm, or pre-packed model bundles: point Ygaraty at a Hugging Face GGUF repo or a local folder, and it automatically compiles and caches a native **Apple Metal** or **Linux Vulkan** compute engine for your GPU.

- **One command to chat & API:** Built-in web chat (Markdown, code blocks, LaTeX math, collapsible `<think>` blocks) plus an OpenAI-compatible `/v1` API with streaming, temperature/top-p sampling, and tool calling.
- **Native speed on consumer hardware:** Sparse MoE models run at interactive speeds on a single 24 GB Apple M5 — **Bienenelfe-Mini (`Q4_K_M`, 11.9B / 0.65B active)** at **108.7 tok/s** decode (**41.7 tok/s** on AMD Radeon 680M via Native Vulkan Tape), **Qwen3-Coder-30B-A3B (`Q4_K_M`)** at **47.4–48.4 tok/s** decode (**429 tok/s** 1K prefill, `32/32` parity), and **Qwen4-35B-A3B (`IQ2_S`)** at **38.6 tok/s** plain / **44.9 tok/s** with MTP `K=1` (**14.8 tok/s** on AMD Radeon 680M, **22.9 tok/s** across 2 laptops over Wi-Fi). **Inkling-2-Mini (`IQ4_NL`, 26.4B / 3.4B active looped MoE)** also runs sharded across M5 + AMD over LAN at **7.2 tok/s**.
- **Pool multiple devices when a model is too big for one:** Split a model across laptops over Wi-Fi (`--lan`) or the internet (`--public`), or invite browser WebGPU contributors with a single link.
- **Open distributed compute & training research:** Built on an open compiler, Tape IR, and execution engine, with ongoing [DiLoCo distributed training](docs/distributed-training.md) research.

---

## Install (30 seconds)

Requires **Python 3.12+**, **Git**, and **curl** for the coordinator CLI. Native Metal (macOS) and Vulkan (Linux) contributors run as standalone C binaries with **no Deno and no Python required on worker machines**.

```sh
curl -fsSL https://raw.githubusercontent.com/ygaraty/ygaraty/main/install.sh | bash -s -- --install-only
export PATH="$HOME/.local/share/ygaraty/venv/bin:$PATH"
```

*(Add the `export PATH=...` line to `~/.zshrc` or `~/.bashrc` to keep `ygaraty` available in new terminals. Run `ygaraty update` anytime to upgrade without deleting cached models.)*

Run `ygaraty` for a short guide, `ygaraty --help` for all commands or `ygaraty --version` to check your installation. See the [command reference](docs/commands.md) for examples.

Check your hardware and compare model sizes. The recommendation uses total system RAM. Check available GPU memory separately.

```sh
ygaraty doctor
ygaraty models
ygaraty run --dry-run
```

With no model specified, `ygaraty run` opens a picker in an interactive terminal unless a saved configuration supplies the model. Add `--dry-run` to preview a selection before downloading anything. See [shell completion](docs/commands.md#shell-completion) for Bash, Zsh and Fish setup.

---

## Simple Examples to Run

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
ygaraty run unsloth/Qwen4-35B-A3B-GGUF:IQ2_S --no-auth --bg

ygaraty open        # open the web chat in your browser
ygaraty connect     # print copy-paste configs for curl, Python OpenAI SDK, Cursor, and Continue
ygaraty ps          # see running sessions, URLs, and uptime
ygaraty logs -f     # tail live logs
ygaraty stop        # cleanly stop the background server & worker
```

### 3. Pool two laptops over Wi-Fi

Have a Mac and a Linux laptop on the same Wi-Fi? Split a large model across both machines with **two commands** (TLS certificates are pinned automatically inside the link — no manual cert copying):

**On Laptop 1 (host):**
```sh
ygaraty launch unsloth/Qwen4-35B-A3B-GGUF:IQ2_S --workers 2 --splits auto --lan --warmup
```

**On Laptop 2 (join using the link printed by Laptop 1):**
```sh
ygaraty join 'https://192.168.x.x:8765/qwen4#family=qwen4&key=...'
```

*(With `--splits auto`, both machines report their RAM and bandwidth on join and Ygaraty automatically balances layers across heterogeneous GPUs. If Laptop 2 already has the GGUF folder locally, pass `--model ./my-hf-folder/` to skip downloading.)*

### 4. Try a tiny model in your browser (no native build needed)

Want to test distributed WebGPU inference right in Chrome or Edge with ~1 GB of GPU memory?

```sh
ygaraty launch --model qwen3.5-0.8b --num-workers 1 --open-chat
```

Open the printed contributor link in Chrome or Edge and click **Accept and contribute**.

---

## Everyday CLI Commands

| Command | What it does |
| --- | --- |
| `ygaraty run [MODEL]` | Start a one-worker chat and API session. Follow the startup instructions to connect a GPU |
| `ygaraty launch MODEL --workers N --lan` | Start a multi-device coordinator on your LAN (`--public` for internet tunnel) |
| `ygaraty join <URL>` | Join an existing session as a GPU worker (alias for `ygaraty contribute`) |
| `ygaraty doctor` | Inspect GPU, RAM, Metal/Vulkan toolchain, and recommended model/quant |
| `ygaraty bench MODEL` | Run a quick local decode benchmark (`tok/s`, latency, memory pressure) |
| `ygaraty models` | Compare default quantizations, download sizes and estimated RAM |
| `ygaraty models info NAME` | Show the Hugging Face source and validation evidence |
| `ygaraty pull / ls / rm` | Download, list, or remove locally cached GGUF models |
| `ygaraty ps / open / logs / stop` | Manage background (`--bg`) sessions |
| `ygaraty connect` | Print ready-to-paste client configs for `curl`, OpenAI SDK, Cursor, Continue |

---

## Measured Performance

Real measurements on consumer laptops (full details in [TESTED.md](TESTED.md), [docs/model-review.md](docs/model-review.md), and [docs/qwen4.md](docs/qwen4.md)).

### Sparse MoE (~3B Active Parameters): Qwen3-Coder-30B & Qwen4-35B

| Model | Active / Total | Hardware | Backend | Context | Measured Speed |
| --- | :---: | --- | --- | ---: | --- |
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
