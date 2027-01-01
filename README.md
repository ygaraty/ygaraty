<p align="center">
  <img src="assets/ygaraty-horizontal-black.svg" alt="Ygaraty" width="640">
</p>

<p align="center">
  <a href="https://ygaraty.github.io/ygaraty/">Documentation</a> ·
  <a href="docs/quickstart.md">Quickstart</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/distributed-training.md">Distributed Training</a> ·
  <a href="TESTED.md">Benchmarks</a> ·
  <a href="research/README.md">Research</a>
</p>

**Ygaraty is a general distributed computing framework for heterogeneous GPUs — where inference and training are user-level workloads.**

Define computation once as a **`Tape` / `ShapeTape`** graph. Ygaraty's compiler, memory arena, and heterogeneous planners lower and partition it across **Apple Metal**, **Linux Vulkan**, **AMD ROCm/HIP**, and **browser WebGPU** — whether you are serving a 35B model across two laptops or training a Transformer over LAN with DiLoCo and 1F1B pipelining.

```
  User-Level Workloads (Inference · Training · Custom Tensor Graphs)
                                │
                                ▼
                    Tape / ShapeTape Graph
                                │
        ┌───────────────────────┴───────────────────────┐
        ▼                                               ▼
  Compiler & Planners (`ygaraty/compiler/`)       Serving & Training
  - graph/    : autodiff, Task DAG, collectives,  - serving/     : CLI, OpenAI/Chat HTTP, SSH fleet
                AdamW/Muon optimizer passes       - training/    : DiLoCo, 1F1B, Alpa, YGT1 TCP/HTTP
  - stage_ir/ : StageImageV2, arena, layers/,     - checkpoints/ : GGUF & safetensors loaders
                unified kernel registry           - models/      : pure ShapeTape recipes
  - planners/ : exact-DP stage split, ExecutionDAG,
                Alpa intra/inter-op + hybrid islands
                                │
                                ▼
     Heterogeneous Execution (`Metal` · `Vulkan` · `ROCm/HIP` · `WebGPU`)
```

![Ygaraty web chat showing a Python answer from Qwen3.5-0.8B](docs/assets/web-chat.png)

[First chat recording](docs/assets/first-run.cast) (cached weights, replay with `asciinema play docs/assets/first-run.cast`)

[Framework Architecture](docs/architecture.md) · [Declarative Recipes](docs/recipes.md) · [Inference](docs/inference.md) · [Training](docs/training.md) · [Remote workers](docs/ssh.md)

---

## Core Design Principles

1. **One graph abstraction (`Tape` / `ShapeTape`):** Models and training recipes declare computation graphs and persistent states — never backend-specific loops, arenas, or HTTP servers.
2. **Layer/kernel-oriented compilation, never per-model silos:** `ygaraty/compiler/stage_ir/` dispatches by Tape op capabilities (not model names). Adding a new model whose layers are covered only requires a `ShapeTape` recipe in `ygaraty/models/`.
3. **Heterogeneous by default:** Exact-DP planners (`gguf_planner`, `training_planner`, `ExecutionDAG`) partition work across asymmetric machines (e.g. Apple Silicon Metal + Linux AMD Vulkan + AMD ROCm/HIP + browser WebGPU).
4. **Zero-Python native contributors:** Orchestration and compilation stay in Python; GPU workers run as standalone C/Metal/Vulkan/HIP runtimes or browser WebGPU tabs.

---

## Install

Install the coordinator CLI with **Python 3.12+**, **Git**, and **curl**. For [managed SSH runs](docs/ssh.md), install Python and Ygaraty on each worker too. Standalone native Metal and Vulkan contributor binaries can run without Python or Deno.

```sh
curl -fsSL https://raw.githubusercontent.com/ygaraty/ygaraty/main/install.sh | bash -s -- --install-only
export PATH="$HOME/.local/share/ygaraty/venv/bin:$PATH"
```

*(Add `export PATH=...` to `~/.zshrc` or `~/.bashrc` to keep `ygaraty` available in new terminals. Run `ygaraty update` anytime to upgrade without deleting cached models.)*

Run `ygaraty` for a short guide, `ygaraty doctor` to inspect your GPUs and toolchains, or `ygaraty --help` for all commands. See the [command reference](docs/commands.md).

---

## Distributed Inference

### Quickstart (single machine)

Start with Qwen3.5-0.8B (~530 MB quantized) to verify your local Metal or Vulkan setup:

```sh
ygaraty run qwen3.5-0.8b --dry-run
ygaraty run qwen3.5-0.8b --open-chat
```

Or run larger models directly from Hugging Face, the [model registry](ygaraty/serving/models.toml), or a local folder (reusing `HF_HOME` automatically):

```sh
ygaraty run unsloth/Qwen4-35B-A3B-GGUF:IQ2_S --open-chat
ygaraty run qwen3-coder-30b --open-chat
ygaraty run ./my-hf-download-folder/ --open-chat
```

![A terminal conversation with Qwen3.5-0.8B and its exit summary](docs/assets/terminal.png)

### Background OpenAI API (Cursor, Cline, Python, `curl`)

```sh
ygaraty run qwen3.5-0.8b --no-auth --bg
ygaraty ps          # wait for ready
ygaraty open        # open web chat
ygaraty connect     # copy-paste configs for curl, OpenAI SDK, Cursor, Continue
ygaraty stop        # cleanly stop server & worker
```

### Multi-machine inference (SSH, LAN, or browser WebGPU)

- **Managed SSH split** (coordinator stays on your laptop, layers auto-split across workers):
  ```sh
  ygaraty run qwen3.8-27b --remote first --remote second --open-chat
  ygaraty run qwen4-35b-a3b --remote studio --terminal-chat
  ```
- **Pool two laptops over Wi-Fi** (heterogeneous auto-split):
  ```sh
  # Laptop 1 (coordinator):
  ygaraty launch unsloth/Qwen4-35B-A3B-GGUF:IQ2_S --workers 2 --splits auto --lan --warmup --show-invite --open-chat
  # Laptop 1 (worker 0) & Laptop 2 (worker 1):
  ygaraty join --runtime native --slot 0
  ygaraty join --runtime native --slot 1
  ```
- **Browser WebGPU** (no native build required):
  ```sh
  ygaraty launch --model qwen3.5-0.8b --num-workers 1 --show-invite --open-chat
  ```

### Hardware sizing

Estimates from [ygaraty/serving/models.toml](ygaraty/serving/models.toml) (1 worker, 1 chat, default context):

| Model | Quantization | Weights | Estimated RAM |
| --- | --- | ---: | ---: |
| `qwen3.5-0.8b` | Q4_K_M | 0.53 GB | 1.03 GiB |
| `s5-nano` | Q4_K_M | 2.78 GB | 3.17 GiB |
| `qwen3.5-9b` | Q4_K_M | 5.68 GB | 6.08 GiB |
| `qwen3.8-27b` | Q4_K_M | 16.81 GB | 18.18 GiB |
| `qwen3-coder-30b` | Q4_K_M | 18.56 GB | 19.39 GiB |
| `qwen4-35b-a3b` | IQ2_S | 25.54 GB | 26.48 GiB |

---

## Distributed Training

Training uses the same `Tape` / `ShapeTape` graph compiler, differentiable collectives (`all_reduce`, `reduce_scatter`, `all_gather`, `p2p_send/recv`), unified AdamW/Muon/SGD optimizer passes, single-source kernel codegen (**Metal**, **Vulkan**, **AMD ROCm/HIP**, and **WebGPU WGSL**), and Alpa-style hierarchical planner (`training_planner.py`):

```sh
# 1. Recipe-agnostic DiLoCo over raw chunked YGT1 TCP (zero HTTP; works with any recipe & --corpus / --data / --synthetic)
ygaraty train --recipe recipes/llama_tiny.py --distribution diloco --workers 2 --rounds 4 --local-steps 8 --wire-dtype f16le
# On remote worker(s):
ygaraty train --recipe recipes/llama_tiny.py --distribution diloco --worker --host <COORDINATOR_IP> --port 19800 --local-steps 8

# 2. Recipe-agnostic HTTP DiLoCo mixing browser WebGPU tabs & native GPUs (chunked YGT1 HTTP up to 512 MiB)
ygaraty train serve --recipe recipes/llama_tiny.py --corpus ./data --num-workers 2 \
  --local-steps 8 --rounds 10 --run-dir runs/llama-http --open-browser
# Join from native Metal / Vulkan / HIP / CPU machines alongside browser WebGPU tabs:
ygaraty train contribute --url http://127.0.0.1:8766 --token <JOIN_TOKEN> --backend auto

# 3. Multi-stage generic ShapeTape 1F1B Pipeline across heterogeneous GPUs (any recipe, firewall-safe rendezvous & sparse tied sync)
ygaraty train --recipe recipes/llama_tiny.py --distribution pipeline --num-stages 2 --stage 0 --rendezvous-port 19850 --capacity 2.0 --wire-dtype f16le
ygaraty train --recipe recipes/llama_tiny.py --distribution pipeline --num-stages 2 --stage 1 --rendezvous <STAGE0_IP>:19850 --capacity 1.0 --wire-dtype f16le

# 4. Emit an Alpa-style (TP, 1F1B, DiLoCo) cluster execution plan for any recipe
ygaraty train plan --recipe recipes/causal_lm_100m.json

# 5. Bring your own Python Tape recipe file (`.py` or `.py:symbol`)
ygaraty train --recipe recipes/custom_mlp_tape.py --distribution diloco --workers 2 --rounds 2 --synthetic
```

See [docs/training.md](docs/training.md), [docs/distributed-training.md](docs/distributed-training.md), and [docs/native-training.md](docs/native-training.md) for full recipes, optimizers, and benchmarks.

---

## Everyday CLI Commands

| Command | What it does |
| --- | --- |
| `ygaraty run [MODEL]` | Start a one-worker chat and OpenAI API session |
| `ygaraty launch MODEL --workers N --lan` | Start a multi-device coordinator (`--public` for internet tunnel) |
| `ygaraty join <URL>` | Join an existing session as a GPU worker |
| `ygaraty train <diloco\|pipeline\|serve\|contribute\|plan>` | Run distributed training or emit an Alpa cluster plan |
| `ygaraty doctor` | Inspect GPUs, RAM, Metal/Vulkan/HIP toolchains, and recommended models |
| `ygaraty bench MODEL` | Run a local decode/kernel benchmark (`tok/s`, latency, memory) |
| `ygaraty models` / `ygaraty pull / ls / rm` | Compare, download, list, or remove cached models |
| `ygaraty ps / status / open / logs / history / stop` | Manage background (`--bg`) sessions and inspect run analytics |
| `ygaraty connect` | Print client configs for `curl`, OpenAI SDK, Cursor, Continue |
| `ygaraty workspace / cache` | Inspect and clean local workspaces and cached weights |

---

## Measured Performance

Real measurements on consumer laptops (full details in [TESTED.md](TESTED.md) and [docs/native-training.md](docs/native-training.md)).

### Sparse MoE models

| Model | Active / Total | Hardware | Backend | Context | Measured Speed |
| --- | :---: | --- | --- | ---: | --- |
| **Bienenelfe-Mini (`Q4_K_M`)** | 0.65B / 11.9B | Apple M5 (24 GB) | Native Metal Tape | 2,048 | **108.7 tok/s** decode |
| **Bienenelfe-Mini (`Q4_K_M`)** | 0.65B / 11.9B | AMD Radeon 680M | Native Vulkan Tape | 2,048 | **41.7 tok/s** decode |
| **Qwen3-Coder-30B-A3B (`Q4_K_M`)** | 3.3B / 30.5B | Apple M5 (24 GB, 1 worker) | Native Metal Tape (48/48 MoE, `17.5 GiB`) | 2,048 | **47.4–48.4 tok/s** decode · **429–471 tok/s** prefill |
| **Qwen4-35B-A3B (`IQ2_S`)** | 3B / 35B | Apple M5 (24 GB, 1 worker) | Native Metal (40/40 resident MoE) | 32,768 | **38.6 tok/s** plain · **44.9 tok/s** with MTP `K=1` |
| **Qwen4-35B-A3B (`IQ2_S`)** | 3B / 35B | AMD Radeon 680M (28 GB RAM) | Native Vulkan (40/40 resident MoE) | 32,768 | **13.7–14.8 tok/s** |
| **Qwen4-35B-A3B (`IQ2_S`)** | 3B / 35B | AMD Linux + Apple M5 (Wi-Fi) | Native Vulkan + Metal (DFlash2 `K=3`) | 32,768 | **22.9 tok/s** single · **31.95 tok/s** multi-chat |

### Dense & Hybrid models

| Model | Hardware | Backend | Context | Measured Speed |
| --- | --- | --- | ---: | --- |
| **Qwen3.5-0.8B (`Q4_K_M`)** | Apple M5 (24 GB) | Native Metal Tape (tensor prefill) | 32,768 | **165.9 tok/s** decode · **4,277 tok/s** prefill |
| **S5-Nano (`Q4_K_M`)** | Apple M5 (24 GB) | Native Metal Tape (tensor prefill) | 32,768 | **41.5 tok/s** decode · **790 tok/s** prefill |
| **Qwen3.5-9B (`Q4_K_M`)** | Apple M5 (24 GB) | Native Metal Tape (tensor prefill) | 32,768 | **22.0 tok/s** decode · **527 tok/s** prefill |
| **Qwen3.8-27B (`Q4_K_M`)** | Apple M5 (24 GB) | Native Metal Tape (`0.8B` draft + verify) | 2,048 | **8.83–8.99 tok/s** decode · **138 tok/s** prefill |
| **Qwen3.8-27B (`Q4_K_M`)** | AMD Radeon 680M + Apple M5 | Native Vulkan + Metal Tape | 2,048 | **6.26 tok/s** decode · **136 tok/s** prefill |

---

## Documentation & Contributing

- [Quickstart](docs/quickstart.md) · [Architecture](docs/architecture.md) · [Heterogeneous DAG](docs/heterogeneous-dag.md) · [API & SDKs](docs/api.md) · [CLI Reference](docs/commands.md)
- [Distributed Training](docs/distributed-training.md) · [Native Training](docs/native-training.md) · [Contributing a GPU](docs/contributing-gpu.md) · [Python API](docs/python-api.md)
- Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [DEV.md](DEV.md).

[MIT Licensed](LICENSE)
