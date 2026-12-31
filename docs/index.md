# Welcome to Ygaraty

**Ygaraty is a general distributed computing framework for heterogeneous GPUs** — Apple Metal, Linux Vulkan, AMD ROCm/HIP, and browser WebGPU.

In Ygaraty, **inference and training are user-level workloads** expressed on one shared computation graph (`Tape` / `ShapeTape`), compiled through one memory arena and stage partitioner, and executed across laptops, desktops, and browsers connected over LAN, SSH, or WAN.

## How Ygaraty is Organized

1. **[Quickstart](quickstart.md)** — Install Ygaraty, run `ygaraty doctor`, compile your first `ModelSpec` / `Tape`, and run inference or training.
2. **[Framework](architecture.md)** — The core IR (`Tape` & `ShapeTape`), typed Python DSL (`ygaraty.spec`), declarative `.json`/`.toml` recipes, generic block cost profiling, stage partitioning, and single-source GPU kernel codegen.
3. **[Inference](inference.md)** — Run open-weight LLMs and custom `ShapeTape` inference workloads on one machine or split across heterogeneous GPUs, with a built-in web chat and OpenAI-compatible `/v1` API.
4. **[Training](training.md)** — Train any declarative model (`ModelSpec` or `.json`/`.toml`) with `--distribution {local,diloco,pipeline}`, Alpa/DP cluster planning (`ygaraty train plan`), and token-invited GPU sessions (`ygaraty train serve`).

## Core Sections

- **Framework:** [Architecture](architecture.md) · [Python API (`Tape`, `ShapeTape`, `ModelSpec`)](python-api.md) · [Declarative Recipes](recipes.md)
- **Inference:** [Distributed Inference](inference.md) · [Daily Use & Sessions](daily-use.md) · [OpenAI-Compatible API](api.md)
- **Training:** [Training Overview](training.md) · [DiLoCo & Pipeline Parallelism](distributed-training.md) · [Native GPU Kernels (Metal, Vulkan, HIP)](native-training.md)
- **Networking & Clusters:** [Pooling Heterogeneous GPUs](contributing-gpu.md) · [SSH Remotes](ssh.md) · [WebRTC & TURN](turn.md) · [Relay Wire Protocol](relay-wire-protocol.md)
- **Reference:** [CLI Commands](commands.md) · [Troubleshooting](troubleshooting.md)
