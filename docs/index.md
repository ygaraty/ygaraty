# Welcome to Ygaraty

**Ygaraty is a general distributed computing framework for heterogeneous GPUs** — Apple Metal, Linux Vulkan, AMD ROCm/HIP, and browser WebGPU.

In Ygaraty, **inference and training are user-level workloads** expressed on one shared computation graph (`Tape` / `ShapeTape`), compiled through one memory arena and stage partitioner, and executed across laptops, desktops, and browsers connected over LAN, SSH, or WAN.

## How Ygaraty is Organized

1. **[Quickstart](quickstart.md)** — Install Ygaraty, run `ygaraty doctor`, compile your first `ModelSpec` / `Tape`, and run inference or training.
2. **[Framework](architecture.md)** — The core IR (`Tape` & `ShapeTape`), typed Python DSL (`ygaraty.spec`), declarative `.json`/`.toml` recipes, generic block cost profiling, stage partitioning, and single-source GPU kernel codegen.
3. **[Inference](inference.md)** — Distributed inference as a stateful `ShapeTape` → `StageImageV2` workload, with a built-in web/terminal chat UI and OpenAI-compatible `/v1` API.
4. **[Training](training.md)** — Differentiable `ShapeTape` → `StepPlan` training with `--recipe <file>` and `--distribution {local,diloco,pipeline}`, plus orthogonal `plan` and `serve`.
5. **[CLI](commands.md)** — Complete command-line reference for inference, training, planning, and cluster management.
6. **[Extending Ygaraty](extending.md)** — "The Ygaraty Way": how to use your favorite AI coding harness (Antigravity, Claude Code, Codex, Cursor) with `AGENTS.md` to add new models, differentiable ops, and kernels cleanly.

## Core Sections

- **Framework:** [Architecture](architecture.md) · [Python API (`Tape`, `ShapeTape`, `ModelSpec`)](python-api.md) · [Declarative Recipes](recipes.md)
- **Inference:** [Distributed Inference](inference.md) · [Daily Use & Chat UI](daily-use.md) · [OpenAI-Compatible API](api.md)
- **Training:** [Training Overview](training.md) · [DiLoCo & Pipeline Parallelism](distributed-training.md) · [Native GPU Kernels (Metal, Vulkan, HIP)](native-training.md)
- **CLI:** [CLI Reference](commands.md)
- **Networking & Clusters:** [Pooling Heterogeneous GPUs](contributing-gpu.md) · [SSH Remotes](ssh.md) · [WebRTC & TURN](turn.md) · [Relay Wire Protocol](relay-wire-protocol.md)
- **Extending & Support:** [Extending Ygaraty](extending.md) · [Troubleshooting](troubleshooting.md)
