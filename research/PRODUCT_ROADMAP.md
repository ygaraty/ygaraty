# Ygaraty Distributed Training — Research & Product Roadmap

**Date:** 2027-01-02 (reprioritized after PR #50 generic DiLoCo and PR #51 generic 1F1B + live 60.46M LAN vs. MI300X benchmarks)  
**Scope:** Distributed training architecture, low-communication & asynchronous algorithms, multi-dimensional parallelism, full hardware utilization, and user ergonomics across heterogeneous GPUs, CPUs, and browsers.

This document consolidates a full codebase audit of Ygaraty's training stack (`ygaraty/training/`, `ygaraty/compiler/`, `ygaraty/backends/native/`, and `research/`) and defines the research and engineering roadmap needed to make Ygaraty the most ergonomic, capable distributed training framework for heterogeneous compute.

---

## 1. Current Baseline: What Runs Live vs. What Is Unwired or Simulated

Before building new capabilities, this table distinguishes what executes end-to-end on real distributed GPUs today from what exists only as a planner model, compiler IR, or single-process NumPy simulation.

| Capability | Current Status | Codebase Reality & Limits |
| :--- | :--- | :--- |
| **Synchronous Full-Replica DiLoCo (Raw TCP `YGT1`)** | **Live** (All Recipes, LAN TCP) | [`ygaraty/training/lan_diloco_transformer.py`](../ygaraty/training/lan_diloco_transformer.py): Recipe-agnostic (`ygaraty train --recipe <file> --distribution diloco`) over raw length-prefixed chunked `YGT1` TCP (`f32le` / `f16le`, zero HTTP). Star topology, manual `--local-steps` per machine, strict synchronous barrier (`len(round_deltas) == num_workers`). No elasticity or worker-drop recovery; coordinator holds full model + eval GPU context; full dataset loaded in coordinator RAM and sliced on `hello`. |
| **Browser / Native HTTP DiLoCo (`train serve`)** | **Live** (All Recipes, Native + WebGPU) | [`ygaraty/training/session.py`](../ygaraty/training/session.py), [`ygaraty/training/launch.py`](../ygaraty/training/launch.py), [`resident_training.mts`](../ygaraty/backends/webgpu/browser/resident_training.mts): Recipe-agnostic (`ygaraty train serve --recipe <file>`) across Llama/Causal LM/EncDec/ConvNet/MLP/multi-loss DAGs, mixed Native GPU (Metal/Vulkan/HIP) + CPU + browser WebGPU (single-source 37-op + 8-conv `f32` WGSL resident engine), chunked `YGT1` HTTP streams (`application/vnd.ygaraty.tensor-stream`, up to 512 MiB, `f64le`/`f32le`/`f16le`), transactional checkpoints and lease-based replacement. Still synchronous barrier with coordinator star topology. |
| **1F1B Pipeline Parallelism** | **Live** (All Recipes, Sparse Tied Sync, Auto-Rendezvous) | [`ygaraty/training/lan_1f1b_transformer.py`](../ygaraty/training/lan_1f1b_transformer.py), [`ygaraty/compiler/planners/partition.py`](../ygaraty/compiler/planners/partition.py): Driven directly by `ShapeTape` (`partition_compiled_tape_for_pipeline`), supporting any recipe (Llama, Causal LM, Encoder-Decoder with multi-hop `enc_out` skips, ConvNet, MLP, multi-loss DAGs), single-arena on-GPU AdamW/Muon/SGD + `1/M` averaging + true global L2 gradient clipping, **exact sparse active-row tied-embedding sync + 1-hop Stage 0↔$S-1$ shortcut** (`7.21%` rows on real text, `1.80×` faster / `4.1e-5` parity across M5 Metal → AMD 680M Vulkan → M1 Metal — see [generic-1f1b-local.md](generic-1f1b-local.md)), async overlapped P2P send queues, sharded stage checkpoints/resume, validation eval, and firewall-safe even-listens/odd-connects `--rendezvous` auto-wiring with heterogeneous `--capacity` splits. Interleaved 1F1B, Zero-Bubble (`ZB-H1`), and `PP × DiLoCo` hybrid islands remain next. |
| **Alpa Planner & Hybrid Islands (`DO-12` / `DO-13`)** | **Planner / Local Sim only** | [`ygaraty/compiler/planners/training_planner.py`](../ygaraty/compiler/planners/training_planner.py) models `(TP, DP, ZeRO-0/1/2, 1F1B, blocking/eager DiLoCo)` and emits JSON via `ygaraty train plan`, but no runtime consumes that plan to launch a cluster. [`ygaraty/training/alpa_transformer.py`](../ygaraty/training/alpa_transformer.py) simulates `K` islands **sequentially on one local GPU**. Open reports: [DO-12](DO-12.md), [DO-13](DO-13.md). |
| **TP, ZeRO-1, Ring Collectives** | **NumPy / Unwired** | [`ygaraty/training/collectives.py`](../ygaraty/training/collectives.py): `TensorParallelMLP` and `ZeRO1Adam` are single-process CPU NumPy classes. `NetworkCollectiveGroup` (TCP ring) is unwired from GPU trainers. [`tape.py`](../ygaraty/compiler/graph/tape.py) differentiates `all_reduce`, `reduce_scatter`, `all_gather`, `p2p_send`, and `p2p_recv`, but [`kernel_codegen.py`](../ygaraty/backends/native/training/kernel_codegen.py) and [`executor.py`](../ygaraty/backends/native/training/executor.py) have **zero collective ops**. |
| **Native GPU Training Runtime** | **Single-GPU per host, 3 backends** | [`gpu_runtime.h`](../ygaraty/backends/native/gpu_runtime.h): Metal, Vulkan, ROCm/HIP only (**no CUDA**, **no native multi-threaded CPU training backend**). `yg_gpu_open(void)` takes **no device index** ([`gpu_runtime_hip.hip`](../ygaraty/backends/native/gpu_runtime_hip.hip) hardcodes `device_id = 0`). Supports **GQA (`kv_heads`) + post-projection `rope_theta`**, **arbitrary-context ($T > 2048$, $D_h \le 128$) tiled FlashAttention**, and a **mixed FP16/FP32 training arena** (packed FP16 forward activations + FP32 master weights, moments, and backward gradients; `-451.6 MB` / `-25.2%` on 60.46M Translator on Metal & Vulkan). Still no MoE training ops, no frozen-base QLoRA/LoRA backward, and optimizer moments/gradients remain FP32. |
| **Binary Tensor Transport (`YGT1`)** | **Live** (Python-staged) | [`ygaraty/training/tensor_transport.py`](../ygaraty/training/tensor_transport.py): Supports `f64le`/`f32le`/`f16le` only (no `bf16`, `fp8`, `int8`, `int4`, or compression). `decode()` unconditionally upcasts every incoming tensor to **`np.float64`** with Python-level SHA-256, causing large transient RAM allocations on big models. |

---

## 2. Missing Asynchronous & Low-Communication Training Techniques

Ygaraty currently offers **synchronous, full-model, star-topology DiLoCo**. Modern WAN and heterogeneous training rely on overlapping, asynchronous, compressed, and decentralized synchronization:

### 2.1 Asynchronous & Overlapped DiLoCo Family
1. **Streaming DiLoCo (Douillard et al., 2025):**
   - Partition model parameters into $P$ fragments (e.g., layer groups) and synchronize them **staggered across inner steps** (one fragment every $H/P$ steps), overlapping each fragment's outer transfer with local GPU compute.
   - Pair with 1-step-delayed outer updates and low-bit (FP4 / INT8) outer delta exchange.
   - *Target impact:* Eliminates the full-model sync burst (which produced **63.4% sync overhead** at 30M in `f32le` in [training-second-season-local.md](training-second-season-local.md)) and reduces peak network bandwidth by $P\times$.
2. **Eager / Overlapped Outer Updates ([DO-13](DO-13.md), Kale et al.):**
   - Workers upload their local pseudo-gradient and immediately begin the next $H$ inner steps using their own local update as a stand-in, applying the averaged global correction when it lands.
   - Already proposed in [DO-13](DO-13.md) and cost-modeled in `training_planner.py`; needs live runtime implementation and WAN validation.
3. **True Asynchronous DiLoCo (Straggler-Free, Bounded-Staleness Outer Steps):**
   - Workers submit pseudo-gradients independently whenever they finish $H$ local steps (or a wall-clock budget) without blocking on slower machines.
   - Requires **staleness-aware outer updates**: damping effective outer LR as a function of staleness $\tau = t_{\text{global}} - t_{\text{base}}$ (e.g., $\eta_{\text{eff}} = \eta / (1 + \alpha \tau)$), **Delay-Compensated ASGD (DC-ASGD)**, or **Delayed Nesterov / Lookahead**.
   - *(Note: [077-stale-layer-weights.md](077-stale-layer-weights.md) tested naive un-stashed per-step pipeline staleness, not outer DiLoCo staleness; outer pseudo-gradients tolerate staleness much better than raw per-step microbatch gradients.)*
4. **SPARTA (Sparse Asynchronous Parameter Averaging) & DiLoCo + SPARTA:**
   - Between full DiLoCo rounds, peers continuously exchange small random/rotating subsets (0.1%–1%) of parameters asynchronously every step (or every few steps).
   - Suppresses replica divergence so $H$ can scale to 500–2,000+ steps without convergence loss, and naturally handles intermittent or heterogeneous peers.

### 2.2 Beyond DiLoCo: Other Proven Low-Communication Methods
5. **DeMo (Decoupled Momentum Optimization) / DisTrO:**
   - Applies a **Discrete Cosine Transform (DCT)** to each worker's momentum buffer, AllReduces only the top-$k$ fastest-moving frequency components (100×–1,000× compression) every step, and retains the residual locally as error feedback.
   - Eliminates DiLoCo's long-horizon inner-loop drift while remaining viable over consumer internet links.
6. **Compressed Pseudo-Gradients & Error Feedback (EF21 / PowerSGD / Blockwise Low-Bit):**
   - Add **blockwise INT8 / FP8 / INT4 / 2-bit** quantized pseudo-gradients (per-block absmax scaling avoids late-training `f16le` underflow).
   - Add **Top-K sparsification with Error Feedback (EF21 / EF-SGD)**, **PowerSGD** (low-rank $P, Q$ factorization of 2D parameter deltas — a natural complement to Muon), and **1-bit Adam / SignSGD with momentum**.
7. **Decentralized & Sharded Outer Reduction (Eliminating the Coordinator Star Bottleneck):**
   - Replace coordinator-centric star averaging ($O(N \times M)$ coordinator NIC & RAM) with:
     - **Sharded Outer Optimizer** (INTELLECT-1 style: each worker owns $1/N$ of the outer Nesterov velocity and synchronizes via `ReduceScatter` + `AllGather`).
     - **Ring / Tree / Butterfly DiLoCo** (wiring `NetworkCollectiveGroup` and peer trees to outer averaging).
     - **Gossip / Push-Sum (SGP) / Moshpit AllReduce** (dynamic churn-tolerant peer subgroups).
8. **Auto-Calibrated Wall-Clock Rounds & Elastic Membership:**
   - Replace manual per-machine `--local-steps` tuning with **EMA-calibrated dynamic $H_k$** targeting an equal wall-clock round duration across heterogeneous GPUs, with token-weighted averaging.
   - Support **partial-quorum commits** ($K$-of-$N$ barrier; latecomers merge asynchronously) and **join-anytime / leave-anytime elastic membership** backed by deterministic, resumable data-shard leases.
9. **Outer Optimizer Diversity & Non-IID Drift Control:**
   - Expand outer optimizers beyond SGD/Nesterov to **Outer AdamW / Adafactor / Muon** and **Dion** (distributed low-rank orthonormal Muon updates).
   - Add **FedProx / SCAFFOLD** control variates for non-IID data shards, and unify **SWA / EMA / Model Soups / TIES** across all training modes (`diloco`, `pipeline`, `serve`).
10. **Zeroth-Order & Evolution Strategies (`MeZO` / `ES` — [WS-7](WS-7.md)):**
    - **MeZO (Memory-Efficient Zeroth-Order)** and shared-seed **Evolution Strategies** require **zero backward pass** (fitting inference-only quantized weights) and communicate only `(PRNG seed, scalar loss)` — bytes per step instead of gigabytes. Ideal for fine-tuning, RL, meta-learning, and ultra-weak-uplink or browser fleets.
11. **Byzantine-Resilient & Verifiable Volunteer Training:**
    - Current docs explicitly restrict training to trusted contributors.
    - For open volunteer pools, add **coordinate-wise Trimmed Mean / Median / Krum / norm-clipped outlier rejection** on pseudo-gradients, plus **spot-check / canary verification** (replaying a sampled step or checking held-out loss impact before accepting a delta).

---

## 3. Proven Techniques That Still Lack an Ergonomic Tool

These techniques are validated in literature and large-scale runs, yet developers with mixed consumer/workstation/cloud hardware have **no clean, zero-boilerplate tool** to run them. Ygaraty's `ShapeTape` compiler and single-binary heterogeneous stack are uniquely positioned to productize them:

1. **Turnkey Streaming / Async DiLoCo & SPARTA Across Mixed Hardware:** Proven up to 10B+ LLMs across continents with >90% utilization, yet current implementations are rigid CUDA/FSDP research stacks. Target UX: `ygaraty train launch` + `ygaraty train join` across Metal + Vulkan + HIP + CUDA + WebGPU.
2. **Auto-Forming Hybrid Islands (`1F1B / FSDP` Inside Fast LAN + `DiLoCo` Across WAN):** Automatically probe device compute, VRAM, and pairwise bandwidth/RTT to cluster fast-link machines into sharded islands and connect islands over WAN with Streaming/Async DiLoCo — zero manual process-group math.
3. **Automatic Zero-Bubble Pipeline Parallelism (`ZB-H1` / `ZB-H2` / `ZB-V` / `DualPipe`) from an Autodiff Graph:** Decoupling backward into `B` (input-activation gradient, critical path) and `W` (weight gradient, deferrable into pipeline bubbles) cuts bubbles near zero. Because `ShapeTape` already lowers separate `dX` and `dW` matmuls, Ygaraty can schedule `B`/`W` automatically for *any* declarative model rather than hardcoding Megatron layers.
4. **Distributed QLoRA / LoRA / DoRA Over Heterogeneous Pipelines ([DO-27](DO-27.md)):** Unsloth, Axolotl, and `mlx-lm` are single-host or homogeneous-CUDA. Ygaraty already serves 30B–35B quantized models across two consumer laptops; letting users fine-tune that exact split model with frozen quantized base weights + FP32/BF16 LoRA adapters is a major underserved workflow.
5. **Ergonomic DeMo & Low-Rank Distributed Optimizers (`Dion` / `GaLore` / `APOLLO`):** Packaging DCT-compressed momentum (`DeMo`), distributed orthonormal updates (`Dion`), and low-rank gradient projection (`GaLore` / `APOLLO`) into declarative recipe optimizer flags cuts both VRAM (50–80%) and wire traffic (10×–1,000×) without bespoke scripts.
6. **Heterogeneous Async RL Post-Training (`GRPO` / `DPO` / `PPO` / Online Self-Play):** RLVR/GRPO workloads naturally split into **inference rollout generation** (where consumer GPUs, Macs, and WebGPU tabs shine) and **policy updates** (where beefier training GPUs update weights and broadcast periodic diffs, as in PipelineRL / AReaL / Prime-RL). Existing stacks (`verl`, `OpenRLHF`) require complex Ray + vLLM + FSDP + CUDA clusters; unifying Ygaraty's existing inference and training engines yields a single-command heterogeneous RL runner.
7. **Automatic Memory-Hierarchy Offloading (VRAM + Host RAM + NVMe):** DeepSpeed ZeRO-Offload/Infinity is CUDA-only and fragile. An automatic planner for consumer boxes (e.g., 8–16 GB GPU + 64–128 GB RAM + NVMe, or mixed Mac Unified Memory + Linux dGPU) has no ergonomic equivalent today.
8. **Spot-Safe & Volunteer-Safe Elastic Training with Zero-Config NAT Traversal:** Unlike `torchrun` / TorchElastic (which restart the entire job on membership change and assume identical GPUs on a flat VPC), bringing Ygaraty inference's `--share` / WebRTC / TURN / SSH fleet UX to training enables cheap preemptible cloud + home GPU pooling.

---

## 4. Missing Parallelism, Memory-Scaling & Compute-Unit Utilization Axes

To train **larger models** and run **faster using every compute unit a user owns**, Ygaraty needs to close seven distinct axes:

### Axis 1: Sharded Data Parallelism (ZeRO / FSDP / HSDP)
- **Live GPU ZeRO-1 (Optimizer State Sharding):** Partition optimizer moments across DP ranks ($N\times$ optimizer VRAM reduction, same comm volume as DDP).
- **Live GPU ZeRO-2 (Optimizer + Gradient Sharding):** `ReduceScatter` gradients per bucket/layer and immediately free non-owned shards.
- **Live GPU ZeRO-3 / FSDP / FSDP2 (Full Parameter + Gradient + Optimizer Sharding):** Train models $N\times$ larger than any single GPU without pipeline bubbles, using overlapped `AllGather` prefetching and `ReduceScatter` backward hooks.
- **HSDP (Hybrid Sharded Data Parallel):** ZeRO-3/FSDP within a fast node or LAN, combined with DiLoCo or DDP across nodes/WAN.
- **Bucketed Communication–Compute Overlap:** Break monolithic single-command-buffer execution into layered/bucketed submissions so `ReduceScatter`/`AllReduce` on layer $l$ runs concurrently with backward compute on layer $l-1$.

### Axis 2: Advanced Pipeline Parallelism
- **Generic `ShapeTape`-Driven Pipeline:** Wire [`partition.py`](../ygaraty/compiler/planners/partition.py) and [`cost.py`](../ygaraty/compiler/graph/cost.py) into live 1F1B so Llama (`RMSNorm` + `RoPE` + `SwiGLU`), Encoder-Decoder, ConvNets, MoE, and arbitrary recipes run natively on pipelines.
- **GPU-Resident Stage Optimizer, Muon, Checkpointing & Tied-Weight Sync:** Replace `lan_1f1b_transformer.py`'s host CPU NumPy Adam with on-GPU AdamW/Muon/clipping/LR schedules/checkpoints, plus Stage 0 ↔ Stage $S-1$ P2P gradient sync for tied `tok_emb`/`lm_head`.
- **Overlapped Async P2P Queues:** Move blocking `P2PChannel.send()` / `recv()` onto double-buffered background I/O threads so activation transfers overlap GPU execution.
- **Interleaved 1F1B (Virtual Pipeline Stages):** Place $V$ non-contiguous chunks per GPU to cut pipeline bubbles by $V\times$ on fast links.
- **Zero-Bubble Pipeline (`ZB-H1` / `ZB-H2` / `ZB-V`) & Bidirectional Pipeline (`DualPipe` / `Chimera`):** Split backward into `B` (`dX`) and `W` (`dW`) and flow microbatches from both ends.
- **Weight-Stashed Async Pipeline (`PipeDream-2BW`):** Keep two weight versions so forward/backward on any given microbatch are numerically exact (solving [077-stale-layer-weights.md](077-stale-layer-weights.md)'s weight mismatch) while eliminating end-of-step pipeline flushes.
- **Pipeline × Data Parallel / Hybrid Islands (`PP × DiLoCo`, `PP × ZeRO`):** Replicate pipelines across $K$ islands and synchronize matching stage $s$ peers directly across islands (eliminating any single-node outer bottleneck).

### Axis 3: Tensor & Sequence Parallelism (Scaling Width)
- **Live GPU Megatron Tensor Parallelism (TP):** Column-parallel / Row-parallel Attention & MLP + **Vocab-Parallel Cross-Entropy** (critical for modern 128K–256K vocabularies like Qwen/Llama-3 where `(B*T, V)` logits alone OOM consumer GPUs).
- **Megatron Sequence Parallelism (SP):** Shard LayerNorm/RMSNorm/Dropout activations along the sequence dimension between TP regions, replacing `AllReduce` with `ReduceScatter` + `AllGather` ($TP\times$ lower activation VRAM at identical comm volume).

### Axis 4: Context Parallelism (Scaling Sequence Length)
- **Lift the `T <= 2048` MHA Kernel Cap & Add GQA Support:** Extend [`kernel_codegen.py`](../ygaraty/backends/native/training/kernel_codegen.py) to arbitrary-length tiled FlashAttention-2/3 and Grouped-Query Attention (`kv_heads < heads`).
- **Ring Attention / ZigZag Ring Attention:** Shard long sequences ($32\text{K} \to 1\text{M}$ tokens) across devices, streaming K/V blocks in a ring overlapped with attention compute.
- **DeepSpeed Ulysses / Unified Sequence Parallelism (USP):** `All-to-All` sequence↔head transpose for fast intra-node links, composable with Ring Attention across nodes.

### Axis 5: Expert Parallelism (MoE Training)
- **Native MoE Training Kernels:** Add top-$k$ router forward/backward, auxiliary / aux-loss-free load balancing, token permute/unpermute, and grouped GEMM to `ShapeTape` and `kernel_codegen.py`.
- **Expert Parallelism (EP) via `All-to-All`:** Place disjoint experts across devices, including **Heterogeneous Expert Placement** (hot experts resident on fast GPUs; cold/overflow experts on weaker GPUs or host CPU RAM, mirroring Ygaraty's inference `qwen4-cpu-experts` architecture).

### Axis 6: Using *Every* Computing Unit & Memory Tier a User Owns
1. **Multi-GPU Per Host:** Extend `yg_gpu_open(int device_index)` + device enumeration across Metal, Vulkan, HIP, and CUDA so multi-GPU workstations and iGPU+dGPU laptops utilize all local accelerators automatically.
2. **Native NVIDIA CUDA Backend:** Add `gpu_runtime_cuda.cu` + `cuda_training.cu` (cuBLASLt, Tensor Cores, BF16/FP8 MMA, FlashAttention) so NVIDIA GPUs stop leaving 5×–10× FLOPs on the table via Vulkan GLSL.
3. **CPU + GPU Co-Execution (Idle Multi-Core CPUs / AMX / AVX-512 / Accelerate):**
   - Native C/OpenMP/Accelerate CPU training backend (replacing slow NumPy fallback).
   - **ZeRO-Offload CPU Optimizer:** Run AdamW/Muon + FP32 master weights asynchronously on host CPU while GPU computes forward/backward (60–75% GPU VRAM reduction).
   - **Hybrid CPU/GPU Layer Placement:** Host massive embedding/vocab tables, cold MoE experts, or lightweight pipeline stages on high-RAM CPUs (and explore Apple ANE/NPU for frozen forward passes in LoRA/MeZO/RL rollouts).
4. **Reduced-Precision Arena & Memory-Hierarchy Offloading:**
   - Move [`executor.py`](../ygaraty/backends/native/training/executor.py)'s all-FP32 arena to **BF16/FP16 activations & gradients**, **FP8 GEMMs**, and **8-bit / FP16 optimizer states** (2×–4× immediate model-size unlock on identical GPUs).
   - Add **Selective Activation Checkpointing** in `ShapeTape` (recompute cheap ops, keep expensive GEMM outputs), **Async Activation Offloading to Host RAM** (zero recompute FLOPs penalty when PCIe/Unified Memory allows), and **NVMe / `mmap` Offloading** (ZeRO-Infinity style).
5. **Zero-Copy Native Collectives & High-Speed / NAT-Traversed Transports:**
   - Eliminate Python `np.float64` staging copies in `tensor_transport.py` via native C/C++ zero-copy framing.
   - Add in-GPU collective ops to `gpu_runtime.h` backed by **NCCL (CUDA) / RCCL (HIP) / Gloo / RDMA / macOS Thunderbolt RDMA** on fast interconnects, and **WebRTC DataChannels / QUIC** over WAN (reusing `ygaraty/backends/native/agent/webrtc_peer.inc` from inference).
6. **Unified Native + Browser WebGPU Transformer Mesh:**
   - Allow browser WebGPU tabs to participate in Transformer DiLoCo, QLoRA, and RL rollout pools alongside native Metal/Vulkan/HIP/CUDA machines.
7. **Streaming, Sequence-Packed, Elastic Data Pipeline:**
   - Replace coordinator-RAM corpus slicing with **memmap / Parquet / WebDataset / HF streaming**, **sequence packing** (block-diagonal causal masks), CLI-wired **dynamic length bucketing**, and **resumable shard-cursor leases** for elastic workers.

### Axis 7: Orchestration & Ergonomics Parity with Inference
Bring Ygaraty inference's zero-config workflow (`ygaraty launch` + `ygaraty join` + `--remote` SSH + auto-probe + auto-split + live dashboard) to training:
- `ygaraty train launch --recipe <file>` probes every joined device (backend, VRAM, TFLOPS, CPU RAM, pairwise bandwidth/RTT), invokes [`training_planner.py`](../ygaraty/compiler/planners/training_planner.py), and automatically launches the optimal hybrid topology (`CUDA/Metal/Vulkan/HIP/CPU × FSDP/TP/1F1B/ZB-PP × Streaming/Async DiLoCo`) without manual `--stage`, `--layer-split`, `--prev-host`, or `--local-steps` wiring.

---

## 5. Prioritized Research & Engineering Roadmap

Ordered by dependency chain, measured hardware bottlenecks ([generic-1f1b-local.md](generic-1f1b-local.md)), and impact-per-effort for Ygaraty's heterogeneous compute thesis:

### Completed Foundations
- [x] **Generic `ShapeTape`-driven 1F1B pipeline** wired to [`partition.py`](../ygaraty/compiler/planners/partition.py): on-GPU AdamW/Muon/SGD, true global L2 gradient clipping, async overlapped P2P send queues, checkpointing/resume, validation eval, **sparse active-row tied-embedding sync + 1-hop Stage 0↔$S-1$ shortcut**, and firewall-safe zero-config `--rendezvous` auto-wiring ([generic-1f1b-local.md](generic-1f1b-local.md)).
- [x] **Unified Native + Browser WebGPU Transformer DiLoCo** (single-source 37-op + 8-conv WGSL `f32` resident engine + recipe-agnostic HTTP `train serve` + chunked `YGT1` HTTP streaming up to 512 MiB + raw-TCP `YGT1` DiLoCo for any recipe).
- [x] **Modern Model Foundations (GQA + Arbitrary-$T$ FlashAttention + Mixed-Dtype FP16/FP32 Arena):** Grouped-Query Attention (`kv_heads`) + post-projection `rope_theta` (`recipes/llama3_gqa_tiny.py`), arbitrary-context ($T > 2048$, $D_h \le 128$, 64-row tiled + 2-pass backward) FlashAttention across Metal/Vulkan/HIP/WGSL, and packed FP16 forward activation arena (`-451.6 MB` / `-25.2%` VRAM on 60.46M Translator with `≤ 3.3e-4` parity across Apple M1/M5 Metal and AMD 680M Vulkan).

### Tier 1 — Highest-Leverage Next Branches (Wi-Fi/WAN Bottlenecks & Killer Fine-Tuning Workflow)
1. **Low-Overhead & Overlapped DiLoCo (Attacking the Measured 44% Wi-Fi Sync Bottleneck):**
   - [ ] **Zero-copy native `YGT1` transport** (remove `np.float64` staging in `tensor_transport.py`) + **blockwise INT8/FP8 quantized deltas** with error feedback.
   - [ ] **Streaming / Eager DiLoCo** (fragmented staggered sync + overlapped outer updates, [DO-13](DO-13.md)) + **auto-calibrated wall-clock $H_k$** (EMA step-time balancing replacing manual `--local-steps` across asymmetric GPUs).
2. **Distributed QLoRA / LoRA Fine-Tuning & Zero-Config Orchestration:**
   - [ ] **Distributed QLoRA / LoRA / DoRA ([DO-27](DO-27.md))** over generic 1F1B pipelines, reusing Ygaraty's quantized inference weights so pooled consumer laptops can fine-tune 7B–35B models with tiny optimizer VRAM and wire traffic.
   - [ ] **Unified `ygaraty train launch` / `ygaraty train join` CLI** with auto-probing, SSH fleet support, auto-$H_k$ / auto-split, and live execution of [`training_planner.py`](../ygaraty/compiler/planners/training_planner.py) plans.

### Tier 2 — Elastic WAN Training, Hybrid Islands & Broad Hardware Adoption
- [ ] **Multi-GPU enumeration & device selection** (`yg_gpu_open(int device_index)`) across Metal, Vulkan, and HIP *(small prerequisite before multi-GPU cloud/workstation runs)*.
- [ ] **Elastic join/leave & True Async DiLoCo** (resumable streaming data-shard leases, staleness-aware outer LR / DC-ASGD / Delayed Nesterov) + **Sharded Outer Optimizer** (eliminating coordinator star bottleneck).
- [ ] **SPARTA & DiLoCo + SPARTA** (sparse asynchronous peer parameter averaging) + **WebRTC DataChannels / QUIC** WAN transport.
- [ ] **Hybrid Islands ([DO-12](DO-12.md)):** Live `1F1B` inside LAN islands bridged by Streaming/Async DiLoCo across WAN islands.
- [ ] **Native NVIDIA CUDA backend** (`gpu_runtime_cuda.cu` + cuBLASLt Tensor Cores + BF16/FP16) as an adoption multiplier once heterogeneous training primitives are proven on Metal/Vulkan/HIP.
- [ ] **Controlled benchmark suite:** Head-to-head time-to-loss comparison of **Streaming DiLoCo + Muon**, **DeMo (DCT momentum)**, **SPARTA**, and **Dion / GaLore** on the 3-GPU local LAN + emulated WAN setup.

### Tier 3 — Advanced Parallelism & Memory-Hierarchy Offloading
- [ ] **Automatic Zero-Bubble Pipeline (`ZB-H1` / `ZB-H2` / `ZB-V` & `DualPipe`)** compiled directly from `ShapeTape`'s separated `dX` (`B`) and `dW` (`W`) nodes, plus **PipeDream-2BW** weight stashing.
- [ ] **In-GPU collective ops** in `gpu_runtime.h` (NCCL / RCCL / Thunderbolt RDMA / native TCP ring) enabling:
  - **ZeRO-1 / ZeRO-2 / ZeRO-3 (FSDP) & HSDP** with bucketed backward comm overlap.
  - **Megatron TP + Sequence Parallelism (SP) + Vocab-Parallel Cross-Entropy**.
  - **Context Parallelism** (Ring Attention / ZigZag + DeepSpeed Ulysses / USP).
- [ ] **CPU–GPU Co-Execution & Memory Offloading:** Native SIMD/Accelerate CPU backend, **ZeRO-Offload** async CPU optimizer, selective `ShapeTape` activation checkpointing, and async Host RAM / NVMe offloading.

### Tier 4 — Frontier Heterogeneous Workloads
- [ ] **Heterogeneous Async RL Post-Training (`GRPO` / `DPO` / `PPO`):** Unify Ygaraty's inference fleet (rollout generators on Macs, consumer GPUs, and browsers) with its training fleet (async policy updates + periodic weight-diff sync).
- [ ] **MoE Training & Heterogeneous Expert Parallelism:** Top-$k$ router + grouped GEMM + `All-to-All` EP + hot-GPU / cold-CPU expert placement.
- [ ] **Zeroth-Order / Evolution Strategies (`MeZO` / [WS-7](WS-7.md))** for ultra-low-bandwidth fine-tuning and meta-learning.
- [ ] **Byzantine-resilient / verifiable volunteer training** (Trimmed Mean / Krum / norm clipping + canary spot-checks) and extending browser WebGPU participation to QLoRA & RL rollout pools.
