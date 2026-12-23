# Training Second Season: Local Metal & Vulkan Benchmarks

**Branch:** `training_second_season`
**Hardware (all local LAN, \$0 cloud spend):**
- **Apple M1** (16 GB unified memory, Metal / `MPSMatrixMultiplication`)
- **Apple M5** (unified memory, Metal / `MPSMatrixMultiplication`)
- **AMD Ryzen 9 PRO 6950H / Radeon 680M** (25.2 GB RAM, Linux Vulkan 1.2 RADV — zero ROCm, zero `vulkan-headers`)

Every number below was measured directly on this 3-machine local LAN with zero rented cloud GPUs.

---

## 1. Summary of architectural upgrades

1. **Binary `YGT1` transport & compile-once plan caching** (`tensor_transport.{py,mts}`, `session.py`, `server.py`, `training_client.mts`, `native_client.py`):
   - `GET /api/workers/{worker}/plan/{plan_id}` caches compiled step templates once per session.
   - Binary `YGT1` frames (`f64le`, `f32le`) plus `encode_chunked` / `decode_chunked` for >64 MiB models (30M–160M+).
   - `?wait=` long-poll control + `Connection: close` / fresh-socket-per-RPC resilience against Wi-Fi idle-TCP stalls.
2. **Native Metal & Vulkan resident training runtime** (`ygaraty/backends/native/metal_training.{metal,m,py}`, `vulkan_training.{comp,c}`):
   - Shared `yg_train_*` C ABI running an entire $H$-step local round in a single command buffer (chunked to `CHUNK = 2` on Vulkan to stay under Linux `amdgpu` compute watchdog).
   - Mixed-precision FP16-compute / FP32-accum GEMMs (`MPSMatrixMultiplication` on Metal; `float16_t` shared-tile GEMM on Vulkan RADV).
   - Coalesced 4×64 register-accumulated zero-score-VRAM causal MHA (`mha_causal_fwd`, `mha_causal_bwd`) and 256-threadgroup `row_fast_f32` reductions (`cross_entropy`, `ce_backward`, `layer_norm`, `layer_norm_backward`).
   - Compile-once GPU schedule cache (`compile_step_schedule`, `step_compiled`, `set_compiled_tokens`, `eval_compiled_loss`, `run_compiled_prefix`).
3. **First-class collectives, 1F1B pipeline, and Alpa-style Hybrid Islands planner** (`tape.py`, `plan.py`, `collectives.py`, `cost.py`, `training_planner.py`, `lan_diloco_transformer.py`, `lan_1f1b_transformer.py`):
   - Differentiable `all_reduce`, `copy_to_parallel_region`, `reduce_scatter`, `all_gather`, `p2p_send`, `p2p_recv`.
   - Persistent TCP `YGT1` `P2PChannel` and `NetworkCollectiveGroup` ring collectives.
   - `emit_training_plan()` bridging `gguf_planner.ModelProfile` / `WorkerProfile` into `(intra-op TP, inter-op 1F1B stages, outer DiLoCo islands)`.

---

## 2. ConvNet Fashion-MNIST: Test A (Local M1) & Test B (3-GPU LAN)

### Test A — Single-host Apple M1 (3,072 samples, 3 seeds, Muon, ConvNet 8/16/16 residual)

Reproduce: `PYTHONPATH=. python tools/benchmark_test_a_local.py`

| Workers | `450b147` Deno/wgpu baseline | `training_second_season` Native Metal + `YGT1` | Speedup |
|---:|---:|---:|---:|
| 1 worker | 6.88 s | **2.753 s** | **2.50×** |
| 4 workers | 3.93 s | **1.556 s** | **2.53×** |

### Test B — 3-GPU heterogeneous LAN (15,360 samples, 3 seeds: M1 + M5 + AMD 680M)

Matches the exact [resident-training-nvidia.md](resident-training-nvidia.md) protocol (15,360 samples, 3 seeds, eval 1,024 test images every 1,536 samples).

Reproduce: `PYTHONPATH=. python tools/benchmark_test_b_lan.py --local-ip <M1_IP> --remote ...`

| Setup | Cost | Median wall | Time to loss ≤ 1.5 | Time to loss ≤ 1.0 | Final loss | Final acc |
|---|---:|---:|---:|---:|---:|---:|
| 4× RTX 3060 (previous Ygaraty Deno/wgpu) | Rented | 171.27 s | 53.54 s | — | 0.7710 | 73.34% |
| PyTorch upstream MuLoCo-1 (4× RTX 3060) | Rented | — | 3.53 s | — | — | — |
| **3 local LAN GPUs (M1 + M5 + AMD 680M)** | **\$0** | **15.19 s** (**11.3×** vs 4×3060) | **2.22 s** (**1.59×** vs PyTorch) | **4.33 s** (3/3 seeds) | **0.7796** | **72.36%** |

---

## 3. Single-GPU 3,072-Token Causal Transformer Updates (Tiny, 30M, 97.6M)

`B=24, T=128` (`3,072` tokens/update), fused `W_qkv`, coalesced zero-score-VRAM causal MHA, mixed FP16-compute / FP32-accum.
MHA parity vs. float64 NumPy: `fwd_err <= 6.9e-8`, `bwd_err <= 1.8e-7` on both Apple Metal and AMD Vulkan (RADV).

Reproduce: `PYTHONPATH=. python tools/benchmark_transformer_updates.py --tiers tiny 30m 100m --reps 3`

| Tier (params) | 16-CPU DO baseline | Apple M1 (Metal) | AMD 680M (Vulkan) | Apple M5 (Metal) | 3-GPU aggregate |
|---|---:|---:|---:|---:|---:|
| **Tiny (3.15M)** | ~3.00 s | **0.346 s** (168 GFLOP/s) | **0.161 s** (360 GFLOP/s) | **0.148 s** (391 GFLOP/s) | **0.063 s** (48.6k tok/s) |
| **30M (27.28M)** | 4.64 s (`061`) / 4.43 s (`090`, 51.3 GFLOP/s) | **1.230 s** (409 GFLOP/s) | **0.760 s** (662 GFLOP/s) | **0.465 s** (**1.08 TFLOP/s**) | **0.234 s** (**2.15 TFLOP/s**) |
| **97.6M (`12L×768`)** | 16.3 s (`038` sim) | **3.390 s** (531 GFLOP/s) | **2.125 s** (846 GFLOP/s) | **1.107 s** (**1.63 TFLOP/s**) | **0.599 s** (**3.00 TFLOP/s**) |

### GPT-2 / nanochat KPI comparison ($4.0 \times 10^{19}$ useful FLOPs)

| Setup | Parallelism | Useful compute | Time to nanochat KPI | Speedup vs. DO `061` |
|---|---|---:|---:|---:|
| 16-CPU DigitalOcean (`exp 037`, 30.3M) | Sync WAN task-sharded | 23.5 GFLOP/s | 54.0 years | 0.46× |
| 16-CPU DigitalOcean (`exp 061`, 30.3M) | Sync WAN task-sharded | 51.3 GFLOP/s | 24.7 years | 1.0× |
| Single Apple M1 (Metal, 97.6M) | 1 replica on GPU | 530.5 GFLOP/s | 2.39 years | 10.3× |
| Single AMD 680M (Vulkan, 97.6M) | 1 replica on GPU | 846.3 GFLOP/s | 1.50 years | 16.5× |
| Single Apple M5 (Metal, 97.6M) | 1 replica on GPU | 1,625.1 GFLOP/s | **0.78 years (~9.4 mo)** | **31.7×** |
| **3 local GPUs (M1 + M5 + AMD 680M)** | **DiLoCo (1 replica/GPU)** | **~3.00 TFLOP/s** | **~0.42 years (~5.1 mo)** | **~58.5×** |

---

## 4. Live 3-GPU Heterogeneous LAN DiLoCo Transformer Runs

Trained on real text from this repository (`docs/` + `ygaraty/`, 90% train / 10% held-out validation) using proportional local steps $H_k$, token-weighted outer Nesterov momentum, and fresh-socket-per-RPC chunked `YGT1 f32le` TCP.

Reproduce: `PYTHONPATH=. python tools/run_lan_diloco_transformer.py --tier tiny --rounds 4 --local-ip <HOST_IP> --local-steps 20 --remote ...`

| Tier (params) | Setup | Wall time | Real tokens | Live tok/s | Useful GFLOP/s | Speedup vs 1×M1 | Sync % | Held-out val loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Tiny (3.15M) | 1× Apple M1 (Metal) | 36.65 s | 245,760 | 6,706 | 126.8 | 1.00× | 0.5% | `8.3247 → 4.1852` |
| **Tiny (3.15M)** | **3-GPU LAN** (`M1 H=20`, `AMD H=42`, `M5 H=46`) | **39.83 s** | **1,327,104** | **33,323** | **629.9** | **4.97×** | **13.6%** | **`8.3247 → 3.7944`** |
| 30M (27.3M) | 1× Apple M1 (Metal) | 33.50 s | 61,440 | 1,834 | 300.2 | 1.00× | 5.3% | `9.7737 → 5.8864` |
| **30M (27.3M)** | **3-GPU LAN `f32le`** (`M1 H=8`, `AMD H=12`, `M5 H=20`) | 106.09 s | 368,640 | 3,475 | 568.7 | 1.89× *(11.1× vs DO `061`)* | 63.4% | `9.7737 → 5.3038` |
| **30M (27.3M)** | **3-GPU LAN `f16le`** (`M1 H=16`, `AMD H=24`, `M5 H=40`) | **65.60 s** | **491,520** | **7,493** | **1,226.3** | **4.09×** *(23.9× vs DO `061`)* | **7.8%** | **`9.7958 → 5.1113`** |

---

## 5. Live 3-Stage Heterogeneous 1F1B Pipeline Transformer (Metal → Vulkan → Metal)

Splits a Causal Transformer by layers across **Apple M5 (Metal, Stage 0) → AMD Radeon 680M (Vulkan, Stage 1) → Apple M1 (Metal, Stage 2)** over TCP `YGT1` `P2PChannel` links using `schedule_1f1b` + activation checkpointing.

- **Exact parity:** 3-stage loopback matches single-GPU training to **`0.00e+00`** max loss difference across steps (`peak_inflight_microbatches = [3, 2, 1]`).
- Reproduce: `PYTHONPATH=. python tools/run_lan_1f1b_transformer.py --spec 160m --stage <0|1|2> --num-stages 3 ...`

| Model (layers) | Stage split (M5 → AMD → M1) | Arena / GPU | Peak in-flight | Wall time | Live tok/s | Useful GFLOP/s | Loss trajectory |
|---|---|---:|---|---:|---:|---:|---|
| **97.6M** (`12L×768`) | `4 + 4 + 4` layers | **494 / 398 / 518 MB** *(7.1×–9.2× less)* | `[3, 2, 1]` | 24.1–25.2 s (6 steps) | 733–765 | ~448 | `9.6062 → 1.5600` |
| **161.3M** (`21L×768`, `f32le`) | `7 + 7 + 7` (equal) | 864 / 768 / 896 MB | `[3, 2, 1]` | 31.4–32.8 s (5 steps) | 469–489 | ~474 | `9.6073 → 3.2838` |
| **161.3M** (`21L×768`, `f16le`) | **`11 + 6 + 4`** *(Alpa-balanced)* | **1,284 / 663 / 581 MB** | `[3, 2, 1]` | **23.0–24.0 s** (**1.37×** faster) | **641–669** | **~647** | **`9.6073 → 3.2765`** |
| **318.8M** (`24L×1024`, `f16le`) | **`12 + 7 + 5`** *(Alpa-balanced)* | **2,039 / 1,130 / 962 MB** | `[3, 2, 1]` | **22.2–23.6 s** (4 steps) | **261–277** | **~530** | **`9.5452 → 4.0156`** |

- **`T=1024` causal MHA parity:** Verified on Apple Metal at `T=1024, Dh=64` with `fwd_err = 5.17e-8` and `bwd_err = 1.57e-6` (`row_fast_f32` supports up to `T <= 2048` on both Metal and Vulkan with zero materialized score VRAM).
