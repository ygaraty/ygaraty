# Native training contributors on a LAN

Experimental synchronous ConvNet training with **1, 2, 4 or 10 native GPU
workers**, our Tape/compiler and the public WebGPU kernels. Deno uses wgpu
directly: no Chromium, browser profiles, WebRTC or TURN is needed.

Each worker holds the whole model and trains a shard of the same global batch.
Gradients move directly up a binary peer tree. The root runs one shared Adam
update and broadcasts weights back down the tree. This is a separate experiment
from [DiLoCo's local training rounds](distributed-training.md).

## Prepare the machines

Install the same public Ygaraty revision and Deno on every worker. Deno **2.9.5**
is locally tested. On Linux, the GPU driver must expose Vulkan/WebGPU; installing
CUDA alone does not establish that. Workers reject unavailable and software
fallback adapters. A [RunPod RTX 4090 preflight](https://github.com/ygaraty/ygaraty/blob/main/research/runpod-native-preflight.md)
passed on Ubuntu 24.04 with Deno 2.9.5. A
[one-versus-four physical RTX 3060 comparison](https://github.com/ygaraty/ygaraty/blob/main/research/vast-native-one-vs-four.md)
also passed numerical checks: learning quality stayed close, but four workers
were slower over the tested internet links. Low-latency LAN scaling remains
unmeasured; see also the [local pilot](https://github.com/ygaraty/ygaraty/blob/main/research/native-peer-tree.md).

On a minimal Ubuntu GPU container, install `libvulkan1`, `vulkan-tools` and
`libegl1` alongside the injected NVIDIA graphics libraries. Our initial container
could see the GPU in `nvidia-smi` but selected software Vulkan until the EGL
loader was installed. Confirm the adapter name and hardware status before a run.

Use one worker per physical GPU initially. A machine with several GPUs needs
explicit device isolation: launching several workers does not automatically
assign them different GPUs. Record actual GPU identities before interpreting
scaling results.

Workers must reach each other directly on their private addresses. Allow the
chosen TCP port between cluster machines, and allow the coordinator to reach
every worker. The example uses HTTP on a trusted private LAN/VPC. For connections
across the public internet, use a private encrypted network. Configurations
contain a shared session secret; transfer them privately and never commit them.

## Create a session

On the coordinator, supply one reachable URL per worker. `--num-workers` is
mandatory; supported values are **1, 2, 4 and 10**.

```bash
ygaraty train lan init --num-workers 2 \
  --hosts http://192.168.1.10:8780 http://192.168.1.11:8780 \
  --directory lan-session
```

This writes `coordinator.json` and `worker-0.json`, `worker-1.json`, etc. with
private file permissions. Copy each worker's file to its matching machine.
The source fingerprint must match on every machine. Generate a new session after
changing the runtime source. The coordinator needs only Python and NumPy; workers
add Deno and a working GPU driver.

## Start contributors from the command line

On the first worker:

```bash
ygaraty train lan worker --config lan-session/worker-0.json \
  --bind 192.168.1.10 --port 8780
```

On the second worker:

```bash
ygaraty train lan worker --config lan-session/worker-1.json \
  --bind 192.168.1.11 --port 8780
```

Each command prints its rank and detected GPU once ready. The default bind
address is loopback; set the private interface for a multi-machine run. Stop
contributors with Ctrl-C after the experiment. Worker processes remain available
for inspection after completion, but each new experiment needs fresh processes
and a new session.

## Run training

```bash
ygaraty train lan run --config lan-session/coordinator.json \
  --num-workers 2 --dataset fashion-mnist \
  --global-batch 40 --steps 100 --eval-interval 20 \
  --eval-examples 1024 --verify-steps 3 \
  --output runs/lan-2/report.json
```

Dataset downloads are checksum-verified. The driver writes a JSON report and
final weights in an NPZ file. Reports contain worker adapter/runtime details,
per-step loss, evaluation loss/accuracy, elapsed time, tensor-body byte counts,
sample sequence and source hashes. `--verify-steps` compares initial updates
against the full-batch Python reference, with a maximum absolute weight-error
gate of `2e-5`. Verification and evaluation time are included in reported wall
time, so use the same settings for comparisons.

The default residual ConvNet uses channels `8 16 16`; change them with
`--channels`. Global batch size must be between the worker count and 64. It need
not divide evenly: the reduction weights each shard by its sample count.

For a 1/2/4/10 comparison, repeat session creation and training with each count
and its matching host list. Keep the global batch, steps, model, dataset, seed,
precision and evaluation settings fixed. Use at least three repetitions and
alternate measurement order. Compare time to the same observed evaluation loss
as well as throughput; three smoke-test updates do not show convergence.

## Local protocol pilot

From a public source checkout:

```bash
PYTHONPATH=. python tools/native_tree_pilot.py \
  --workers 1 2 4 10 --dataset fashion-mnist \
  --output-dir runs/native-pilot
```

This launches isolated local Deno processes, checks three updates against the
reference, then stops them and verifies their ports have closed. It uses one
physical GPU and **does not measure multi-GPU scaling**. Add `--cpu-test` to test
the protocol without a GPU; CPU reports are explicitly marked `float64`.

## Current limits

- Tensors use versioned binary little-endian float64 frames, with bounded sizes,
  shape/finite checks and payload checksums. GPU kernels compute in float32;
  transport does not quantize their results further. Tensor data is not JSON or
  base64. Input plans and batches still come from the coordinator each step.
- This is a host-memory HTTP collective, not GPU-direct/RDMA. Reduction and Adam
  run on worker CPUs; convolution/matrix kernels run on the GPU. The root sends
  final weights to the coordinator for evaluation, never leaf gradients.
- Membership is fixed. A missing peer, rejected tensor or partial broadcast
  aborts the run. Duplicate step requests reuse the same result. There is no
  resume, elastic membership or rollback after a partial broadcast: restart all
  workers with a new session. Failed reports are retained.
- The included Fashion-MNIST model is small. Ten GPUs may be slower because
  communication dominates; a successful run is not a speedup claim.

For cloud experiments, use same-region/private-network machines, check quota and
availability, measure actual latency/bandwidth, and arrange automatic resource
destruction independently of the training process. A VPC is not proof of a
particular LAN bandwidth or physical placement. Stopping training does not stop
cloud billing.

## Native DiLoCo and Muon experiments

The source-checkout harness also runs the transactional DiLoCo protocol through
Deno, using the same Tape/compiler and training client as browser contributors.
This path uses JSON tensors over coordinator HTTP; it does not use the binary
peer tree described above.

On a Linux host with four NVIDIA GPUs, Vulkan tools and Mesa's device-select
layer, first verify that each process can see exactly one distinct physical GPU:

```bash
python tools/probe_training_gpus.py --expected 4 --output runs/gpu-private
```

Keep that directory private: its probe report includes GPU identifiers. The
probe writes `selectors-1.json` and `selectors-4.json` for the harness. A failed
probe must be fixed before interpreting worker counts as physical GPU counts.

Check the one-worker numerical result against the Python reference:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=. python tools/training_e2e.py \
  --runtime deno --num-workers 1 \
  --gpu-selectors runs/gpu-private/selectors-1.json \
  --precision webgpu --optimizer muon --channels 8 16 16 \
  --batch-size 16 --local-steps 2 --rounds 2 --timeout 300 \
  --output runs/muon-parity-1.json
```

Repeat with `--num-workers 4`, `selectors-4.json`, and a separate output file.
Both must pass the maximum absolute weight-error gate of `5e-5`. Without a
selector file, Deno chooses its default GPU; several processes may share it.

For measured training, add `--training-run --dataset fashion-mnist`. Match
`num_workers × rounds × local_steps × batch_size` between arms and evaluate at
matching aggregate sample counts. Keep optimizer settings and seed fixed within
each pair, alternate run order across seeds, and retain failed trials. The
harness stops its contributor processes and coordinator after each run; it does
not destroy cloud rentals.

### GPU-resident local training

Supported rounds — including Llama/Causal LM, Encoder-Decoder, ConvNet, MLP, and
multi-loss recipes — execute the compiled `ShapeTape` graph fully GPU-resident
across all local steps. Weights and optimizer moments upload once per round;
only per-step batch constants upload for each step. Forward/backward
intermediates stay on-device, and scratch buffers are reused after their last
reader.

One final readback retrieves losses, weights and optimizer state. The trainer
publishes them only after the complete round succeeds. Cancellation, device loss
or a nonfinite intermediate leaves the previous checkpoint unchanged. Global
rebasing, outer DiLoCo updates and held-out evaluation retain their existing path.

WebGPU provides two resident paths in `resident_training.mts`:
- **Single-source `f32` arena path (`training_wgsl_generated.mjs`):** generated from `ygaraty/backends/native/training/kernel_codegen.py` alongside Metal, Vulkan, and HIP. Covers all 37 point/norm/RoPE/MHA/dropout/optimizer ops, 8 conv/pool ops, and 16×16 tiled `matmul` in a single unified `f32` arena buffer (up to 512 MiB / device `maxStorageBufferBindingSize`, 100,000 tasks, 2D dispatch grids) with 1 GPU submission and 1 readback per round.
- **Compensated `vec2<f32>` path:** retained for legacy compensated ConvNet parity (`arithmetic === 'compensated'`, bounded to 20,000 tasks, 64 MiB uploads, 256 MiB arena). Unsupported operations or oversized plans fall back cleanly before GPU execution starts; execution errors fail the round rather than silently switching arithmetic.

```sh
PYTHONPATH=. python tools/check_resident_training.py --output /tmp/resident-check.json
PYTHONPATH=. python tools/benchmark_resident_training.py \
  --num-workers 1 --samples 768 --output /tmp/resident-comparison
```

The Deno benchmark control `--training-execution tasks` keeps the previous
per-step path, including the earlier resident Muon optimization. The default is
`--training-execution resident`. Optimizer-only timings are omitted for full
resident rounds because GPU timestamps are not collected.

### Muon-only execution

The per-step fallback keeps each supported Newton–Schulz block on the GPU,
with one submission and one readback per convolution matrix. The compiler keeps
portable Tape operations; compensated arithmetic and optimizer equations are
preserved. Momentum, normalization and final weight updates still run on the host.

This path supports whole matrices that fit a single compiler tile, with a 64 MiB
intermediate allocation bound. Tiled or unsupported graphs use the existing task
executor; GPU execution errors still fail the operation. Float32 requests retain
the existing execution path. Buffers are scoped to a block, not cached across steps.

Run `PYTHONPATH=. python tools/benchmark_muon.py --output /tmp/muon.json` for local
numerical checks and paired timings. See the
[local results](https://github.com/ygaraty/ygaraty/blob/main/research/muon-resident-local.md) and
[NVIDIA results](https://github.com/ygaraty/ygaraty/blob/main/research/muon-resident-nvidia.md) for the earlier Muon-only measurements and reproduction commands.
The [full-round comparison](https://github.com/ygaraty/ygaraty/blob/main/research/resident-training-local.md) measures the
additional benefit of keeping forward/backward and state on GPU.

The [full-round NVIDIA comparison](https://github.com/ygaraty/ygaraty/blob/main/research/resident-training-nvidia.md)
checks one/four physical RTX 3060 GPUs against upstream MuLoCo-1 across three seeds.

### Coordinator profiling

Training assignment requests now wait up to 20 seconds for work and wake when
contributors join or a round commits or aborts. Authentication is rechecked after
waking. Assignment JSON is cached only for the current round, up to 16 MiB per
worker, and cleared on commit or rollback. Checkpoint durability is unchanged.

Use `tools/profile_training_coordinator.py` for phase timers or its separate
`--preparation-only` CPU profile. Use `tools/benchmark_training_coordinator.py`
with a baseline checkout for unprofiled comparisons. The
[local report and reproduction commands](https://github.com/ygaraty/ygaraty/blob/main/research/coordinator-overhead-local.md)
include source hashes, retry/recovery checks and all three-seed measurements.

## Native Metal and Vulkan training

For single-GPU and heterogeneous LAN training without Deno or PyTorch,
`ygaraty/backends/native/metal_training.py` auto-selects **Apple Metal**
(`metal_training.m` + `metal_training.metal` + `MPSMatrixMultiplication`) on
Apple Silicon or **Vulkan 1.2** (`vulkan_training.c` + `vulkan_training.comp`,
zero `vulkan-headers` required) on Linux GPUs. Both share the exact same
`yg_train_*` C ABI and encode an entire $H$-step local round into a single
command buffer over a unified/host-visible arena.

### Measured Metal vs. Vulkan single-GPU results

| Benchmark | `450b147` Deno/wgpu (M1) | Native Metal (Apple M1) | Native Vulkan (AMD 680M RADV) |
|---|---:|---:|---:|
| ConvNet 8/16/16 Muon (3,072 samples) | 6.88 s | **1.921 s** (1.30 s GPU, 3.58× faster) | **1.497 s** (1.06 s GPU, 4.60× faster) |
| GEMM `1024³` (FP32 / FP16-accum-FP32) | — | 0.66 / **1.03 TFLOP/s** | 1.54 / **1.56 TFLOP/s** |
| GEMM `2048³` (FP32 / FP16-accum-FP32) | — | 1.30 / **1.44 TFLOP/s** | 1.60 / **1.68 TFLOP/s** |
| 2.25M Causal Transformer (2 islands, 15,360 tok) | — | **1,413.7 GPU tok/s** (loss 5.28 → 3.54) | **1,799.8 GPU tok/s** (loss 5.28 → 3.57) |

Run parity tests and benchmarks locally on Metal or Linux Vulkan:

```bash
PYTHONPATH=. python -m unittest -v tests/test_metal_training.py
PYTHONPATH=. python tools/benchmark_metal_training.py
```

### Heterogeneous LAN 1F1B pipeline (Metal ↔ Vulkan)

`tools/run_lan_1f1b.py` splits a model across two hosts over persistent TCP
`YGT1` sockets (`P2PChannel`) executing `schedule_1f1b`. On a live LAN test
between an Apple M1 (Stage 0, Metal) and an AMD Radeon 680M (Stage 1, Vulkan),
15 steps × 4 microbatches × batch 64 (`hidden=512`, `YGT1 f32le`) ran in
**1.92 s** (**~2,000 samples/s**, 7.51 MB/direction) with smooth loss drop from
`2.8147 → 1.9622`.

```bash
# Host 0 (e.g. Mac Metal)
PYTHONPATH=. python tools/run_lan_1f1b.py --stage 0 --port 19780 --steps 15

# Host 1 (e.g. Linux AMD Vulkan)
PYTHONPATH=. python tools/run_lan_1f1b.py --stage 1 --peer-host <HOST0_IP> --port 19780 --steps 15
```

### Batched 3,072-token Causal Transformer updates (Tiny, 30M, 97.6M)

With fused `W_qkv`, coalesced 4×64 register-accumulated zero-score-VRAM causal
MHA (`mha_causal_fwd` / `mha_causal_bwd`), threadgroup-parallel `cross_entropy`
/ `layer_norm` (`row_fast_f32`), compile-once GPU schedules
(`compile_step_schedule` / `step_compiled`), and chunked `YGT1` framing
(`encode_chunked` / `decode_chunked`), single consumer GPUs outperform the
earlier 16-CPU DigitalOcean cluster across all three Transformer tiers
(`B=24, T=128 = 3,072 tokens/update`, mixed FP16-compute / FP32-accum):

| Tier (params) | 16-CPU DO baseline | Apple M1 (Metal) | AMD 680M (Vulkan) | Apple M5 (Metal) | 3-GPU LAN eff. |
|---|---:|---:|---:|---:|---:|
| Tiny (3.15M) | ~3.00 s | **0.346 s** (168 GFLOP/s) | **0.161 s** (360 GFLOP/s) | **0.148 s** (391 GFLOP/s) | **0.063 s** (48.6k tok/s) |
| 30M (27.28M) | 4.64 s (`061`) / 4.43 s (`090`, 51 GFLOP/s) | **1.230 s** (409 GFLOP/s) | **0.760 s** (662 GFLOP/s) | **0.465 s** (1.08 TFLOP/s) | **0.234 s** (2.15 TFLOP/s) |
| 97.6M (12L×768) | 16.3 s (`038` sim) | **3.390 s** (531 GFLOP/s) | **2.125 s** (846 GFLOP/s) | **1.107 s** (1.63 TFLOP/s) | **0.599 s** (3.00 TFLOP/s) |

```bash
PYTHONPATH=. python tools/benchmark_transformer_updates.py --tiers tiny 30m 100m --reps 3
```

### Live 3-GPU heterogeneous LAN DiLoCo Transformer runs (M1 + M5 + AMD 680M)

`tools/run_lan_diloco_transformer.py` runs token-weighted heterogeneous DiLoCo
over fresh-socket chunked `YGT1 f32le` TCP using compile-once GPU schedules with
in-place token injection on real repository text (`1.21M` train / `134k` val
tokens for Tiny; `902k` / `100k` for 30M):

| Tier | Setup | Wall time | Tokens | Live tok/s | Useful GFLOP/s | Sync % | Held-out val loss |
|---|---|---:|---:|---:|---:|---:|---:|
| Tiny (3.15M) | 1× Apple M1 (Metal) | 36.65 s | 245,760 | 6,706 | 126.8 | 0.5% | `8.3247 → 4.1852` |
| **Tiny (3.15M)** | **3-GPU LAN** (M1 `H=20` + AMD `H=42` + M5 `H=46`) | **39.83 s** | **1,327,104** | **33,323** (**4.97×**) | **629.9** | **13.6%** | **`8.3247 → 3.7944`** |
| 30M (27.3M) | 1× Apple M1 (Metal) | 33.50 s | 61,440 | 1,834 | 300.2 | 5.3% | `9.7737 → 5.8864` |
| **30M (27.3M)** | **3-GPU LAN `f32le`** (M1 `H=8` + AMD `H=12` + M5 `H=20`) | 106.09 s | 368,640 | 3,475 (1.89×) | 568.7 (11.1× vs DO `061`) | 63.4% | `9.7737 → 5.3038` |
| **30M (27.3M)** | **3-GPU LAN `f16le`** (M1 `H=16` + AMD `H=24` + M5 `H=40`) | **65.60 s** | **491,520** | **7,493** (**4.09×**) | **1,226.3** (**23.9×** vs DO `061`) | **7.8%** | **`9.7958 → 5.1113`** |

### Live 3-stage heterogeneous 1F1B Pipeline Transformer (Metal → Vulkan → Metal)

**1F1B (One Forward, One Backward)** splits a model's layers across $S$ GPUs and
splits each global batch into $M$ microbatches. After filling the pipeline during
warmup, each stage alternates **1 forward (`F`)** and **1 backward (`B`)**,
immediately freeing activations as each backward completes:

```text
Stage 0 (M5,  L0..11): F0 F1 F2 | F3 B0 F4 B1 F5 B2 | B3 B4 B5
Stage 1 (AMD, L12..18):   F0 F1 | F2 B0 F3 B1 F4 B2 | F5 B3 B4 B5
Stage 2 (M1,  L19..23):      F0 | B0 F1 B1 F2 B2 F3 | B3 F4 B4 F5 B5
```

Unlike naive GPipe (which buffers all $M$ microbatches before starting backward),
1F1B caps in-flight activations per GPU at `num_stages` (`[3, 2, 1]` on 3 GPUs).
Combined with activation checkpointing (storing only `h_in`), a **318.8M**
model trains in `< 2.1 GB` per GPU with **`0.00e+00`** loss diff vs. single-GPU
reference on loopback:

| Model (layers) | Stage split (M5 → AMD → M1) | Arena/GPU | Wall time | Live tok/s | Useful GFLOP/s | Loss trajectory |
|---|---|---:|---:|---:|---:|---|
| **97.6M** (`12L×768`, `f32le`) | `4 + 4 + 4` (equal) | **494 / 398 / 518 MB** *(7.1×–9.2× less)* | 24.1–25.2 s (6 steps) | 733–765 | ~448 | `9.61 → 1.56` |
| **161.3M** (`21L×768`, `f32le`) | `7 + 7 + 7` (equal) | 864 / 768 / 896 MB | 31.4–32.8 s (5 steps) | 469–489 | ~474 | `9.61 → 3.28` |
| **161.3M** (`21L×768`, `f16le`) | **`11 + 6 + 4`** *(Alpa-balanced)* | **1,284 / 663 / 581 MB** | **23.0–24.0 s** (**1.37×** faster) | **641–669** | **~647** | **`9.61 → 3.28`** |
| **318.8M** (`24L×1024`, `f16le`) | **`12 + 7 + 5`** *(Alpa-balanced)* | **2,039 / 1,130 / 962 MB** | **22.2–23.6 s** (4 steps) | **261–277** | **~530** | **`9.55 → 4.02`** |

`row_fast_f32` causal and cross FlashAttention supports **arbitrary sequence
lengths** ($T > 2048$, including $T = 4096$ and $T = 8192$ with $O(T)$ linear
VRAM), **Grouped-Query Attention (`kv_heads` dividing `heads`)** with
post-projection `rope_theta`, and head dimensions up to **`Dh <= 128`** across
Metal, Vulkan, and HIP (with 64-row multi-workgroup tiling and a 2-pass backward
split that keeps per-workgroup shared memory at 2 KiB).

### Mixed-Dtype (FP16/FP32) Training Arena

When `mixed_precision=True` on FP16-capable native GPUs (Apple Metal, Vulkan 1.2
with `storageBuffer16BitAccess` + `shaderFloat16`, and ROCm/HIP),
`NativeTrainingExecutor` automatically enables **packed FP16 forward
activations** (`fp16_activations=True`, encoded via bit 31 on
`YGViewDesc.stride`) while keeping master weights, optimizer moments, losses,
and backward gradients in FP32 (requiring zero dynamic loss scaling and zero
extra ABI structs). On Apple Metal MPS GEMMs, FP16 arena inputs are consumed
zero-copy without transient F32→F16 casts; on Vulkan 1.2, a fourth aliased
`float16_t` storage binding maps the same backing `VkBuffer` at zero extra VRAM.

Measured single-GPU VRAM & parity (`mixed_precision=True`, FP32 arena vs. packed
FP16 forward activation arena):

| Model / Context | Device | FP32 Arena | FP16 Activation Arena | Step 2 Time | Loss Parity |
|---|---|---:|---:|---:|---|
| 60.46M Translator (`B=8, T=128`) | Apple M5 (Metal) | `1,791.8 MB` | **`1,340.2 MB`** (`-451.6 MB`, `-25.2%`) | `1,389.9 → 1,363.1 ms` | `6e-5` |
| 60.46M Translator (`B=8, T=128`) | AMD 680M (Vulkan) | `1,791.8 MB` | **`1,340.2 MB`** (`-451.6 MB`, `-25.2%`) | `2,043.6 → 2,016.1 ms` | `1.2e-4` |
| 60.46M Translator (`B=8, T=128`) | Apple M1 (Metal) | `1,791.8 MB` | **`1,340.2 MB`** (`-451.6 MB`, `-25.2%`) | `3,673.8 → 3,904.3 ms` | `3.3e-4` |
| GQA `T=4096` (`8Q/2KV`, `rope_theta=5e5`) | AMD 680M (Vulkan) | `221.8 MB` | **`187.2 MB`** (`-34.6 MB`, `-15.6%`) | `1,828.4 → 1,830.2 ms` | `1e-5` |
| GQA `T=4096` (`8Q/2KV`, `rope_theta=5e5`) | Apple M1 (Metal) | `221.8 MB` | **`187.2 MB`** (`-34.6 MB`, `-15.6%`) | `13,761.9 → 12,503.7 ms` | `5e-5` |

#### Generic `ShapeTape` 1F1B Pipeline (any recipe + sparse tied-embedding sync)

Passing `--recipe <file>` to `ygaraty train --distribution pipeline` (or `ygaraty train pipeline`) runs the generic `ShapeTape`-driven 1F1B engine (`partition_compiled_tape_for_pipeline()` + single-arena phased GPU execution):

- **Any declarative recipe:** Llama (`RMSNorm` + `RoPE` + `SwiGLU`), Causal LM, Encoder-Decoder seq2seq (automatically threading multi-hop skip tensors like `enc_out` across intermediate stages), ConvNets, MLPs, and multi-loss DAGs.
- **Full on-GPU training step:** single-arena `1/M` microbatch gradient accumulation, true global L2 gradient clipping across all stages (`clip_norm`), on-GPU `AdamW` / `Muon` / `SGD`, cosine/inv-sqrt LR schedules, sharded per-stage checkpoints (`--checkpoint-dir` / `--resume-from`), and forward-only validation (`--eval-interval`).
- **Sparse active-row tied-embedding sync + 1-hop shortcut:** for endpoint-only tied weights (e.g. `tok_emb` on Stage 0 and `lm_head` on Stage $S-1$), `--rendezvous` opens a direct Stage 0 ↔ Stage $S-1$ shortcut channel (bypassing intermediate stages completely) and automatically transmits only non-zero embedding gradient rows (`f32le` indices + `wire_dtype` values) whenever `< 50%` of vocabulary rows are active.
- **Firewall-safe zero-config `--rendezvous`:** Stage 0 hosts a lightweight coordination port (`--rendezvous-port`), gathers per-stage `--capacity` speeds for automatic heterogeneous layer cuts, and wires neighbor links using an **even-listens / odd-connects** topology so firewalled middle stages (e.g., Linux `ufw`) need zero open inbound ports.

Live 3-GPU LAN validation on the **60.46M EN→PT-BR Muon Translator** ([`recipes/translator_en_pt_60m.json`](https://github.com/ygaraty/ygaraty/blob/main/recipes/translator_en_pt_60m.json), `7,3,2` split, `12,288` target tok/step, `--corpus docs`, `M5 Metal → AMD 680M Vulkan → M1 Metal`):

| Configuration | Arena VRAM (M5 / AMD / M1) | Wall (3 steps) | Live tok/s | Stage 0 / AMD Wire | Loss Parity vs. 1× M5 |
|---|---:|---:|---:|---:|---|
| 1× Apple M5 (reference) | `2,146 MB` | `39.19 s` | **940.6** | `0 MB` | `10.4263 → 9.2476 → 8.2724` |
| 3-Stage 1F1B (`f32le` chain) | `1,248 / 441 / 1,059 MB` | `86.78 s` | `424.8` | `259.5 / 519.0 MB` | `8.4e-5` (`--synthetic`) |
| 3-Stage 1F1B (`f16le` chain) | `1,248 / 441 / 1,059 MB` | `64.85 s` (`1.34×`) | `568.5` | `165.8 / 331.5 MB` | `7.3e-5` (`--synthetic`) |
| **3-Stage 1F1B (Sparse + 1-hop, real text)** | **`1,248 / 441 / 1,059 MB`** *(4.86×↓ AMD)* | **`48.17 s` (`1.80×`)** | **`765.4`** | **`78.8 / 144.0 MB`** *(`7.21%` rows)* | **`10.4263 → 9.2476 → 8.2725` (`4.1e-5`)** |

See [research/generic-1f1b-local.md](https://github.com/ygaraty/ygaraty/blob/main/research/generic-1f1b-local.md) for the full 1F1B vs. DiLoCo vs. remote MI300X comparison and [research/training-second-season-local.md](https://github.com/ygaraty/ygaraty/blob/main/research/training-second-season-local.md) for the Season 2 benchmark tables.

### CLI subcommands (`ygaraty train`)

All native Metal/Vulkan/HIP/CPU and browser WebGPU training paths are wired directly into the `ygaraty train` CLI:

```bash
# 1. Host an HTTP DiLoCo session for ANY recipe (browser WebGPU + native contributors)
ygaraty train serve --recipe recipes/llama_tiny.py --corpus ./data --num-workers 2 --rounds 10 --local-steps 8 --open-browser

# Join natively on Metal / Vulkan / HIP / CPU alongside browser WebGPU tabs:
ygaraty train contribute --url http://192.168.1.10:8766 --token <JOIN_TOKEN> --mixed-precision --backend auto

# 2. Run recipe-agnostic DiLoCo over raw chunked f16le YGT1 TCP (zero HTTP)
ygaraty train --recipe recipes/llama_tiny.py --distribution diloco --workers 3 --rounds 4 --local-steps 16 --wire-dtype f16le --corpus ./data
ygaraty train --recipe recipes/llama_tiny.py --distribution diloco --worker --host 192.168.1.10 --port 19800 --local-steps 40

# Works with .npz arrays, image datasets, or --synthetic too:
ygaraty train --recipe recipes/convnet_fashion_mnist.json --distribution diloco --workers 2 --rounds 4 --dataset fashion-mnist

# 3. Emit an Alpa or generic ShapeTape placement plan for any recipe
ygaraty train plan --recipe recipes/causal_lm_100m.json --stage-capacities 3.1,1.6,1.0

# 4. Run a 3-stage heterogeneous ShapeTape 1F1B Pipeline (auto-wired via rendezvous, any recipe, on-GPU AdamW/Muon/SGD + checkpoints)
ygaraty train --recipe recipes/llama_tiny.py --distribution pipeline --stage 0 --num-stages 3 --rendezvous-port 19850 --capacity 3.1 --checkpoint-dir runs/pipe
ygaraty train --recipe recipes/llama_tiny.py --distribution pipeline --stage 1 --num-stages 3 --rendezvous <S0_IP>:19850 --capacity 1.6 --checkpoint-dir runs/pipe
ygaraty train --recipe recipes/llama_tiny.py --distribution pipeline --stage 2 --num-stages 3 --rendezvous <S0_IP>:19850 --capacity 1.0 --checkpoint-dir runs/pipe

# Or wire static P2P ports explicitly with manual --layer-split:
ygaraty train --recipe recipes/causal_lm_100m.json --distribution pipeline --stage 0 --num-stages 3 --layer-split 6,4,2 --next-port 19826
ygaraty train --recipe recipes/causal_lm_100m.json --distribution pipeline --stage 2 --num-stages 3 --layer-split 6,4,2 --prev-port 19827
ygaraty train --recipe recipes/causal_lm_100m.json --distribution pipeline --stage 1 --num-stages 3 --layer-split 6,4,2 --prev-host <S0_IP> --prev-port 19826 --next-host <S2_IP> --next-port 19827
```

### Regularization, Gradient Clipping, Cross-Attention & Encoder-Decoder Core

`ygaraty/training/lan_diloco_transformer.py` and the native Metal/Vulkan
kernels (`metal_training.{metal,m,py}`, `vulkan_training.{comp,c}`) include
general-purpose training primitives for both decoder-only and seq2seq
Encoder-Decoder models:

#### `TransformerTierSpec` options

| Field | Default | Description |
|---|---|---|
| `label_smoothing` | `0.0` | Cross-entropy label smoothing factor $\epsilon \in [0, 1)$. |
| `weight_decay` | `0.0` | Decoupled AdamW weight decay (`op == 13u`), applied to 2D weight matrices only (skips 1D LayerNorm scale/bias). |
| `dropout` | `0.0` | Stateless inverted GPU dropout (`op == 27u`, deterministic hash mask from `(seed, tag, row, col)`), automatically disabled during `eval_compiled_loss`. |
| `warmup_steps` | `0` | Linear warmup followed by `inv_sqrt_lr` or `cosine_lr` decay via `set_compiled_lr`. |
| `lr_schedule` / `total_steps` / `min_lr_ratio` | `"inv_sqrt"` / `0` / `0.1` | Selects `inv_sqrt` or `cosine` LR schedule (`compute_lr`). |
| `ignore_index` | `0xFFFFFFFF` | Target token ID masked out of `cross_entropy` and `ce_backward`; `set_compiled_tokens` dynamically updates the active token count per batch. |
| `clip_norm` | `0.0` | Global L2 gradient norm clipping (`> 0` inserts 256-thread `sum_squares` (`op == 8u`) + `clip_gradient` before AdamW). |
| `enc_layers` | `0` | When `> 0`, `build_transformer_step_plan` dispatches to `build_encdec_step_plan`: bidirectional encoder + causal/cross-attention decoder with tied `tok_emb`/`lm_head` and fixed sinusoidal positional encodings (`sinusoidal_pos_encoding`). |
| `src_seq_len` | `0` | Encoder source sequence length (`0` defaults to `seq_len`). Cross-attention kernels (`mha_cross_fwd` `28u`, `mha_cross_bwd_q` `29u`, `mha_cross_bwd_kv` `30u`) support optional `PAD=0` key masking via `src_ids`. |

#### Compiled schedule, checkpointing & coordinator options

- **`MetalTrainingExecutor` dynamic controls:** `set_compiled_tokens(compiled, inp, tgt, src_ids=...)`, `set_compiled_bucket(compiled, seq_len, src_seq_len=..., enc_pos=..., dec_pos=...)` (zero-VRAM in-place `(B, T)` length-bucket switching keeping `B * T` constant), `set_compiled_lr(compiled, lr)`, `set_compiled_dropout(compiled, seed=..., training=...)`, and `eval_compiled_loss(compiled, inp, tgt, src_ids=...)`.
- **Atomic `.npz` checkpoints & SWA:** `save_checkpoint` / `load_checkpoint` persist weights, DiLoCo outer momentum, and step metadata atomically; `average_checkpoints(paths, out_path)` averages multiple checkpoints; `swa_start_round` in `run_coordinator` maintains an online running average of global weights and saves `swa.npz`.
- **`run_coordinator` options:** `outer_lr` (`0.7`), `outer_momentum` (`0.9`), `checkpoint_dir`, `resume_from`, `eval_interval`, `timeout` (`3600.0` s), and `on_round(record)` callback for live metric/CSV logging.
- **Wi-Fi resilient RPC (`_rpc_call`):** Fresh-socket-per-RPC chunked `YGT1` framing with `timeout=120.0` s and `retries=12` (linear backoff capped at `5.0` s) to tolerate transient LAN/Wi-Fi stalls.
