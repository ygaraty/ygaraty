# Qwen4-35B-A3B over Wi-Fi: 31.95 tok/s Aggregate, 13.03 tok/s Single-Chat (MTP), and 32K Context

This report documents the end-to-end optimization run on **Qwen4-35B-A3B (`Q4_K_M`)** across two heterogeneous consumer machines connected over Wi-Fi:

- **Worker 0 (Linux):** AMD Ryzen 9 PRO 6950H / integrated Radeon 680M (RADV Vulkan, 28 GiB shared RAM, 8 CPU expert threads).
- **Worker 1 (macOS):** Apple M5 (Metal, 24 GiB unified memory, 4 CPU expert threads).

Starting from the previous [performance development baseline](qwen4-performance-development.md) (**15.28 tok/s** 4-chat aggregate / **8.57 tok/s** single-chat at 2K context), five stacked changes pushed performance past the **30 tok/s** aggregate target while expanding single-chat speed by **+52%** and context length by **16×** (to **32,768 tokens**):

| Milestone | Split (Linux / M5) | Workload | Measured Throughput | Key Latency / Memory / Parity |
| --- | --- | --- | --- | --- |
| Previous baseline (28/12 CPU experts, 1-row) | 28 / 12 | 4 distinct warm chats (256 tok) | **11.73–15.28 tok/s** agg | Median ITL 261 ms, 69.60 s completion |
| 1. Balanced split + true 2-row microbatching | 20 / 20 | 4 distinct warm chats (256 tok) | **25.40 tok/s** agg | Bit-identical SHA-256 parity vs 1-row control |
| 2. Hybrid GPU-resident `Q4_K` MoE (`Qwen4GpuMoe`) | 16 / 24 (10G+6C / 20G+4C) | 4 distinct warm chats (256 tok) | **31.95 tok/s** agg | Median ITL **124.9 ms**, **35.06 s** completion; M5 pressure 1 (1.73 GiB RSS), Linux 2.89 GiB RSS |
| 3. Single-chat baseline (16/24 hybrid, MTP off) | 16 / 24 | 1 chat (greedy, 64 tok) | **8.57 tok/s** | 116.7 ms/tok over Wi-Fi |
| 4. Native `Q4_0` MTP head + `PAIR.Q4_0` + `VT=2` verify | 16 / 24 | 1 chat (greedy, 64 tok) | **12.94–13.03 tok/s** (+52%) | 8.9 ms/draft, 88% draft-1 acceptance, **100% exact 64-token greedy parity** |
| 5. FP16 KV + 32K QSA sparse attention + `ygaraty launch` | 16 / 24 | 1 chat, 32K context | **11.54 tok/s** (short) / **10.05 tok/s** (3,579-tok needle) | Ready in 24.3 s; exact `'BLUE-FALCON-7429'` needle recall; M5 pressure 1 (1.74 GiB RSS), Linux 2.91 GiB RSS |
| 6. Wired `Q4_0` MTP + `--warmup` + 8K output in `ygaraty launch` | 16 / 24 | 1 chat, 32K context (96 tok) | **12.40 tok/s** (live API, `K=1`) | **1.38 s** first-prompt TTFT (warmed); 69.6% draft-1 acceptance; 64 MiB FP16 MTP KV; 2,048 default / 8,192 max output tokens |

Raw JSON run logs and the reproducible OpenAI API benchmark script are archived in `mess-ledger/public-qwen4-benchmarks-2026-12-06/`.

---

## Story of the Performance Run

### 1. Rebalancing the split and true 2-row microbatching (11.73 → 25.40 tok/s)

The [four-row trace](qwen4-four-row-decode.md) showed why the 28/12 split stalled around 15 tok/s: Linux owned 28 of the 40 layers (57.1 ms/row) while the M5 sat partially idle on 12 layers (33.6 ms/row). Packing all 4 rows at once eliminated pipeline overlap between the two machines and hurt aggregate throughput.

Two changes unlocked the first major jump:
- **Rebalancing layers** off Linux onto the faster M5 (first 20/20, then 16/24) equalized stage service times so both machines stay busy in parallel.
- **True 2-row decode microbatching** (`YGARATY_DECODE_BATCH_MAX=2`) across every GPU projection in `qwen4_gpu.mts` (`linear`, `attention`, `mixPrefill`, `sharedExpert`, `projectBatch`) with a dedicated `VT=2` matvec dispatch in `webgpu_kernels.mts`. Grouping 2 active chats per stage pass amortizes weight reads by nearly 2× while keeping 2 other chats in flight on the peer machine for full pipeline overlap.

On the 4-warm-chat benchmark at 20/20, aggregate decode jumped from **11.73 tok/s** (28/12 control) to **25.40 tok/s** with bit-identical SHA-256 output parity.

### 2. Hybrid GPU-resident `Q4_K` MoE (25.40 → 31.95 tok/s)

With dense projections batched, routed MoE execution on CPU became the primary bottleneck (~430 MiB of `Q4_K` routed expert weights per layer). Moving all 40 layers onto GPU exceeds the safe memory working set of both integrated GPUs, so we built a **hybrid GPU/CPU MoE executor** (`qwen4_gpu_moe.ts`):

- **Per-layer `Q4_K` GPU residency:** Each GPU-resident layer packs its 256 routed experts' `gate`/`up`/`down` weights into split 72 MiB storage half-buffers (staying well inside WebGPU/Vulkan/Metal max-binding limits) and executes routed experts directly in WGSL with zero CPU round-trip.
- **Hardware-calibrated layer caps:**
  - **Linux Radeon 680M (RADV):** caps at **10 GPU-resident MoE layers** (~4.3 GiB GTT). Attempting 20 layers (8.6 GiB) triggers `radv/amdgpu: Not enough memory for command submission`.
  - **Apple M5 (24 GiB unified):** caps at **20 GPU-resident MoE layers** (~8.6 GiB Metal). Exceeding 20 layers pushes past Metal's safe GPU working set and degrades/shifts outputs.
- **CPU fallback for remaining layers:** Layers beyond each device's GPU cap (`hasLayer(layer) === false`) continue using the packed CPU expert pool (AVX2 `libexpert-batch.so` on Linux, single-row `cpu-pool.dylib` on M5 arm64), plus `yg_map_handoff` short-poll Metal readback on all M5 maps.

Placing **16 layers on Linux (10 GPU + 6 CPU)** and **24 layers on M5 (20 GPU + 4 CPU)** put **30 of 40 MoE layers on GPU** while keeping host RSS low and memory pressure at 1 on macOS. Four-chat aggregate decode reached **31.95 tok/s** (median ITL **124.9 ms**, 256-token completion in **35.06 s**), beating the 30 tok/s target over Wi-Fi with coherent, distinct replies across all four chats.

### 3. Single-chat acceleration with native `Q4_0` MTP (8.57 → 13.03 tok/s)

Multi-chat batching lifts aggregate throughput, but a single interactive chat is still bound by serial per-token latency (~116.7 ms/tok = **8.57 tok/s** over Wi-Fi). Qwen4-35B-A3B includes a native Multi-Token Prediction (MTP) head (`blk.40`, `Q4_0` weights) inside the GGUF.

We implemented a native WebGPU MTP sidecar (`qwen4_mtp.ts`) with full speculative verify/rollback support:
- **Vectorized `Q4_0` WGSL decoder (`PAIR.Q4_0`):** Initially, `Q4_0` fell back to the scalar matmul path (`68.3 ms/draft`). Adding `PAIR.Q4_0` and `fastKind("Q4_0")` in `webgpu_kernels.mts` cut draft latency **7.7×** down to **8.7–8.9 ms/draft**.
- **2-token batched verification:** Verification runs the accepted token plus the drafted token together in a single `tokens = 2` (`VT=2`) forward pass (`verify()` / `commitVerify()`), costing barely more than a 1-token step.
- **Exact greedy rollback:** Added `snapshot()` / `restore()` to `Qwen4NgramLookup` (`qwen4_host.mts`) so rejected drafts cleanly rewind both KV/recurrent state and per-layer embedding n-gram history.

Over Wi-Fi on 16/24, single-chat greedy decode rose from **8.57 tok/s** to **12.94–13.03 tok/s** (**+52%**) with **88% draft-1 acceptance** and **100% exact 64-token greedy parity** against non-speculative decode.

### 4. FP16 KV cache, 32K QSA sparse attention, and one-command launch

At 2,048 tokens, float32 KV caches were small, but scaling to **32,768 tokens** in float32 would bloat KV memory and make dense attention O(N) bandwidth-bound. Two changes made 32K context practical on 24–28 GiB consumer hardware:
- **FP16 KV cache:** Halves KV memory footprint across all 10 full-attention layers. At 32K context, per-slot KV drops from 640 MiB to **320 MiB** total across both machines (128 MiB across 4 attention layers on Linux, 192 MiB across 6 attention layers on M5).
- **32K QSA sparse attention (`qwen4_qsa.mts`):** Maintains 4-token pooled key summaries and runs an O(N) GPU binary-search top-512 selector before sparse F16 attention once context grows past the dense threshold.
- **Ergonomic CLI (`ygaraty launch qwen4-35B-A3B`):** Added positional model argument support in `launch.py`, defaulting to 2 contributors, the **16/24** hybrid split, and **32,768** context (computing `model_identity(manifest)` before applying the context override so contributors match the local GGUF identity cleanly).

Live verification of `ygaraty launch qwen4-35B-A3B` on M5 + Linux over Wi-Fi:
- Cluster reached `READY` in **24.3 s** (`context=32768 | slots=1 | layers=[[0, 16], [16, 40]]`).
- Short prompt (38 tokens) decoded at **11.54 tok/s**.
- Long-context needle-in-a-haystack prompt (**3,579 tokens**) decoded at **10.05 tok/s** and recalled the exact needle `'BLUE-FALCON-7429'`.
- Steady-state memory remained comfortable on both hosts: M5 **1.74 GiB RSS** (macOS memory pressure level **1**), Linux **2.91 GiB RSS**.

---

## Reproducing the Benchmark

1. Launch the coordinator on the host machine (defaulting to 2 workers, 16/24 hybrid split, 32,768 context):
   ```bash
   ygaraty launch qwen4-35B-A3B --gguf /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf
   ```
2. Connect Linux as `--slot 0` and Apple M5 as `--slot 1` using the printed contributor invitation URL (`ygaraty contribute --runtime native ...`).
3. Run the benchmark script (archived in `mess-ledger/public-qwen4-benchmarks-2026-12-06/results/qwen4-hybrid-moe-mtp-32k/bench_qwen4.py`) against the OpenAI-compatible API:
   ```bash
   python3 bench_qwen4.py \
     --base-url http://<host>:<port>/v1 \
     --api-key <owner-key> \
     --mode all
   ```

## Hardware Bandwidth Assumptions & Placement Physics

Single-chat decode on **Qwen4-35B-A3B (`Q4_K_M`)** activates ~3B parameters per token (~**2.1–2.4 GB** of weight reads per token across dense layers, 8 active routed experts, shared expert, and LM head; the 11.5 GB PLE n-gram table reads only one row per token from disk/cache). Decode speed is therefore governed primarily by **memory bus bandwidth** and **GPU weight residency**:

| Hardware / Configuration | Memory Bus | Theoretical Peak | Sustained LLM Bandwidth | Expected Single-Chat Regime |
| --- | --- | --- | --- | --- |
| **Linux (Ryzen 9 PRO 6950H / Radeon 680M, 28 GiB)** | 128-bit dual-channel DDR5-4800 | **76.8 GB/s** | ~55–65 GB/s *(42.5 GB/s measured 1-thread `memcpy`)* | ~20–25 tok/s if 100% resident (bottlenecks 28/12 split) |
| **Apple M5 (24 GiB unified)** | 128-bit LPDDR5X-9600 | **153 GB/s** | ~120–135 GB/s (~2× Linux) | Cannot fit all 40 layers (~21 GB non-PLE) in Metal alone without swapping/offloading |
| **Our Wi-Fi split (Linux 16L + M5 24L)** | ~60 GB/s + ~135 GB/s over Wi-Fi | — | Balanced 16/24 stage times | **12.4–13.0 tok/s** single-chat (MTP), **31.95 tok/s** 4-chat aggregate |
| **Apple M5 Pro (48–64 GiB)** | 256-bit LPDDR5X | **~307 GB/s** | ~250 GB/s | ~60–90 tok/s (100% single-machine Metal residency) |
| **Apple M5 Max (128 GiB)** | 512-bit LPDDR5X | **~614 GB/s** | ~500+ GB/s (~8–9× Linux) | **~130–180+ tok/s** (native Metal / MLX / llama.cpp) |

Key takeaways encoded into our defaults:
- **Why 16/24 beats 28/12:** Shifting 12 layers off the ~60 GB/s Linux DDR5 bus onto the ~135 GB/s Apple M5 bus equalizes per-stage latency and puts 30 of 40 MoE layers on GPU (10 on RADV + 20 on Metal).
- **Why RAM capacity alone isn't the 130 tok/s factor:** Crossing **36–48 GB** eliminates the Wi-Fi split and CPU expert layers (unlocking ~45–55 tok/s on base M5 bandwidth), while **130+ tok/s** requires the **512-bit / ~600 GB/s** bus on M5 Max plus native Metal fused kernels.

## Limits and Next Steps

- Multi-slot 32K serving (`--slots 4`) is bounded primarily by available unified memory for 4×320 MiB FP16 KV + recurrent states (~1.3 GiB additional across both hosts).
- Single-chat decode over Wi-Fi can be pushed further by wiring FP16 activation transport (halving Wi-Fi payload per verify batch) and tuning `--mtp-drafts 2` (`K=2`).
