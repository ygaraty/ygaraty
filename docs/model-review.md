# Model Review: Single-Worker Native Metal Tape (`0.8B`, `s5-nano`, `9B`, `27B`, `qwen3-coder-30b`)

This audit and benchmark report evaluates Ygaraty's dense/hybrid Qwen3.5 family (`qwen3.5-0.8b`, `s5-nano`, `qwen3.5-9b`, and `qwen3.8-27b`) and sparse MoE coding family (`qwen3-coder-30b` / `Qwen3-Coder-30B-A3B-Instruct`) through our unified `ShapeTape` → `StageImageV2` → `kernel_registry` native Metal/Vulkan Tape pipeline ([`ygaraty/models/qwen/qwen35_tape.py`](../ygaraty/models/qwen/qwen35_tape.py), [`ygaraty/models/qwen/qwen3moe_tape.py`](../ygaraty/models/qwen/qwen3moe_tape.py), [`ygaraty/compiler/qwen35_prefill.py`](../ygaraty/compiler/qwen35_prefill.py), and [`ygaraty/compiler/model_audit.py`](../ygaraty/compiler/model_audit.py)).

For near-full 32,768-position single-worker retrieval and logit parity on `0.8B`, `s5-nano`, and `9B`, see [`research/qwen35-32k-metal.md`](../research/qwen35-32k-metal.md).

## Measured Single-Worker Apple M5 (24 GiB) Results vs `llama.cpp` (`7a7142b`)

All four models were benchmarked head-to-head on the same 24 GiB Apple M5 (`macOS 27.0.1`, Metal 4 MPP, `Q4_K_M`, `context = 2,048`, greedy decoding, 1 warmup + median of 2 trials, 16 generated tokens):

### Short Prompt (`primes`, 33 tokens)

| Model | Ygaraty TTFT | `llama.cpp` TTFT | Ygaraty Prompt tok/s | `llama.cpp` Prompt tok/s | Ygaraty Decode tok/s | `llama.cpp` Decode tok/s | Greedy Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`qwen3.5-0.8b`** | **0.028 s** | 0.024 s | **1,188.0** | 1,368.7 | **165.93** (168.07 best) | 168.82 (**98.3%**) | **16 / 16** |
| **`s5-nano`** | **0.096 s** | 0.096 s | **342.8** | 343.3 (**99.9%**) | **41.47** | 41.86 (**99.1%**) | **16 / 16** |
| **`qwen3.5-9b`** | **0.149 s** | 0.178 s | **222.0** | 185.2 (**1.20× faster**) | **21.99** (22.08 best) | 23.24 (**94.6%**) | **16 / 16** |
| **`qwen3.8-27b`** | **0.421 s** | 0.540 s | **78.3** | 61.1 (**1.28× faster**) | **7.78** (16) / **8.83** (48)\*\* | 7.69 (**1.15× faster**) | **16 / 16 & 48 / 48** |

### 1K-Token Prompt (`archive`, 1,058 tokens)

| Model | Ygaraty TTFT | `llama.cpp` TTFT | Ygaraty Prompt tok/s | `llama.cpp` Prompt tok/s | Ygaraty Decode tok/s | `llama.cpp` Decode tok/s | Greedy Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`qwen3.5-0.8b`** | **0.247 s** (20.4× over 5.04 s) | 0.223 s | **4,276.6** (4,301 best) | 4,747.4 (**90.1%**) | **163.28** | 168.24 (**97.1%**) | **16 / 16** |
| **`s5-nano`** | **1.340 s** (21.8× over 29.23 s) | 1.041 s | **789.7** | 1,016.3 (**77.7%**) | **40.78** | 41.52 (**98.2%**) | **16 / 16** |
| **`qwen3.5-9b`** | **2.007 s** (16.1× over 32.24 s) | 1.904 s | **527.3** | 555.7 (**94.9%**) | **21.89** | 23.10 (**94.8%**) | **16 / 16** |
| **`qwen3.8-27b`** | **7.665 s** | 12.983 s (7.049 s warm) | **138.0** | 84.7 (**1.63× faster med**) | **8.99** (16) / **7.83** (48)\*\* | 7.61 (**1.18× faster**) | **15 / 16**\* (**48 / 48** vs 1-tok) |

\*\*On `qwen3.8-27b`, norm-folded decode (`404` dispatches/token) reaches `6.84 tok/s` solo, and adding the resident C `Qwen3.5-0.8B` drafter with 5-token shared-weight verification + `<0.8 ms` GPU recurrent checkpoint rollback reaches **`7.78–8.99 tok/s`** (`2.50–2.94` accepted tokens/pass) with `48/48` bit-exact greedy parity against 1-token decode.

\*On `qwen3.8-27b` (`archive`), token 0 chooses `"\n\n"` (`271`) vs `"\n"` (`198`) on a near-tied newline boundary, and all remaining 15 tokens (`1..15`) match `llama.cpp` 15/15 identically. On 24 GiB M5 (`recommendedMaxWorkingSetSize = 17.76 GiB`), Ygaraty's pre-aliased `StageImageV2` arena holds `qwen3.8-27b` at a fixed **15.86 GiB** GPU footprint at `context = 2,048` (and fits up to `context = 16,384` within 24 GiB), avoiding the unified-memory paging spikes observed in `llama.cpp` on 1K+ prefills.

## Bandwidth Ceilings & ShapeTape Fusion Audit (`context = 16,384`, `Q4_K_M`)

| Model | Layers | Active Weights / Token | KV / Slot (16K) | Dispatches / Token (Unfused → Fused) | Arena Reuse | M5 24 GB Ceiling (155 GB/s) | AMD 680M 16 GB Fit / Ceiling |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen3.5-0.8b`** | 24 (18 DeltaNet, 6 Full) | 290.5 MiB | 133.3 MiB | 310 → **208** (**-32.9%**) | 4.06× | **212.4 tok/s** | Fits (**142.8 tok/s**) |
| **`s5-nano`** | 32 (24 DeltaNet, 8 Full) | 2,103.9 MiB | 338.2 MiB | 412 → **276** (**-33.0%**) | 8.64× | **53.0 tok/s** | Fits (**31.0 tok/s**) |
| **`qwen3.5-9b`** | 32 (24 DeltaNet, 8 Full) | 4,598.3 MiB | 338.2 MiB | 412 → **276** (**-33.0%**) | 10.35× | **27.1 tok/s** | Fits (**15.3 tok/s**) |
| **`qwen3.8-27b`** | 64 (48 DeltaNet, 16 Full) | 15,083.8 MiB | 725.6 MiB | 820 → **548** (**-33.2%**) | 24.74× | **9.0 tok/s** | 2-worker split (AMD + M5) |

*(Note: Qwen4-35B-A3B reaches 38.6–44.9 tok/s on M5 because it is a sparse MoE reading ~3B active `IQ2_S` params/token ≈ 1.3 GB/token. Dense `9B` and `27B` at `Q4_K_M` stream ~4.6 GiB and ~15.1 GiB per token respectively, achieving >80% of theoretical M5 DRAM bandwidth efficiency during decode.)*

## Native Metal Tape Architecture & Optimizations (P1–P9)

1. **Cooperative Metal 4 `matmul2d` Tensor Prefill (`32`, `64`, `128`, `256`, `512` tiles):**
   - Vectorized `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0` subblock dequantization into `12 KB` threadgroup memory (2 threadgroups/core occupancy) driving `64×64×32` (`q35_tensor64_*`) and 2-barrier `128×64×32` (`q35_tensor128_*`, **11.49 TFLOPS** on M5) cooperative SIMD-group `matmul2d` engines with direct hardware `acc.load(dest)` residual accumulation.
   - Pre-cast FP16 activation inputs (`q35_rms_norm_f16`, `q35_silu_mul_f16`, and optional FP16 outputs on `q35_delta_batch` / `q35_attention_merge_batch`) eliminate redundant activation casts across projection tiles.
2. **Batched State & Attention Prefill + Zero-Barrier Tiled Decode Attention:**
   - 2D batched GGUF embedding (`embed_q4k`, `embed_q6k`), shift-register `q35_conv`, register-resident `q35_delta_batch` (`float s_col[128]` keeping the 128×128 DeltaNet state matrix in registers across the entire tile instead of writing back to DRAM per token), and 4-query KV-reusing `q35_attention_tile_batch` + `q35_attention_merge_batch` (chunked to 64 rows to stay SLC-resident).
   - Zero-barrier SIMD tiled decode attention (`q35_attention_tile` + `q35_attention_merge`) enabled for all `context >= 512`, eliminating 1K+ decode slowdown.
3. **Dynamic `seq_len`-Padded Single-Tile Tail & Final-Row `prefillHead`:**
   - Prompts and tails choose the smallest padded tensor tile (`32..512`) with `seq_len` state write guards so short prompts (e.g. 33 tokens → one 64-token tile) execute zero 1-token scalar passes, and `prefillHead` evaluates `output_norm` + `output.weight` (`248,320` vocab rows) only once on the final prompt token (`seq_len - 1`).
4. **Decoupled Fused Decode + GPU Greedy Argmax + Metal Residency:**
   - Stage Image v2 co-packages fused 1-token decode kernels (`q4k_delta_fused`, `q4k_gate_up_swiglu`, `q{4,5,6}k_down_res`, auto-enabled on 1024-aligned `hidden >= 4096` models `9B` and `27B` with 4-superblock DRAM memory-level parallelism) alongside unfused tensor prefill tiles (`_expand_fused_body`).
   - In-command-buffer GPU `argmax_vocab` (`argmaxBinding`) eliminates the ~1 MiB `logits` readback on greedy decode, while macOS 15+ `MTLResidencySet`, persistent `MTLBinaryArchive` pipeline caching, and unified-memory direct readback remove first-token page-wiring and staging-copy overhead.

## Sparse MoE Coding Model: `qwen3-coder-30b` (`Qwen3-Coder-30B-A3B-Instruct`, `Q4_K_M`)

`Qwen3-Coder-30B-A3B-Instruct` (`30.5B` total parameters, `~3.3B` active per token across 48 layers, 32 Q / 4 KV GQA heads at `head_dim = 128`, 128 routed experts with renormalized Top-8 SwiGLU at `expert_ffn = 768`, `151,936` vocabulary) runs through [`ygaraty/models/qwen/qwen3moe_tape.py`](../ygaraty/models/qwen/qwen3moe_tape.py), [`ygaraty/compiler/metal_kernels/qwen3moe_decode.metal`](../ygaraty/compiler/metal_kernels/qwen3moe_decode.metal), and [`ygaraty/compiler/metal_kernels/q3moe_tensor_prefill.metal`](../ygaraty/compiler/metal_kernels/q3moe_tensor_prefill.metal) (`436` dispatches/token in `StageImageV2`: fused norm+QKV, `q3moe_qk`, chunked `q3moe_attention_{tile,merge}`, 16-WG 2-row/SIMD `q3moe_norm_router` + `q3moe_topk_softmax`, 4-stream interleaved `q3moe_fgu_{q4k,q5k,q6k}`, all-32-lane branchless `q3moe_down_res_{q4k,q5k,q6k}`, and expert-grouped `32..256`-token Metal 4 `matmul2d` tensor prefill via `q3moe_build_expert_map` + `q3moe_{fgu,down}_tensor_{q4k,q5k,q6k}`).

Benchmarked head-to-head on the same 24 GiB Apple M5 (`unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`, `Q4_K_M`, `17.28 GiB` weights, `context = 2,048`, 32 generated tokens, 1 warmup + median of 2 trials):

| Prompt | Tokens | Ygaraty Cold TTFT | Ygaraty Warm TTFT | `llama.cpp` Warm TTFT\* | Ygaraty Prompt tok/s | `llama.cpp` Prompt tok/s\* | Ygaraty Decode tok/s | `llama.cpp` Decode tok/s\* | Greedy Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`primes`** | 29 | **0.199 s** | **0.173 s** | 0.210 s (**1.21× faster**) | **167.2** (167.3 best) | 138.0 (**1.21× faster**) | **47.79** (48.40 best) | 52.32 (**91.3% / 92.5%**) | **32 / 32** |
| **`coding`** | 32 | **0.195 s** | **0.182 s** (0.180 s best) | 0.147 s | **175.5** (177.4 best) | 217.7 (**80.6%**) | **47.43** (47.94 best) | 55.76 (**85.1% / 86.0%**) | **32 / 32** |
| **`archive`** | 989 | **2.356 s** | **2.304 s** (2.303 s best) | 2.282 s | **429.2** (429.4 best)\*\*\* | 433.4 (**99.0%**) | **43.70** (43.73 best) | 51.73 (**84.5%**) | **26 / 32**\*\* |

\*Out of the box on a 24 GiB Apple M5 (`recommendedMaxWorkingSetSize = 17.76 GiB`) with normal desktop apps open, default `llama.cpp` (`7a7142b`) **aborts on token 1 with `kIOGPUCommandBufferCallbackErrorOutOfMemory`** (`18,031 MiB` wired), and passing `GGML_METAL_NO_RESIDENCY=1` alone causes `1.75 GB/s` SSD `mmap` page-eviction thrashing (`< 0.5 tok/s`). Obtaining the in-RAM `llama.cpp` baseline above required a custom `LLAMA_LOAD_MODE_MLOCK` + `GGML_METAL_NO_RESIDENCY=1` + `n_batch = 64` harness, which still incurs a **42.79 s** first-token IOMMU warmup stall. Ygaraty runs **out of the box with zero flags** (`17.51 GiB` total arena, **0.195–0.199 s** cold first-token TTFT) because [`packed_metal.m`](../ygaraty/backends/native/agent/packed_metal.m) automatically detects near-ceiling allocations (`> 92%` of `recommendedMaxWorkingSetSize`), pre-wires `75%` uniformly in `MTLResidencySet`, `mlock`s the remaining `25%` in physical DRAM, and splits execution across 4 back-to-back command buffers.

\*\*On `archive` (989 prompt tokens), tokens `0..25` match `llama.cpp` 26/26 word-for-word (`"Based on the shipping records showing that all 64 shipments were inspected and returned to the warehouse on schedule, here are five steps "`), and at token 26 a near-tied logit boundary chooses `"warehouse staff should take next:\n\n"` vs `"the warehouse staff should take next"`.

\*\*\*With `projection_tile = 512` (adding `+115 MiB` scratch arena, best suited for `>= 32 GiB` hosts), 989-token `archive` prefill reaches **`2.099 s` (`471.4 tok/s`, `1.09×` faster than `llama.cpp`)**; the default `projection_tile = 256` keeps the full `StageImageV2` footprint at `17.506 GiB` so 24 GiB Apple Silicon laptops sustain both **`429.4 tok/s`** 1K prefill (`99.0%` of `llama.cpp`) and **`47.4–48.4 tok/s`** decode without unified-memory paging.
