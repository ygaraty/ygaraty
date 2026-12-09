# Model Review: Single-Worker Optimization Audit (`0.8B`, `s5-nano`, `9B`)

This audit evaluates Ygaraty's small-to-mid single-worker models (`qwen3.5-0.8b`, `s5-nano`, and `qwen3.5-9b`) through our unified `ShapeTape` → `StageImageV2` → `kernel_registry` pipeline ([`ygaraty/models/qwen/qwen35_tape.py`](../ygaraty/models/qwen/qwen35_tape.py) + [`ygaraty/compiler/model_audit.py`](../ygaraty/compiler/model_audit.py)) and identifies what is needed to match or exceed our **44.9 tok/s** Qwen4-35B-A3B Native Metal efficiency.

## Bandwidth Ceilings & ShapeTape Fusion Impact (`context = 16,384`, `Q4_K_M`)

| Model | Layers | Active Weights / Token | KV / Slot (16K) | Dispatches / Token (Unfused → Fused) | Arena Reuse | M5 24 GB Ceiling (155 GB/s) | AMD 680M Ceiling (85 GB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen3.5-0.8b`** | 24 (18 DeltaNet, 6 Full) | 290.5 MiB | 133.3 MiB | 304 → **202** (**-33.6%**) | 4.06× | **212.4 tok/s** | **142.8 tok/s** |
| **`s5-nano`** | 32 (24 DeltaNet, 8 Full) | 2,103.9 MiB | 338.2 MiB | 404 → **268** (**-33.7%**) | 8.64× | **53.0 tok/s** | **31.0 tok/s** |
| **`qwen3.5-9b`** | 32 (24 DeltaNet, 8 Full) | 4,598.3 MiB | 338.2 MiB | 404 → **268** (**-33.7%**) | 10.35× | **27.1 tok/s** (`Q4_K_M`) | **15.3 tok/s** (`Q4_K_M`) |

*(Note: Qwen4-35B-A3B hits 38.6–44.9 tok/s on M5 because it is a sparse MoE reading only ~3B active `IQ2_S` params/token ≈ ~1.3 GB/token. Dense `9B` at `Q4_K_M` reads ~4.6 GB/token, so exceeding 40+ tok/s on `9B` requires `IQ2_S`/`IQ3_XXS` quantization or speculative decoding.)*

## Concrete Bottlenecks Found in the Current Stack

### 1. `qwen3.5-0.8b` (Target: **150–210 tok/s** on M5, **100–140 tok/s** on AMD)
- **Missing from native Metal/Vulkan:** `packed_stage.supports()` rejects `hidden=1024` and `layers=24`, forcing `0.8B` onto browser WebGPU.
- **Dispatch-overhead dominated:** At 290 MiB/token, GPU memory reads take only ~1.9 ms on M5; 304 separate dispatches would waste >2.5 ms in encoder overhead. Fusing `fused_qkv_gate_ab` + `fused_gate_up_swiglu` + `down_residual_add` in one single-command-buffer `MTLCommandBuffer` / `VkCommandBuffer` cuts dispatches by **33.6%** (304 → 202) and removes redundant `x` reads.

### 2. `s5-nano` (Target: **50+ tok/s** on M5, **30+ tok/s** on AMD)
- **Unfused DeltaNet projections:** `packed_metal.py` fuses `s5_q4_gate_up` and `s5_down_q{4,6}_k`, but DeltaNet's `attn_qkv`, `attn_gate`, `ssm_alpha`, and `ssm_beta` still launch as 4 separate dispatches reading `x` 4× per layer across 24 layers (72 extra dispatches/token).
- **Wasted write in `decode_s5_gate_up.metal`:** Line 35 writes `gate_out[row] = gu.x;` even though only the SwiGLU `hidden[row]` is consumed by `down`.
- **Vulkan gap:** `qwen9b_spirv.json.gz` lacks specialized `Q4_K`/`Q6_K` SIMD subgroup GEMV kernels for `s5-nano`.
- **No direct-GGUF path or in-stage sampling:** Still requires a prepared bundle instead of loading raw GGUF/HF directly.

### 3. `qwen3.5-9b` (Target: **27+ tok/s** `Q4_K_M`, **40–45 tok/s** `IQ2_S`/`IQ3_XXS` on M5)
- **512-token context cap in `packed_stage.py:69`:** Hardcoded `max_positions > (16384 if s5 else 512)` blocks long-context native Metal/Vulkan runs on 9B.
- **Quantization lock-in:** `packed_stage.py` only accepts `Q4_0` for 9B, rejecting standard HF `Q4_K_M`, `IQ3_XXS`, and `IQ2_S` GGUFs (where our existing `qwen4_metal_stage.metal` / `qwen4_vulkan_stage.comp` IQ kernels would cut per-token bytes read from 4.6 GB down to ~2.2–2.8 GB — unlocking **40+ tok/s** on M5!).
- **No speculative decoding:** Pairing `qwen3.5-9b` with `qwen3.5-0.8b` (212 tok/s!) as a speculative drafter can multiply effective 9B single-worker speed by **1.8–2.5×** (**50–70 tok/s** on M5).

## Next Optimization Steps on `model_review`
1. **Direct-GGUF native Metal/Vulkan runner for `qwen35` (`0.8B`, `s5-nano`, `9B`):** Drive the new `build_qwen35_tape()` → `lower_tape_to_stage_ir()` → `link_stage_image()` pipeline directly in `agent.c` (no prepared bundles, no 512-token cap, full `Q4_K`/`Q6_K`/`IQ2_S`/`IQ3_XXS` support).
2. **Fused `Q4_K` DeltaNet kernel (`fused_qkv_gate_ab`) & drop dead `gate_out` write:** Eliminates 72 dispatches/token on `s5-nano` and `9B` (54 on `0.8B`).
3. **`0.8B` → `9B` speculative drafting:** Reuse our existing verify/commit protocol to draft with `qwen3.5-0.8b` and verify with `qwen3.5-9b` on one M5.
