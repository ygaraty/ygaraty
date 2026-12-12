# Qwen3.5-9B tensor prefill on M5

The 1,058-token archive reached its first token in **19.93 s**, down from **32.24 s** with four-row Tape. The same llama.cpp Metal replay took **1.89 s**. All three produced identical 16-token greedy continuations for both prompts.

| Input | Runtime | TTFT (s) | Prompt tok/s | Decode tok/s |
|---|---|---:|---:|---:|
| 33 tokens | Four-row Tape | 1.110 | 29.85 | 21.57 |
| 33 tokens | Tensor Tape | 0.964 | 34.60 | 21.76 |
| 33 tokens | llama.cpp | 0.177 | 186.46 | 23.08 |
| 1,058 tokens | Four-row Tape | 32.244 | 32.81 | 19.29 |
| 1,058 tokens | Tensor Tape | 19.934 | 53.08 | 19.42 |
| 1,058 tokens | llama.cpp | 1.893 | 558.81 | 23.23 |

## Execution

One native worker ran the unfused 32-layer Q4_K_M Tape on one 24 GiB Apple M5. Each full 32-position prefill tile schedules 107 Q4_K matrix projections through Metal tensor matmul. Each threadgroup covers 32 tokens and 32 output channels, unpacks weights into half precision, and accumulates in FP32. The compiler preserves output strides. Other formats, residual projections and ordered recurrent updates retain their existing kernels. Short tails use four-position and scalar programs. The final prompt position and subsequent decode steps use the existing single-position program. The [isolated gate experiment](qwen35-9b-tensor-gate-metal.md) measured one projection at 512 positions. Full-model prefill also includes the rest of each layer.

Native auto-resolution selects tensor prefill for the single-stage 9B Tape recipe on the tested Apple M5 chip with macOS 26 or newer. The direct compiler accepts `compile_qwen35_direct_stage(model, 0, 32, target="metal", fuse_projections=False, tensor_prefill=True)`. Omit `tensor_prefill` for the four-row baseline.

## Measurement and correctness

We replayed the same [primes and archive prompts](qwen35-9b-tiled-projection-metal.md) with 2,048 context positions, greedy decoding and MTP off. The reference used llama.cpp Metal at revision `7a7142b` with up to 512 input tokens per batch. For each prompt and runtime, we discarded one warm-up and took the median of two measured trials, reversing the Tape order between trials. TTFT starts after loading weights and includes runtime first-use work. Prompt throughput is input length divided by TTFT for each trial. Decode measures the remaining 15 generated tokens. These are native worker timings. The complete first series was excluded after host sleep interrupted timing. Both series are preserved in the [raw evidence](evidence/correctness/qwen35-9b-tensor-prefill-m5.json).

All generated token IDs matched on every replay. The maximum absolute final-prompt logit differences between tensor and four-row Tape were 0.01355 for primes and 0.02472 for the archive. The short-prompt tensor TTFT ranged from 0.866 to 1.062 s and the long-prompt result from 19.787 to 20.080 s.

A separate named launch and native contributor automatically built the tensor image and streamed 16 reply tokens. Its chat template used 1,047 input tokens. First streamed text arrived at 17.97 s. The session was shut down after verification.
