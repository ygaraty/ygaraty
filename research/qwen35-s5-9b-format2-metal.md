# S5-nano and Qwen3.5-9B Tape decode on Apple M5

Unfused Tape delivered the higher median decode rate on both models and both prompts. All 24 timed generations matched llama.cpp Metal token for token.

| Model (Q4_K_M) | Raw prompt | Fused tok/s | Unfused tok/s | Unfused gain |
| --- | --- | ---: | ---: | ---: |
| S5-nano | The first five prime numbers are | 34.07 | 41.30 | 21.2% |
| S5-nano | The capital of France is | 34.05 | 41.40 | 21.6% |
| Qwen3.5-9B | The first five prime numbers are | 19.83 | 22.79 | 14.9% |
| Qwen3.5-9B | The capital of France is | 19.92 | 22.81 | 14.5% |

## What was measured

One native Metal contributor on a 24 GiB Apple M5 ran all 32 text layers, one conversation, context 128, greedy sampling, and 16 output tokens. llama.cpp build `7a7142b` tokenized each raw prompt and ran the same GGUF with GPU offload. Tape took the exact same input IDs. Each table entry is the median of three interleaved runs. The timer covered the 15 autoregressive steps after the first token, including projection, sampling and token readback. Loading, prefill and HTTP delivery were outside the interval.

S5-nano's GGUF declares one additional NextN prediction block. The ordinary text executor now respects that metadata. Fusion combined gate/up in all 32 feed-forward blocks, plus the four input projections in 12 of 24 DeltaNet blocks. The remaining 12 used separate projections for their Q6_K QKV weights. The fused and unfused images contained 312 and 412 commands per token.

Qwen3.5-9B uses a Q4_K token embedding and a separate Q6_K output projection. The new Q4_K embedding kernel unpacks the requested token row on Metal. Fusion covered all 32 feed-forward blocks and all 24 DeltaNet blocks. The images contained 276 and 412 commands per token.

## Numerical checks

All 24 full-vocabulary comparisons at output positions 1, 8 and 16 agreed on the top token. Across both prompts and variants, S5-nano had a maximum logit RMS difference of 0.03120 and minimum cosine similarity of 0.999975 (rounded). For 9B the corresponding values were 0.01803 and 0.999980. Later-position checks fed identical reference prefixes to both implementations. The raw record includes per-position errors, token IDs, trial order, timing samples, checkpoint SHA-256 values and the compiler/executor source fingerprint. [Benchmark data](evidence/correctness/qwen35-s5-9b-format2-m5.json)

Both checkpoints can be replayed using the format-2 image compiler and the native contributor's `--replay` entry point. Set `context=128` and compile layers `[0, 32)` once per fusion setting. Use the prompt IDs from the benchmark data. [Replay instructions](qwen35-08b-format2-metal.md#replaying-a-checkpoint)

Separate authenticated loopback sessions on M5 exercised `ygaraty launch` and `ygaraty contribute --runtime c` with an explicitly compiled format-2 image. Both chat completions answered “What is 2 + 2?” with 4.
