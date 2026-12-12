# Qwen3.5-9B projection batching on Apple M5

One native Metal worker ran the unfused Q4_K_M full model at 2,048 context positions. The two prompts are the 33-token primes question and the 1,058-token shipping archive from the [four-model comparison](four-model-m5-native-llama.md).

The batched archive reached its first token in **31.91 s**, down from **49.50 s** serial. Of the 17.59 s saved, 7.44 s came from skipping intermediate output projections and sampling, and another 10.15 s from batching. llama.cpp took **1.90 s** on the same IDs.

The [tiled weight-reuse follow-up](qwen35-9b-tiled-projection-metal.md) tests 4, 16, 32 and 64 prompt positions against this four-row path.

## Timings and correctness

| Prompt (input tokens) | Executor | TTFT (s) | Prompt tok/s | Decode tok/s |
| --- | --- | ---: | ---: | ---: |
| primes (33) | serial | 1.48 | 22.3 | 22.79 |
| primes (33) | skip | 1.25 | 26.4 | 22.82 |
| primes (33) | four | 0.96 | 34.3 | 22.93 |
| primes (33) | llama.cpp | 0.18 | 186.2 | 23.83 |
| archive (1,058) | serial | 49.50 | 21.4 | 20.05 |
| archive (1,058) | skip | 42.06 | 25.2 | 20.12 |
| archive (1,058) | four | 31.91 | 33.2 | 20.22 |
| archive (1,058) | llama.cpp | 1.90 | 556.5 | 23.68 |

Serial uses the saved pre-change Tape image. Skip runs the scalar body for intermediate prompt tokens, omitting final normalization, vocabulary projection and sampling until the last token. Four adds four-position projection dispatches, including attention output and feed-forward down projections with residual addition. Recurrence updates remain ordered. A tail shorter than four uses the scalar body. The compiler selects this path for unfused full-stage 9B Metal images. Generated tokens use the one-position decode program.

All three schedules produced byte-identical final-prompt FP32 logits on each prompt. All 16 greedy output IDs matched the fresh llama.cpp Metal reference on every trial. The measurement record contains the input and output IDs, individual timings, source fingerprints and weights. [Raw evidence](evidence/correctness/qwen35-9b-batched-prefill-m5.json)

## Where serial prefill spends GPU time

| Zero-based prompt position | FFN gate/up (ms) | Attention and recurrent inputs (ms) | Residual projections (ms) | Vocabulary (ms) | Attention kernel (ms) | All dispatches (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 14.20 | 7.83 | 12.02 | 6.24 | 0.11 | 42.21 |
| 512 | 14.46 | 8.17 | 11.86 | 6.25 | 2.96 | 45.41 |
| 1024 | 14.28 | 7.85 | 11.95 | 6.51 | 5.98 | 48.34 |

A separate diagnostic replay split the serial program into individual Metal command buffers at these three positions and summed GPUStartTime to GPUEndTime by kernel group. The trace measures GPU execution with additional submission boundaries; it excludes CPU sampling and host waits. Performance trials used the normal worker. At position 512, projections accounted for 89.7% of the measured GPU time. Attention grew with the prefix length, reaching 5.98 ms at position 1,024.

## Reproduction

Use the [32K report’s image-compile and replay instructions](qwen35-32k-metal.md#reproduction) with context 2048, layers 0–31, unfused projections and the prompt IDs from this report’s evidence. Each replay generates 16 tokens, MTP off. Remove `prefillFour` from a copy of the image for the skip-only control. The original serial reference used the pre-change scalar image. Both checkpoints and timing boundaries match the earlier matrix.

Each executor ran one warm-up and two measured repeats on a 24 GiB M5, one process at a time. Tape alternated schedule order across rounds, with a fresh process and empty context per request. Its clock starts after loading weights and includes first-use kernel work. The llama.cpp reference (7a7142b, Metal offload, up to 512 input tokens per batch) used a fresh context for each trial of the two prompts. The table gives medians. Prompt throughput is input length divided by TTFT; decode throughput is the 15 steps after the first token divided by their elapsed time.

A separate named launch with one native contributor covered all 32 layers and generated 16 reply tokens on the primes question. The default chat template encoded 22 input tokens and first streamed text arrived at 1.10 s. This endpoint check is separate from the matched 33-token replay.
