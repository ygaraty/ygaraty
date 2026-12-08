# Qwen4 opening-turn TTFT with 32-row prefill

Median send-to-first-visible-text for the 1,024-token document fell from **27.82 s to 22.48 s** (19.2% lower). The earlier baseline was 27.54 s. Final streamed opening trials were 22.25 s, 23.21 s, 22.48 s.

| Matched configuration | Opening TTFT (s) | Greeting TTFT (s) | Warm follow-up TTFT (s) |
| --- | ---: | ---: | ---: |
| 16-row baseline | 27.82 | 1.12 | 0.98 |
| 32 rows | 22.93 | 1.10 | 0.89 |
| 32 rows, aligned tails | 22.48 | 0.95 | 0.75 |

Each value is the median of three requests on one warm service per configuration. We compared each complete generated ID sequence, streamed text and resumed-token count to the saved 16-row baseline. All matched, including the stop tokens. The document had 1,060 templated input tokens. The follow-up resumed 1,062 of its 1,084 input tokens.

## Where the time went

The original 27.54-second run's separate coordinator diagnostic reported 22.36 seconds on Linux and 20.26 on M5, overlapping. Linux spent another 3.83 seconds inside coordinator calls outside worker execution and 1.44 seconds between calls. These intervals include HTTPS handling, data transfer, polling and scheduling.

For this run, Linux drained the GPU queue before and after each named phase in three diagnostic batches beginning at positions 256, 512 and 768. These samples are from the separate opening diagnostic. The three timed openings used no inserted fences. Mean synchronized milliseconds per prompt token:

| Linux phase | Width 16 | Final width 32 |
| --- | ---: | ---: |
| Stream mixers | 7.82 | 6.30 |
| Grouped CPU experts | 5.11 | 4.65 |
| Recurrent layers | 3.64 | 3.34 |
| Full attention | 0.93 | 0.87 |
| Shared expert | 0.71 | 0.54 |
| N-gram embedding update | 0.66 | 0.65 |

The mixer ran twice per layer and was the largest sampled phase. Wider prefill keeps residual rows contiguous, normalizes them together, and updates all rows in a single residual dispatch per sublayer. Linux can read the stage boundary directly. The new helper supports 32 routed rows per CPU graph; older libraries split the work into supported widths. With a wide activation packet the M5 executes causal multi-row kernels instead of repeatedly running the scalar layer stack. The final candidate also uses four-row-aligned tiles for short tails and checks finite boundary values with a vectorized scan. These are combined changes; the full improvement cannot be attributed to the mixer alone. A separate experimental up projection failed a local exact-output check and was excluded.

| Configuration | Linux prompt execution (s) | M5 prompt execution (s) | Coordinator profile TTFT (s) |
| --- | ---: | ---: | ---: |
| 16-row baseline | 22.48 | 20.60 | 28.40 |
| 32 rows | 19.30 | 8.20 | 24.49 |
| 32 rows, aligned tails | 19.15 | 8.05 | 22.38 |

Worker times overlap. Fences in the three sampled batches perturb this diagnostic. Use streamed trials for user-facing latency.

## Peak memory

| Configuration | Linux RSS (GiB) | M5 RSS (GiB) | Linux tracked GPU (GiB) | M5 tracked GPU (GiB) |
| --- | ---: | ---: | ---: | ---: |
| 16-row baseline | 12.33 | 4.63 | 1.71 | 1.23 |
| 32 rows | 12.39 | 4.64 | 1.71 | 1.24 |
| 32 rows, aligned tails | 12.44 | 4.58 | 1.71 | 1.24 |

RSS is the contributor process-tree maximum sampled roughly every 200 ms during the timed trials. GPU counters are high-water marks since worker startup. RSS and GPU counters may overlap.

## Reproduction

Same Qwen4 Q4_K_M weights, 2,048 context, greedy decoding, MTP off, Radeon 680M Vulkan with eight expert threads on blocks 0–27, M5 Metal with four expert threads on blocks 28–39. Native C/wgpu, direct HTTPS over Wi-Fi, client and coordinator on M5. Fresh launch per configuration, then greeting warm-up, one buffered diagnostic and three streamed greeting/document/follow-up cycles. Launch order was fixed. These results cover one machine pair and one document.

Build the current Linux CPU expert helper, launch the 28/12 session, and run the [conversation client](../tools/benchmark_qwen4_conversation.py) with `--warm --profile-opening --prefill-batch-size 32 --repeats 3`. Use width 16 on the previous build for the matched baseline. [Execution settings](../docs/qwen4.md) · [Trial data, IDs, sampled phases, timelines and source archive hashes](results/qwen4-vulkan/opening-under25.json).
