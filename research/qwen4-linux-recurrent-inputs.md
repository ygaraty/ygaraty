# Linux Qwen4 recurrent input projections

The previous worker issued four matrix multiplications per recurrent layer for the QKV, Z, beta and alpha inputs. The measured Radeon 680M path now uses two dispatches. One reads the fused Q8 matrix and writes separate QKV and Z buffers. The other computes beta and alpha together in the order required by the delta kernel.

The Q8 loader rearranges each group of 256 coefficients into 32 low words, 32 high words and four scale pairs. This costs the same 272 bytes as eight GGUF Q8_0 blocks. Neighboring shader lanes can load consecutive words. The worker retains the rearranged copy across conversations and uses it for both prefill and decode. Repacking happens in memory. Other adapters and unsupported tensor layouts use the generic projections.

## Warm service results

| Runtime | Greeting TTFT (s) | Decode (tok/s) | Completion (s) | Primes TTFT (s) | Decode (tok/s) | Completion (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux previous | 1.44 | 12.03 | 2.03 | 1.55 | 11.95 | 3.47 |
| Linux updated | 1.35 | 12.20 | 1.93 | 1.44 | 12.20 | 3.33 |
| Wi-Fi 28/12 previous | 1.41 | 8.79 | 2.21 | 1.52 | 8.82 | 4.13 |
| Wi-Fi 28/12 updated | 1.35 | 9.02 | 2.13 | 1.44 | 9.03 | 4.00 |
| llama.cpp Linux Vulkan | 0.58 | 13.52 | 1.09 | 0.61 | 13.92 | 2.26 |

“Say hello in one short sentence.” had 30 input and 8 output tokens. “List the first ten prime numbers in ascending order.” had 33 input and 24 output tokens. Each placement served greeting, primes, primes, greeting, greeting, primes, with fresh conversation state. The first request per prompt warmed the service. The updated Ygaraty rows pool two independent service launches (four warm trials per prompt). The earlier baseline and standard reference use two warm trials per prompt, pooling the 7 or 23 inter-token steps for decode throughput. Ygaraty TTFT is coordinator time through the first generated token. llama.cpp TTFT is client time to the first streamed ID. Completion is client wall time. These measurements exclude server startup. Weight rearrangement happens on first use and falls outside the warm samples.

All 30 new service requests, including warmups, matched every generated token from the previous baseline and the new llama.cpp reference. The same Qwen4-35B-A3B Q4_K_M weights, 2,048-token context and greedy sampling were used with MTP off. Linux ran Vulkan with eight packed CPU expert threads for Ygaraty and four for llama.cpp. The split placed blocks 0–27 on Linux and 28–39 plus the output head on M5 with four expert threads. Ygaraty used four-token prefill, token-only responses, skipped intermediate logits and pipelined the Wi-Fi split. [Previous service benchmark](qwen4-linux-attention-recurrence.md)

## Projection profile

Warm synchronized milliseconds per prompt on Linux. The Ygaraty diagnostic covers the first 29 or 32 positions and drains the queue at projection boundaries. QKV and Z had separate drains before fusion. The llama.cpp graph interval grouping includes the fused projection and its named views. Each value is averaged over two complete 30- or 33-token prompt graphs. Differences in batch size and synchronization affect comparisons between runtimes.

| Projection | Greeting previous | Updated | llama.cpp | Primes previous | Updated | llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV and Z | 180.1 | 125.7 | 30.2 | 180.1 | 126.8 | 34.5 |
| Beta and alpha | 47.6 | 35.6 | 8.7 | 48.5 | 35.9 | 10.7 |

A separate [production-kernel check](../tools/webgpu/qwen4_step_profile/recurrent_inputs.ts) alternated the original and updated projection groups on layer 0 with identical real weights and synthetic activations. It submitted all projections together for 16 repetitions per timed sample. QKV, Z and both gate outputs matched bit for bit at batch sizes 1, 2, 3 and 4.

| Tokens per batch | Previous ms | Updated ms |
| ---: | ---: | ---: |
| 1 | 0.498 | 0.447 |
| 2 | 0.530 | 0.474 |
| 3 | 0.585 | 0.479 |
| 4 | 0.600 | 0.510 |

## Reference batch-width control

The reference also served the same two prompts with its physical microbatch capped at four (`-ub 4`). This keeps the checkpoint, prompts, sampling, Vulkan backend and CPU thread count fixed.

| Prompt | Full-prompt TTFT (s) | Four-token TTFT (s) | Full-prompt projections (ms) | Four-token projections (ms) |
| --- | ---: | ---: | ---: | ---: |
| Greeting | 0.58 | 0.86 | 38.9 | 171.0 |
| Primes | 0.61 | 0.92 | 45.2 | 192.1 |

With four-token microbatches, llama.cpp matched all three greeting responses and diverged at the first generated token on all three primes responses. The TTFT comparison uses the same fixed input in both cases. The main service comparison uses the standard reference. Wider prefill batches are worth testing in Ygaraty, with token parity checked at each width.

## What the split makes possible

This test measures one conversation. The worker batches up to four positions during prefill. Each decode step processes one new token. The coordinator revision measured here admitted one active conversation, and each worker maintained one set of sequence state. The [multi-chat follow-up](qwen4-multi-chat.md) measures shared-weight workers at concurrency 1, 2 and 4.

Moving 12 layers to M5 reduces the Linux packed expert weights from 16.9 to 11.8 GiB. Some of that headroom could support independent attention caches and recurrent states. To turn it into throughput, the runtime would need per-chat state and a scheduler that batches ready tokens across chats. A second opportunity is to let Linux start the next microbatch while M5 finishes the preceding one.

A follow-up should compare 1, 2 and 4 simultaneous chats on Linux alone, the 28/12 split and independent replicas if the model fits both machines. Measure aggregate generated tokens divided by elapsed wall time, per-chat TTFT and inter-token latency, and peak memory per worker. Replay each prompt alone to check that batching keeps the conversations independent. [Packed expert memory measurements](qwen4-linux-expert-placement.md)

[Individual trials, token sequences, graph timings and source hashes](results/qwen4-vulkan/linux-recurrent-inputs.json)
