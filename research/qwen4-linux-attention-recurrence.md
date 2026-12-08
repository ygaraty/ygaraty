# Linux Qwen4 attention and recurrence

The gated delta update was the most expensive individual operation in the previous primes trace. The native Radeon kernel assigned one workgroup to an entire value head and dynamically indexed 128 state values per lane. The updated prefill kernel gives each head four workgroups, retains a column’s accumulation order, and emits constant state indices. Full attention now uses the existing causal multi-token kernels for Q/K/V projections, rotary embeddings, cache writes, attention and the output projection. Both changes apply to batched prompt processing. Generated tokens continue to use scalar decode.

## Warm service results

| Runtime | Greeting TTFT (s) | Decode (tok/s) | Completion (s) | Primes TTFT (s) | Decode (tok/s) | Completion (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux previous | 1.57 | 12.12 | 2.15 | 1.69 | 12.09 | 3.60 |
| Linux updated | 1.44 | 12.03 | 2.03 | 1.55 | 11.95 | 3.47 |
| Wi-Fi 28/12 previous | 1.46 | 9.12 | 2.24 | 1.54 | 8.99 | 4.10 |
| Wi-Fi 28/12 updated | 1.41 | 8.79 | 2.21 | 1.52 | 8.82 | 4.13 |
| llama.cpp Linux Vulkan | 0.57 | 13.90 | 1.08 | 0.59 | 13.99 | 2.23 |

“Say hello in one short sentence.” used 30 prompt tokens and generated 8. “List the first ten prime numbers in ascending order.” used 33 and generated 24. Each service ran greeting, primes, primes, greeting, greeting, primes with a reset between requests. The first request per prompt warmed the service. The table averages the two remaining observations per prompt, pooling the 7 or 23 inter-token steps for decode throughput. Ygaraty TTFT measures coordinator time through token selection and llama.cpp TTFT measures client time through receipt of the first streamed token ID. Completion is client wall time.

All 18 requests matched the full saved greedy token sequences, including warm-ups. Linux used the Radeon 680M with eight packed CPU expert threads for Ygaraty and four for llama.cpp. The split assigned layers 0–27 to Linux and layers 28–39 plus the output head to M5 with four expert threads. Both used the same Qwen4-35B-A3B Q4_K_M weights, 2,048-token context and MTP off. Ygaraty used four-token prefill, skipped intermediate logits, selected generated IDs on GPU and overlapped stage execution over Wi-Fi. [Previous service benchmark](qwen4-linux-prefill-mixer.md)

## Synchronized Linux timings

Milliseconds accumulated across the prompt. Ygaraty submitted and drained the Vulkan queue at operation boundaries for the first 29 or 32 positions. The final prompt position executes through the scalar path and is included in TTFT. The llama.cpp probe timed intervals ending at selected graph nodes over the full 30- or 33-token prompt, averaged over two warm trials. Graph fusion, placement, and synchronization frequency differ. These intervals help locate expensive work and do not sum to uninstrumented service latency.

| Phase | Greeting previous | Updated | llama.cpp | Primes previous | Updated | llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recurrent QKV and gate projections | 212 | 230 | 38 | 226 | 242 | 48 |
| Convolution | 28 | 28 | 9 | 27 | 27 | 10 |
| Gated delta state update | 145 | 82 | 8 | 157 | 81 | 8 |
| Recurrent normalization, gating and output projection | 86 | 92 | 17 | 89 | 94 | 18 |
| Full attention, all operations | 248 | 88 | 18 | 273 | 91 | 24 |

On primes, full-attention Q/K/V calls fell from 320 to 80 and their accumulated time fell from 128 to 44 ms. Within the recurrent input projections the updated QKV operation took 121 ms, the Z projection 71 ms and the two gate projections together 50 ms. This group is now the largest measured interval. llama.cpp processes the entire prompt together and uses a fused QKV/Z projection on these weights.

An earlier candidate parallelized the sum across eight lanes and selected 8160 instead of 760 as the first primes token. The accepted kernel partitions independent columns and preserves each column’s summation order. A hardware regression checks recurrent outputs and the entire carried state across batches of four, three, two and one token, with maximum permitted absolute difference 0.00002. GPU compiler rounding can still vary. Token equality here covers the two measured prompts.

A separate Linux check compared real-weight full-attention outputs for synthetic inputs at positions 0, 13 and 510 with batches of two, three and four. All output values and the following scalar decode output matched exactly, including the batch spanning the 512-position attention split.

The [reference probe](../tools/webgpu/qwen4_step_profile/decode.cpp) accepts `prefill-attention` and a file of whitespace-separated prompt IDs. [Raw timing, token IDs and kernel checks](results/qwen4-vulkan/linux-attention-recurrence.json)
