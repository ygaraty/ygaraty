# Linux Qwen4 prefill profile

The previous four-token implementation still invoked both BF16 stream mixers separately for each prompt position. Each invocation reread the same down and up projection weights. On the 33-token primes prompt the Linux stage ran 2,560 mixer calls while processing the first 32 positions. The updated path ran 640 four-token calls. Each GPU lane loads a BF16 weight once and uses it for four independent accumulators. Each token keeps its scalar reduction order. Short tails retain the scalar mixer.

## Warm service timings

| Runtime | Greeting TTFT (s) | Decode (tok/s) | Completion (s) | Primes TTFT (s) | Decode (tok/s) | Completion (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux previous | 1.73 | 11.96 | 2.32 | 1.89 | 12.04 | 3.80 |
| Linux updated | 1.57 | 12.12 | 2.15 | 1.69 | 12.09 | 3.60 |
| 28/12 Wi-Fi previous | 1.59 | 8.27 | 2.44 | 1.73 | 9.02 | 4.29 |
| 28/12 Wi-Fi updated | 1.46 | 9.12 | 2.24 | 1.54 | 8.99 | 4.10 |
| llama.cpp Linux Vulkan | 0.56 | 13.81 | 1.07 | 0.59 | 13.92 | 2.24 |

Linux used a Radeon 680M and eight packed CPU expert threads for Ygaraty. The Wi-Fi split ran blocks 0–27 on Linux and blocks 28–39 plus the output head on M5 with four expert threads. The llama.cpp Linux Vulkan server used four CPU threads and packed CPU experts, matching the earlier reference. All three used the same Qwen4-35B-A3B Q4_K_M shards, greedy sampling, context 2,048 and MTP off. Ygaraty used batches of four, skipped intermediate logits, selected tokens on GPU and enabled pipeline overlap on Wi-Fi. Each placement handled one conversation at a time.

The greeting and primes requests had 30 and 33 prompt tokens and generated 8 and 24 tokens. Each server ran greeting, primes, primes, greeting, greeting, primes with fresh conversation state. The first request per prompt warmed the server. Every generated token matched the prior baseline and the fresh llama.cpp run, including warm-ups. TTFT is coordinator time through first token for Ygaraty and client time to first streamed ID for llama.cpp. Completion is client wall time. Each mean uses two warm observations per prompt. Decode rates pool the inter-token steps. [Previous service measurements](qwen4-linux-batched-prefill.md)

## Where the time goes

Approximate synchronized phase times in milliseconds per prompt on Linux. For Ygaraty the prefix contains 29 or 32 positions, followed by a separate scalar final prompt position outside these intervals. llama.cpp profiles its full 30- or 33-position prompt graph. The reference reports elapsed intervals ending at named graph nodes. Its routed interval includes routing and transfers. Ygaraty’s routed measure times the CPU expert call. The reference mixer interval includes work leading into the mixed tensor. Synchronization introduces overhead, especially with small per-token operations. Use the service table for end-to-end effects.

| Phase | Greeting previous | Updated | llama.cpp | Primes previous | Updated | llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stream mixers | 585 | 331 | 84 | 646 | 356 | 103 |
| Attention and recurrence | 516 | 551 | 75 | 547 | 583 | 90 |
| Routed experts | 312 | 301 | 293 | 340 | 332 | 335 |
| Shared experts | 254 | 265 | 16 | 277 | 293 | 19 |

On primes, host-side router readbacks took 753 ms before the fix. Draining the queue before timing each read reduced the measured read interval to 32 ms. Most of the observed readback delay was queued GPU work completing. The four-token mixer reduced synchronized mixer time by about 45%. Attention and recurrence now account for the largest measured GPU phase in Ygaraty. The shared expert also still runs token by token. llama.cpp executes a whole prompt graph and amortizes this work across more positions. The phase traces do not isolate kernel efficiency from batching and synchronization overhead.

The [Ygaraty profiler](../tools/webgpu/qwen4_step_profile/prefill.ts) takes the manifest, native library, expert library and an array of token-ID arrays. It records ordinary host timings and a second pass with queue drains. For the [llama.cpp probe](../tools/webgpu/qwen4_step_profile/decode.cpp), use `prefill-sections` with a whitespace-separated file of prompt IDs only. It records two warm synchronized trials after one unmeasured pass. The [measurements](results/qwen4-vulkan/linux-prefill-mixer.json) contain all service trials, the phase timings, reference node totals, source hashes and revisions. A separate GPU regression compares every hidden and injection value against four individual scalar calls.
