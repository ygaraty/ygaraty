# Four-token Qwen4 prefill on Linux

| Placement and runtime | Greeting TTFT (s) | Decode (tok/s) | Completion (s) | Primes TTFT (s) | Decode (tok/s) | Completion (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux previous | 2.18 | 12.10 | 2.76 | 2.39 | 12.07 | 4.30 |
| Linux batched | 1.73 | 11.96 | 2.32 | 1.89 | 12.04 | 3.80 |
| Wi-Fi 28/12 previous | 1.88 | 8.49 | 2.70 | 2.05 | 8.34 | 4.81 |
| Wi-Fi 28/12 batched | 1.59 | 8.27 | 2.44 | 1.73 | 9.02 | 4.29 |
| llama.cpp Linux Vulkan | 0.57 | 13.78 | 1.08 | 0.59 | 13.93 | 2.24 |

Four-token prefill reduced warm first-token time by 20–21% on Linux alone and 15–16% across Wi-Fi relative to the previous run. Linux alone completed both chats sooner than the split. The split delivered the first token sooner. Decode uses the same scalar code in both placements, and the small sample does not establish a decode speedup. llama.cpp had the shortest first-token and completion times on both prompts.

## Method

The greeting was “Say hello in one short sentence.” (30 prompt tokens, 8 generated). The second prompt was “List the first ten prime numbers in ascending order.” (33 prompt tokens, 24 generated). Both used the same Qwen4-35B-A3B Q4_K_M weights, tokenizer, greedy sampling, 2,048-token context and MTP off. Each new service ran greeting, primes, primes, greeting, greeting, primes with a conversation reset between requests. The first request for each prompt warmed the service. All six responses from each runtime matched the saved reference token IDs, including warm-ups.

Linux used Vulkan on a Radeon 680M with eight Ryzen CPU expert threads for Ygaraty and four for llama.cpp, matching the previous runs. The split assigned layers 0–27 to Linux and layers 28–39 plus the output head to M5 with four CPU expert threads. The stage boundary used HTTPS over Wi-Fi. Each placement handled one conversation at a time. Both Ygaraty placements skipped intermediate vocabulary projections and selected generated tokens on the GPU. Only the two-stage placement enabled pipeline overlap.

TTFT is coordinator time through the first generated token for Ygaraty and client time to the first streamed token ID for llama.cpp. Completion is client wall time. Neither includes worker startup. Times are arithmetic means. Decode rate pools the seven or 23 inter-token steps per warm request. The previous Wi-Fi baseline pools four warm observations per prompt. All other rows have two. These short runs establish parity on these prompts and give a timing comparison on this hardware.

## Implementation and correctness

The native Linux first stage processes prompt positions in groups of up to four. It retains a separate residual for each position, batches the recurrent projections, causal convolution, delta update and routing, and reads all routed activations and scores for a layer together. Full-attention cache writes, n-gram lookups and routed CPU expert graphs run in token order. The M5 consumes boundary rows in order while Linux starts the next group. The final prompt position and autoregressive decode use the scalar path.

The initial batch kernel changed the first primes token from 760 to 8160. A batched Q8 projection using the Radeon scalar kernel’s reduction order restored the expected sequence. The measurements retain the rejected run separately. A short Linux diagnostic also found identical scalar and batched residuals at the one- and two-layer boundaries for the first eight primes prompt positions. The diagnostic stopped during a subsequent native library reload. Full-model validation used fresh contributor processes and compared generated IDs.

Use `prefill_batch_size: 4` and `skip_prompt_projections: true` in the Qwen4 chat request. The default batch size is 1. Enable `prefill_pipeline: true` for the split. [Session options](../docs/qwen4.md) · [Previous Linux benchmark](qwen4-linux-expert-placement.md) · [Individual trials](results/qwen4-vulkan/linux-batched-prefill.json)
