# Qwen4 shared-prefix reuse over Wi-Fi

Four simultaneous chats received the same 1,536-token document prefix and four different questions. Worker-local prefix forks reduced median time to first token from **317.67 s to 138.73 s** (56.3% lower). All four generated token sequences matched their uncached counterparts exactly. Four unrelated documents produced zero hits and also preserved all four sequences.

| Documents | Reuse | Prompt positions computed | Median TTFT (s) | Per-chat TTFT range (s) | Peak worker RSS, Linux / M5 (GiB) | GPU buffer high-water, Linux / M5 (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Shared | off | 8128 | 317.67 | 317.12–317.75 | 12.23 / 4.83 | 1.79 / 1.27 |
| Shared | on | 3520 | 138.73 | 138.66–139.00 | 12.26 / 4.83 | 1.79 / 1.27 |
| Unrelated | off | 8128 | 316.48 | 316.16–316.71 | 12.23 / 4.95 | 1.80 / 1.27 |
| Unrelated | on | 8128 | 317.40 | 316.86–317.49 | 12.21 / 4.96 | 1.80 / 1.27 |

The shared wave computed 8,128 positions without reuse and 3,520 with reuse. One chat computed the prefix and three skipped 1,536 positions each. Every chat still processed its own 496-token suffix. In the unrelated control, enabling reuse changed median TTFT by +0.3%. Each cell is one four-chat wave on a fresh service, so small timing and RSS differences include run-to-run variation.

## State and memory

The coordinator groups requests by identical templated token IDs and prefill batch width. It stops pipeline lookahead at the shared boundary until both workers have forked the source into each waiting slot. Each fork copies populated KV rows, recurrent and convolution state, GPU PLE history, host n-gram history and token position. The suffixes use private writable buffers. Weights stay shared and state stays on the owning worker. The implementation retains no extra snapshot between waves. A request arriving after the fork boundary computes a new prefix.

An initial fork copied one contiguous span across a head-major KV buffer. One cached answer diverged on its first token. The corrected fork copies populated positions separately for each KV head. The table contains only runs on the corrected build.

Peak RSS was sampled during the measured wave about every 200 ms for each contributor process tree. Tracked GPU allocations are the worker high-water marks since startup, including the identical short warm-up. RSS and GPU counters overlap on unified memory. Neither should be summed to estimate total physical usage.

## Protocol

Qwen4-35B-A3B Q4_K_M, 2,048 context positions per chat, temperature zero, MTP off. Linux ran blocks 0–27 on Radeon 680M Vulkan with eight packed CPU expert threads. M5 ran blocks 28–39 and the output head with four packed CPU expert threads. The stage boundary used authenticated HTTPS directly over Wi-Fi. All requests enabled four-token first-stage prefill, pipeline overlap, token-only responses and skipped intermediate prompt logits.

Each fresh service ran one short weight/shader warm-up. Four clients then started at a barrier. Each templated input contained exactly 2,032 tokens and allowed up to 16 output tokens. All six shared-document pairs had exactly 1,536 common tokens. The unrelated pairs shared [16, 17] templated prefix tokens and used the same four questions. TTFT is coordinator time through the first generated token, including time waiting for a shared prefix. Token verification used the complete greedy ID sequence from the uncached wave for each identical input. The [individual measurements](results/qwen4-vulkan/shared-prefix.json) include input hashes, generated IDs, copy counts and per-request timing.

Run the [benchmark client](../tools/benchmark_qwen4_prefix.py) with the split coordinator configured for four chats. Use a fresh service for each condition when comparing memory. Repeat with `--corpus unrelated` and separate report files.

```bash
python tools/benchmark_qwen4_prefix.py --gguf "$MODEL" --url "$SESSION_URL" --ca "$TLS/cert.pem" --api-key-file "$TLS/api.key" --corpus shared --report uncached.json
python tools/benchmark_qwen4_prefix.py --gguf "$MODEL" --url "$SESSION_URL" --ca "$TLS/cert.pem" --api-key-file "$TLS/api.key" --corpus shared --reuse --reference uncached.json --report reused.json
```
