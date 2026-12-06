# Qwen4 long-context multi-chat inference

At 2,032 inputs and four concurrent chats, median TTFT was **357.6 s on Linux** and **325.5 s on the split**. Median per-chat decode was **3.14** and **3.58 tok/s** respectively. The split saved 32 seconds to first token and increased aggregate decode throughput from 11.48 to 13.32 tok/s in that configuration. Each output was 16 tokens, so prefill accounted for most of the time users waited.

A native Linux worker ran all 40 layers. A second placement put layers 0–27 on Linux and layers 28–39 plus the output head on M5, connected by direct TLS over Wi-Fi. Each placement served two different prompts at each length in isolation, then waves of two and four simultaneous chats with the two variants interleaved. Each request generated up to 16 greedy tokens. The full model context was 2,048 positions per chat. The longest test supplied 2,032 templated input tokens.

| Placement | Input tokens | Chats | Median TTFT (s) | Median per-chat decode (tok/s) | Aggregate decode (tok/s) | End-to-end generated tok/s | Peak RSS (GiB) | GPU high-water (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux | 512 | 1 | 23.45 | 11.09 | 11.09 | 0.65 | 14.97 | 2.65 |
| Linux | 512 | 2 | 45.21 | 5.59 | 10.69 | 0.67 | 15.00 | 2.79 |
| Linux | 512 | 4 | 89.43 | 3.17 | 11.64 | 0.68 | 15.00 | 3.07 |
| Linux | 1024 | 1 | 45.05 | 11.76 | 11.76 | 0.35 | 15.18 | 3.07 |
| Linux | 1024 | 2 | 89.89 | 5.58 | 10.31 | 0.35 | 15.18 | 3.07 |
| Linux | 1024 | 4 | 178.78 | 3.15 | 11.07 | 0.35 | 15.18 | 3.07 |
| Linux | 2032 | 1 | 89.94 | 11.76 | 11.76 | 0.18 | 15.25 | 3.07 |
| Linux | 2032 | 2 | 179.03 | 5.55 | 10.58 | 0.18 | 15.25 | 3.07 |
| Linux | 2032 | 4 | 357.65 | 3.14 | 11.48 | 0.18 | 15.25 | 3.07 |
| Wi-Fi 28/12 | 512 | 1 | 20.23 | 9.08 | 9.08 | 0.73 | 12.14 / 4.61 | 1.50 / 1.15 |
| Wi-Fi 28/12 | 512 | 2 | 39.83 | 7.00 | 13.07 | 0.76 | 12.10 / 4.62 | 1.60 / 1.19 |
| Wi-Fi 28/12 | 512 | 4 | 78.72 | 3.82 | 13.59 | 0.77 | 12.11 / 4.62 | 1.79 / 1.27 |
| Wi-Fi 28/12 | 1024 | 1 | 40.19 | 7.89 | 7.89 | 0.38 | 12.15 / 4.72 | 1.79 / 1.27 |
| Wi-Fi 28/12 | 1024 | 2 | 79.72 | 7.04 | 14.03 | 0.39 | 12.15 / 4.72 | 1.79 / 1.27 |
| Wi-Fi 28/12 | 1024 | 4 | 171.43 | 3.62 | 13.35 | 0.36 | 12.15 / 4.66 | 1.79 / 1.27 |
| Wi-Fi 28/12 | 2032 | 1 | 84.52 | 8.40 | 8.38 | 0.19 | 12.15 / 4.73 | 1.79 / 1.27 |
| Wi-Fi 28/12 | 2032 | 2 | 166.64 | 7.00 | 13.93 | 0.19 | 12.15 / 4.73 | 1.79 / 1.27 |
| Wi-Fi 28/12 | 2032 | 4 | 325.53 | 3.58 | 13.32 | 0.19 | 12.15 / 4.73 | 1.79 / 1.27 |

TTFT is coordinator time through the first generated token. Per-chat decode counts tokens after the first divided by timed decode seconds. Aggregate decode counts those same tokens across chats and divides by the interval from the earliest chat entering decode through the last chat finishing. That interval can include other chats still prefilling. Its boundaries are estimated from client completion times and per-chat decode durations on the non-streaming endpoint. End-to-end throughput includes prompt processing. With one chat the two variants’ token counts and wall times are pooled for aggregate rates.

Peak RSS is sampled every 200 ms for each contributor process tree during the wave. GPU high-water marks come from the runtime allocator and are cumulative within each placement launch. Positions 512, 1,024 and 2,032 ran in that order. A previous four-chat wave can set the GPU high-water mark shown for a subsequent one-chat wave. Memory values are Linux / M5 where two workers participated. RSS and tracked GPU bytes can overlap on unified memory. Neither measures total physical memory consumption alone.

## Reproduction and verification

**Token verification.** 48 of 48 responses matched the isolated Linux sequence for that exact templated input. The 128-token llama.cpp microbatch matched 40 of 48 complete responses. The four-token llama.cpp control matched all Ygaraty responses on 3 of the four longer prompt variants. On the 1,024-token primes prompt, the reference selected ID 17 with width 128 and ID 760 with width four. Ygaraty selected 760. At 2,032 inputs those two reference choices reversed and Ygaraty again matched width 128. These checks establish placement and concurrency parity for the sampled prompts. They do not establish numerical equivalence of the full logits.

The model, binaries and layer split match the [short-context comparison](qwen4-multi-chat.md). The same test certificate authenticated the coordinator on both placements. Linux used eight packed CPU expert threads and M5 used four. Each service ran a short warm-up, then kept its weights resident with fresh conversation state for every request. Each chat started with empty attention, recurrent and n-gram state. The Linux stage used four-token prefill and both placements skipped intermediate prompt logits. The split enabled pipelined prefill. Measurements are one sweep per placement.

The prompts repeat a sentence about trains or birds, followed by padding to reach an exact token count, and ask for primes or calendar months. SHA-256 hashes cover the little-endian uint32 chat-template IDs. The independent llama.cpp Metal check used those same IDs, greedy sampling, a 128-token physical prefill microbatch, float32 KV, 2,048 context positions, CPU experts, mmap and disabled repacking. Raw results record both isolated Linux parity and llama.cpp token equality per request.

Start the coordinator with `--max-chats 4`. Run the following against Linux first. For the split, repeat with its URL, a new report filename, `--prefill-pipeline` and `--reference linux.jsonl`.

```bash
python tools/benchmark_qwen4_long_context.py --gguf "$MODEL" \
  --url "$SESSION_URL" --ca "$TLS/cert.pem" \
  --api-key-file "$TLS/api.key" --report linux.jsonl
```

[Prompt generator and benchmark client](../tools/benchmark_qwen4_long_context.py) · [Per-chat token IDs, timings, decode batch widths and memory](results/qwen4-vulkan/long-context.json)
