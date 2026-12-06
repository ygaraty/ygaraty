# Qwen4 shared-weight multi-chat decode

At four concurrent chats the 28/12 split delivered **6.58 generated tok/s**, compared with **5.99** on Linux and **3.24** on the two independent replicas. In two earlier launches, Linux delivered 6.00 tok/s both times and the split delivered 7.03 and 6.07 tok/s. Wi-Fi results varied across launches. The split gains can include stage overlap as well as decode batching. This experiment did not isolate their individual contributions.

All 48 responses from the matched-build comparison reproduced every reference token. Across completed launches, 112 responses reproduced 1,792 generated IDs, including warmups.

## Throughput and latency

Aggregate throughput counts every generated token and divides by the client wall time for the whole wave, including prompt processing. Inter-token latency (ITL) is the median across chats of each chat’s average decode interval after its first token. TTFT is coordinator time to first generated token on the non-streaming API. Completion is client wall time per chat. Memory columns show Linux / M5 in GiB.

| Placement | Concurrent chats | Aggregate tok/s | Median TTFT (s) | Median completion (s) | Slowest completion (s) | Median ITL (ms) | Sampled peak RSS | Tracked peak GPU buffers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux | 1 | 5.92 | 1.45 | 2.70 | 3.40 | 82 | 17.06 / — | 2.65 / — |
| Linux | 2 | 5.88 | 2.81 | 4.85 | 5.46 | 146 | 17.06 / — | 2.79 / — |
| Linux | 4 | 5.99 | 5.64 | 9.38 | 10.69 | 256 | 16.96 / — | 3.07 / — |
| Wi-Fi 28/12 | 1 | 4.98 | 1.39 | 3.21 | 4.29 | 116 | 12.21 / 2.66 | 1.50 / 1.15 |
| Wi-Fi 28/12 | 2 | 5.82 | 2.63 | 4.61 | 5.61 | 135 | 12.21 / 2.67 | 1.60 / 1.19 |
| Wi-Fi 28/12 | 4 | 6.58 | 4.86 | 8.14 | 10.35 | 254 | 12.10 / 2.68 | 1.79 / 1.27 |
| Replicas | 1 | 2.62 | 3.64 | 6.11 | 10.13 | 134 | 13.92 / 0.39 | 2.65 / 3.65 |
| Replicas | 2 | 3.64 | 3.56 | 5.77 | 9.65 | 133 | 14.61 / 0.43 | 2.65 / 3.65 |
| Replicas | 4 | 3.24 | 7.41 | 10.84 | 24.78 | 251 | 14.61 / 0.46 | 2.79 / 3.79 |

RSS samples sum resident pages reported for the worker process and its descendants at approximately 200 ms intervals. RSS can include shared pages and omit compressed, swapped and driver-managed memory. GPU figures are the worker allocator's cumulative high-water marks as concurrency increased. They exclude untracked driver and staging allocations. The two columns overlap on unified-memory machines.

## What actually batched

Each worker serializes its GPU submissions. A ready decode group carries one token, position and slot per chat. The worker shares weights, mixer scratch and router readback. Attention caches, delta state, PLE history and causal positions follow their chat. The mixer can process four rows together. Attention, expert evaluation and the output head still execute per row. The coordinator can overlap unrelated work on the two stage workers. The table counts per-chat stage executions at each actual width. A four-row operation contributes four counts.

| Placement | Chats | Width 1 | Width 2 | Width 3 | Width 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linux | 1 | 30 | 0 | 0 | 0 |
| Linux | 2 | 32 | 28 | 0 | 0 |
| Linux | 4 | 2 | 64 | 6 | 48 |
| Wi-Fi 28/12 | 1 | 60 | 0 | 0 | 0 |
| Wi-Fi 28/12 | 2 | 120 | 0 | 0 | 0 |
| Wi-Fi 28/12 | 4 | 100 | 68 | 72 | 0 |
| Replicas | 1 | 30 | 0 | 0 | 0 |
| Replicas | 2 | 60 | 0 | 0 | 0 |
| Replicas | 4 | 8 | 112 | 0 | 0 |

## Protocol

Qwen4-35B-A3B Q4_K_M, text only, 2,048 context positions per chat, MTP off and greedy selection. Each active chat allocates independent KV buffers sized for that capacity. This short-prompt experiment does not measure throughput at the full context length. The greeting prompt has 30 input and 8 output tokens. The primes prompt has 33 input and 24 output tokens. Each launch served two single-chat warmups, then two measured waves each at concurrency 1, 2 and 4. The table uses the same final executable archive on every machine. The raw results also contain two earlier launches on Linux and on the split while instrumentation and the bounded-cache replica path were being developed. The prompts alternate in each wave. At concurrency one, the throughput totals pool the two prompts. At higher concurrency each wave has an equal mix. Each token was checked against the pinned llama.cpp reference IDs.

Linux used Radeon 680M Vulkan with eight packed CPU expert threads. The split used blocks 0–27 on Linux, then 28–39 and the output head on Apple M5 Metal with four packed CPU expert threads. The stage boundary used direct authenticated HTTPS over Wi-Fi. Only client access to the coordinator was SSH-forwarded. Each configuration enabled token-only responses, skipped intermediate logits and used four-token prompt prefill where supported. The split also enabled pipelined prefill.

The full packed CPU-expert replica on the 24 GiB M5 reached macOS memory pressure during loading and the monitor stopped it before readiness. The alternative replica configuration uses a 1 GiB GPU expert cache on M5, disk-backed reads and scalar prompt prefill. Independent replicas run a full model each, with requests round-robin across endpoints. At concurrency one the greeting goes to Linux and primes to M5. At higher concurrency the alternating prompt order gives both machines both workloads.

[Individual timings, token IDs, batch widths, memory readings and source hashes](results/qwen4-vulkan/multi-chat.json) · [Single-chat reference and checkpoint](qwen4-linux-recurrent-inputs.md)

## Reproduction

Start each Qwen4 coordinator with `--max-chats 4` and connect the native contributors. Use `--num-workers 2 --split 28` for the layer split. The benchmark client accepts a second `--url` for independent replicas that share the benchmark API key and a trusted CA. Use `--prefill-pipeline` for the split. Results are JSON Lines with one row per wave.

```bash
python tools/benchmark_qwen4_chats.py \
  --url "https://$COORDINATOR_IP:18876" --ca "$TLS/cert.pem" \
  --api-key-file "$TLS/api.key" --report qwen4-concurrency.jsonl
```
