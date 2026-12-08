# Qwen4 single-M5 and Wi-Fi benchmark rerun

Qwen4-35B-A3B Q4_K_M ran text-only, greedy and with MTP off. The distributed runs used the previously fastest tested placement for one chat, with Linux Radeon 680M executing the first 28 layers and Apple M5 executing the final 12 and the output head. [Placement sweep](qwen4-wifi-placement.md) · [Trial timings, generated IDs and source hashes](results/qwen4-m5-metal/three-way-wifi.json).

## Warm single-chat results

| Runtime and placement | Greeting tok/s | Greeting completion | Primes tok/s | Primes completion |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp Metal, M5 | 14.80 | 1.17 s | 14.57 | 2.65 s |
| Ygaraty, M5 | 14.39 | 2.20 s | 16.14 | 3.40 s |
| Linux + M5, GPU experts on both | 4.61 | 4.93 s | 4.56 | 8.87 s |
| Linux + M5, packed CPU experts on M5 | 5.61 | 4.64 s | 5.43 | 8.01 s |

## Protocol

- Greeting asked “Say hello in one short sentence.” It used 30 prompt IDs and eight output tokens. Primes asked “List the first ten prime numbers in ascending order.” It used 33 prompt IDs and 24 output tokens. Rates count seven and 23 post-prefill decode steps respectively.
- Each process served greeting and primes once to warm up, then primes, greeting, greeting and primes. Conversation state reset between requests. Model loading is excluded. Decode throughput pools timed tokens over decode duration. Completion is mean client wall time measured on the M5, from issuing the request to receiving the response.
- llama.cpp used the pinned Metal server, four CPU threads, CPU-routed experts, float32 KV, 2,048 context and disabled prompt reuse. Token IDs were submitted directly. Ygaraty served OpenAI-compatible HTTPS chat requests with prompt projections skipped and token-only output. Both pair runs enabled pipelined prefill. These are native service paths with their respective protocol and tokenization costs.
- The Ygaraty single worker used the default narrow schedule with packed CPU experts and the rebuilt router-wait library. Both distributed variants used a 2 GiB GPU expert cache on Linux. On M5 the first used a 2 GiB GPU expert cache and the second used four packed CPU expert threads with the shorter router wait. The n-gram table stayed on the host. [Handoff implementation](qwen4-m5-router-wait.md).
- All requests were serial. The M5 hosted the coordinator. A live Linux contributor socket reached its Wi-Fi address directly over Linux `wlp3s0`. The return route used M5 `en0`. SSH was used for management. No rental resources were used.

## Variation and correctness

Before the Ygaraty runs, llama.cpp averaged 13.72 tok/s on greeting and 11.75 on primes. After the Ygaraty runs, llama.cpp averaged 16.08 tok/s on greeting and 19.17 on primes. The table pools both llama.cpp processes. Each Ygaraty configuration used one process per worker. The short prompts and varying machine state limit comparisons between engines.

All Ygaraty configurations matched the previous Ygaraty continuations on every request. Both llama.cpp runs matched their own saved continuations. All engines agreed on greeting. On primes, llama.cpp again started with token 8160 and Ygaraty with token 760. These timings use each engine’s greedy continuation. This run compared token IDs and did not capture full-vocabulary logits.
