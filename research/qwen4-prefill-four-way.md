# Qwen4 prompt projection and pipeline comparison

Pipeline, skip intermediate projections had the shortest mean completion time in this run. Its mean TTFT was 3.81 s and completion took 5.53 s. The sequential baseline took 8.22 s and 9.95 s respectively.

| Configuration | TTFT (s) | Decode (tokens/s) | Completion (s) | Client request (s) |
| --- | ---: | ---: | ---: | ---: |
| Sequential, all projections | 8.22 | 4.08 | 9.95 | 10.09 |
| Sequential, skip intermediate projections | 7.46 | 3.83 | 9.29 | 9.32 |
| Pipeline, all projections | 4.02 | 3.75 | 5.89 | 5.97 |
| Pipeline, skip intermediate projections | 3.81 | 4.07 | 5.53 | 5.63 |

## Measurement

Qwen4-35B-A3B Q4_K_M at model revision `06c1bf24df22f0045948928730f4ac8169a81f30`, text only. Linux Radeon 680M ran the first 28 layers and Apple M5 ran the final 12. Both native contributors used C/wgpu, fast Q8 kernels, synchronous tensor reads, one expert per submission and a 1 GiB expert cache each. The coordinator ran on M5 and the API client ran on M1. Route checks showed Wi-Fi in both directions.

The prompt was “Say hello in one short sentence.” Each greedy request processed 30 prompt tokens and generated eight tokens. One full baseline request warmed the session. Timed runs followed the table order and then the reverse order. Sessions reset conversation state between requests and retained the weight caches. Each table cell is the arithmetic mean of two observations. This design measures one short prompt with warm workers. Small differences in decode speed need more trials.

TTFT is coordinator time after tokenization through selection of the first token, including worker reset. Decode throughput covers the remaining seven generated tokens. Completion includes reset, prompt processing, generation and text decoding. Client request time includes HTTPS and response delivery. This API returns the completed response in one message.

## Correctness

Every request matched the saved 28/12 reference on the final prompt logits SHA-256, all seven subsequent logits hashes, and all eight generated token IDs. Full-projection modes also matched the earlier prompt hashes. Skipping removed 29 of the 30 output projections during prefill. Those positions produced no logits. Full-logit verification stayed enabled wherever a projection ran.

The tiny M1 fixture also produced byte-identical final prompt logits with skipping enabled. An initial deployment missed a shared shader import and stopped before inference. TLS setup and a client startup failure also preceded the warmup. The successful run used matching source digests on both contributors. Both workers and the coordinator stopped after measurement, and the temporary credentials were removed.

[Individual measurements and measured source manifest](results/qwen4-prefill-four-way/) · [Saved reference](results/qwen4-native-contributor/pair-baseline-1.json)
