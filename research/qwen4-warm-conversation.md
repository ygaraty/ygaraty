# Keeping a Qwen4 conversation warm on two Wi-Fi workers

The median time to first visible text across six follow-up requests fell from **43.56 s to 1.08 s** (97.5% lower). All eight warm requests matched full replay in templated input hash, generated token IDs and streamed text.

| Turn | Templated input tokens | Tokens resumed | Full replay TTFT (s) | Warm TTFT (s) |
| --- | ---: | ---: | ---: | ---: |
| Opening | 1060 | 0 | 41.88 | 42.01 |
| Follow-up 1 | 1084 | 1062 | 42.34 | 1.05 |
| Follow-up 2 | 1109 | 1087 | 43.60 | 1.08 |
| Follow-up 3 | 1134 | 1111 | 44.17 | 1.07 |

TTFT starts when the client sends the request and ends at the first nonempty streamed content delta. Each row is the median of two conversations per mode. Both began with a fresh conversation, the same 1,024-token document (before the question and chat template) and three sequential follow-ups about the document. Each request sent the complete transcript. The output cap was 16 greedy tokens. Follow-up answers from each arm were independently appended as assistant messages for the next turn.

| Mode | Linux peak RSS (GiB) | M5 peak RSS (GiB) | Linux tracked GPU peak (GiB) | M5 tracked GPU peak (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Replay | 12.22 | 4.50 | 1.50 | 1.15 |
| Warm | 12.20 | 4.51 | 1.60 | 1.19 |

Each mode used a fresh service and a short warm-up, followed by two conversations. RSS is the maximum sampled contributor process-tree RSS during the requests (approximately 200 ms intervals). GPU peaks are reported by each worker across its service lifetime. The counters can overlap, especially on unified memory. Memory here covers one active conversation at a time.

The first 28 Qwen4 Q4_K_M blocks ran on Linux Radeon 680M Vulkan with eight packed CPU expert threads. The last 12 ran on Apple M5 Metal with four threads. Both used the native C/wgpu contributor, direct HTTPS over Wi-Fi, context 2,048, MTP off, pipelined Linux prefill in groups of four, grouped activations and skipped intermediate logits. The coordinator and client ran on the M5. Warm mode used a stable conversation ID within each transcript. Replay omitted the ID. The stored boundary ends at the last token consumed by both workers. The last output token sampled still has to be processed.

[Individual streamed measurements, source fingerprint and token IDs](results/qwen4-vulkan/warm-conversation.json) · [Benchmark client](../tools/benchmark_qwen4_conversation.py) · [API usage](../docs/qwen4.md)
