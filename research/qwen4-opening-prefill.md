# Opening a 1,024-token document on Linux and M5

Client time to first streamed text fell from **41.41 s to 27.54 s** (33.5% lower) on the same Qwen4 28/12 Wi-Fi placement. The final document trials ranged from 27.38 to 28.84 s. Each generated token ID, streamed answer and resumed-prefix count matched the width-4 baseline on the document, short greeting and warm follow-up.

## First visible text

Seconds from the client sending a request to receiving the first nonempty content delta. Each cell is the median of three trials on a warm service.

| Build and prefill width | New document | Short greeting | Warm follow-up |
| --- | ---: | ---: | ---: |
| Width 4 | 41.41 | 1.34 | 1.01 |
| Width 8 | 39.60 | 1.22 | 0.95 |
| Width 16 | 32.59 | 1.31 | 1.04 |
| Width 16 + grouped CPU experts | 27.54 | 1.13 | 0.98 |

## Where the opening turn spent time

Each fresh service ran one buffered diagnostic before the timed trials. The table sums worker-reported execution time for all prompt positions, including final token selection. The workers overlap. The coordinator column is elapsed time to its first generated token.

| Configuration | Linux worker (s) | M5 worker (s) | Coordinator (s) |
| --- | ---: | ---: | ---: |
| Width 4 | 36.35 | 28.79 | 41.70 |
| Width 8 | 31.38 | 24.38 | 39.09 |
| Width 16 | 26.17 | 21.82 | 31.91 |
| Width 16 + grouped CPU experts | 22.36 | 20.26 | 27.91 |

The final diagnostic also timed each stage call on the coordinator through the intermediate prefill batches (excluding final token selection). Across 67 calls to Linux, 22.30 s were worker execution, 3.83 s were inside calls outside reported worker execution, and 1.44 s elapsed between calls. For M5, the corresponding values were 20.23, 0.09 and 7.08 s. The call overhead includes transfer, HTTPS handling and worker polling. These observations do not isolate Wi-Fi propagation latency.

At width 4, Linux was the slower stage. The wider Linux prefill computes up to 16 causal rows together, tiles recurrent Q8 projections and stream mixers, and batches shared expert projections. The grouped CPU build also executes the routed experts for a layer in one multi-row ggml graph, submits the independent GPU shared expert before CPU execution, and reads all outgoing residuals together. The grouped graph shares the existing repacked weights. The M5 consumes the received rows in causal order. Width 8 and the first width-16 ablation used the existing scalar CPU expert library. The final row combines the grouped graph, overlap and single boundary readback, so its improvement cannot be assigned uniquely to any one of the three.

## Peak worker memory

| Configuration | Linux RSS (GiB) | M5 RSS (GiB) | Linux GPU buffers (GiB) | M5 GPU buffers (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Width 4 | 12.18 | 4.51 | 1.70 | 1.23 |
| Width 8 | 12.28 | 4.59 | 1.70 | 1.23 |
| Width 16 | 12.23 | 4.61 | 1.70 | 1.23 |
| Width 16 + grouped CPU experts | 12.37 | 4.63 | 1.71 | 1.23 |

RSS is the largest contributor process-tree sample during the streamed trials, collected about every 200 ms. GPU peaks cover tracked buffers since worker startup, including diagnostics. RSS and GPU counters can overlap.

## Workload and reproduction

Qwen4-35B-A3B Q4_K_M, context 2,048, greedy decoding, MTP off. Linux Radeon 680M Vulkan processed layers 0–27 with eight CPU expert threads. Apple M5 Metal processed layers 28–39 and the output head with four threads. Coordinator and client ran on the M5. Both hardware adapters were native C/wgpu, with direct HTTPS over Wi-Fi. Each configuration used a fresh service, an initial greeting warm-up, one opening-turn diagnostic, and then three repetitions of a greeting, a new document conversation and its first follow-up. Runs used fixed order across builds. Wi-Fi conditions, clocks and temperature can vary between launches.

The document was 1,024 content tokens, or 1,060 after the opening question and chat template. The follow-up sent 1,084 tokens and resumed 1,062 positions. All requests allowed up to 16 output tokens. The document and follow-up IDs also matched the earlier full-replay results. This benchmark covers one document and hardware pair.

Run the [conversation client](../tools/benchmark_qwen4_conversation.py) against the native session. Both contributors need the wider protocol for 16-row handoffs. Build the Linux CPU expert helper from the updated source for the grouped variant. The tested ggml header revision was `afe77e18fadc2e673c6a6299495a443e17378ce4`; the compiled Linux expert library SHA-256 was `538e0f153a8cb113c6f4774a8f9f395527b5b0fcf164cf69b3ca487754d2001f`.

```bash
python tools/benchmark_qwen4_conversation.py --gguf "$MODEL" --url "$SESSION_URL" \
  --ca "$TLS/cert.pem" --api-key-file "$TLS/api.key" --warm --profile-opening \
  --prefill-batch-size 16 --repeats 3 --report opening16.json
```

[Per-trial results, token IDs, source hashes and timing breakdown](results/qwen4-vulkan/opening-prefill.json) · [Earlier conversation replay comparison](qwen4-warm-conversation.md)
