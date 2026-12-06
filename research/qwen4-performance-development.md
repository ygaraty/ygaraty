# Qwen4 inference performance development

On the Linux Radeon 680M + Apple M5 Wi-Fi split, four distinct warm chats delivered **15.28 aggregate decode tok/s**, with a median **261 ms between tokens per chat** and **69.60 s to finish a 256-token reply**. For interactive latency, the largest measured gain came from retaining conversation state. Median follow-up time to first visible text fell from **43.56 s to 1.08 s** on the document benchmark. [Four-chat measurements](qwen4-ngram-io.md) · [Conversation replay control](qwen4-warm-conversation.md)

## Implementation used for these results

- **Placement and execution.** The text-only Qwen4-35B-A3B Q4_K_M benchmark uses greedy decode, MTP off and 2,048 context positions per chat. Linux executes layers 0–27 with Vulkan and eight packed CPU expert threads. The M5 executes layers 28–39 and the output head with Metal and four CPU expert threads. The native contributors use C/wgpu. Linux sends residual activations over authenticated Wi-Fi, the M5 selects the token, and the coordinator streams visible text. [Native implementation](qwen4-native-contributor.md) · [Placement comparison](qwen4-wifi-placement.md)
- **Memory.** Linux repacks its assigned routed experts into about 11.8 GiB of CPU RAM at startup. Its integrated GPU shares system RAM and retains dense weights and per-chat state in GPU buffers. Seven Linux attention layers each reserve 8 MiB of float32 KV per chat, or 224 MiB for four chats. The M5 owns the other three attention layers. Recurrent state is separate. Linux reads layer 1’s n-gram rows from the local GGUF and caches decoded rows up to 16 MiB per chat. [Expert placement](qwen4-linux-expert-placement.md) · [KV allocation](../ygaraty/backends/webgpu/browser/qwen4_gpu.mts) · [N-gram profile](qwen4-ngram-io.md)
- **Scheduling.** Prefill batches prompt positions, skips intermediate vocabulary projections and can pipeline activation batches between workers. Decode groups ready rows from independent chats, giving each stage up to 4 ms to collect a batch. Each chat retains its own KV, recurrent and n-gram state across compatible turns. Four-row packing is an opt-in contributor experiment. [Prefill](qwen4-opening-under25.md) · [Decode scheduling](qwen4-four-row-decode.md)

## Changes and measured gains

Each row compares its own control and candidate. Hardware, prompt lengths and concurrency differ between rows, so the gains cannot be added.

| Change | Workload | Before → after |
| --- | --- | --- |
| Coalesce Linux Q8 projection reads | 28/12 split, greeting / primes decode | 5.64 → 7.32 / 5.39 → 6.54 tok/s. [Kernel profile](qwen4-vulkan.md) |
| Keep routed experts packed in CPU RAM | Linux alone, greeting / primes decode | 8.03 → 12.10 / 7.29 → 12.07 tok/s. [Expert placement](qwen4-linux-expert-placement.md) |
| Shorten the GPU-to-CPU router wait | M5 alone, greeting / primes decode | 10.41 → 14.29 / 10.38 → 14.96 tok/s. [Metal timeline](qwen4-m5-router-wait.md) |
| Batch prompt work, optimize the stream mixer and recurrence, then fuse recurrent input projections | Linux alone, primes | Across successive experiments, TTFT went from 2.39 s before batched prefill to 1.44 s in the final projection test. That test measured 12.20 tok/s for Ygaraty and 13.92 for llama.cpp Vulkan with matching IDs. [First comparison](qwen4-linux-batched-prefill.md) · [Final comparison](qwen4-linux-recurrent-inputs.md) |
| Pipeline prefill and skip intermediate projections | Two-stage prompt benchmark | Mean TTFT 8.22 → 3.81 s and completion 9.95 → 5.53 s. [Four-way control](qwen4-prefill-four-way.md) |
| Widen prefill and align tail batches | 28/12 split, opening a 1,024-token document | Width-4 control 41.41 → 27.54 s streamed TTFT in the first experiment. Fresh width-16 control 27.82 → 22.48 s with width 32 and aligned tails. [First experiment](qwen4-opening-prefill.md) · [Second experiment](qwen4-opening-under25.md) |
| Reuse state across turns or fork a shared prefix across chats | Document follow-ups / four chats sharing 1,536 tokens | Follow-up TTFT 43.56 → 1.08 s. In the separate cross-chat test, median TTFT 317.67 → 138.73 s. Both matched their replay controls. [Warm turns](qwen4-warm-conversation.md) · [Shared prefixes](qwen4-shared-prefix.md) |
| Rebalance split (20/20 → 16/24), add true 2-row microbatching, and move 30/40 routed MoE layers to GPU | 4 distinct warm chats (256 tok) over Wi-Fi | 11.73–15.28 → **25.40** (20/20 2-row) → **31.95 tok/s** (16/24 hybrid GPU MoE), median ITL 261 → **124.9 ms**, completion 69.60 → **35.06 s**. [Hybrid MoE + MTP + 32K report](qwen4-hybrid-moe-mtp-32k.md) |
| Add native `Q4_0` MTP draft head (`PAIR.Q4_0`) with 2-token verify and PLE rollback | 16/24 single-chat greedy decode (64 tok) over Wi-Fi | 8.57 → **12.94–13.03 tok/s** (+52%, 8.9 ms/draft, 88% acceptance, exact greedy parity). [Hybrid MoE + MTP + 32K report](qwen4-hybrid-moe-mtp-32k.md) |
| Switch KV cache to FP16, add 32K QSA sparse indexer, and default `ygaraty launch qwen4-35B-A3B` to 16/24 @ 32K | Single-chat 32K context over Wi-Fi | Ready in 24.3 s; **11.54 tok/s** short prompt, **10.05 tok/s** on 3,579-tok needle-in-a-haystack with exact recall. [Hybrid MoE + MTP + 32K report](qwen4-hybrid-moe-mtp-32k.md) |

## What still limits decode

The standard four-chat trace measured **57.1 ms of Linux worker execution per output row**, versus **33.6 ms on the M5**. Different chats let the stages work simultaneously. Waiting for all four rows and packing Linux execution reduced Linux time to 48.0 ms per row but eliminated stage overlap. Aggregate throughput fell from 15.10 to 13.28 tok/s. The 30 tok/s target requires Linux service time at or below 33.3 ms per row even with perfect overlap. Two-row Linux decode is the next profile suggested by this trace. [Stage timings and parity](qwen4-four-row-decode.md)

The 64 MiB Linux n-gram cache experiment found zero evictions at either limit. The largest observed cache occupied 5.79 MiB per chat. With the default limit, n-gram lookups consumed 0.12% of Linux worker time in the two repeat waves, with zero physical reads. First-touch storage stalls did occur. These results support retaining 16 MiB for this workload. The trace did not isolate KV bandwidth or attention time as context fills. [Storage measurements](qwen4-ngram-io.md) · [Long-context results](qwen4-long-context.md)
