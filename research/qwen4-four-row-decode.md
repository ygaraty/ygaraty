# Four-chat decode on the Linux and M5 Wi-Fi split

Four distinct warm chats reached **15.10 aggregate decode tok/s** with the standard scheduler. Batching all four together and packing their Linux execution reached **13.28 tok/s**, below the 30 tok/s target. The two stages lost their ability to process different chats at the same time.

| Linux collection window | Linux packing | Aggregate decode tok/s (wave range) | TTFT per chat | Decode interval per chat | Completion per chat |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 ms | Off | 15.10 (15.06–15.15) | 3.14 s | 264 ms | 70.48 s |
| 4 ms | On | 15.21 (15.10–15.39) | 3.17 s | 262 ms | 69.90 s |
| 220 ms | Off | 12.82 (12.81–12.88) | 3.08 s | 311 ms | 82.23 s |
| 220 ms | On | 13.28 (12.60–13.41) | 3.06 s | 300 ms | 79.35 s |

The baseline processed a row in 57.1 ms on Linux and 33.6 ms on the M5. An additional 5.0 ms per row elapsed outside Linux worker execution during the stage call. Neither 4 ms run dispatched four rows together during steady decode, so its small difference in throughput cannot be attributed to packing.

Both 220 ms runs dispatched 760 full Linux batches during steady decode. Packing reduced Linux worker time from 49.3 to 48.0 ms per row. Median aggregate throughput rose 3.6% over its matched control, with overlapping wave ranges. However, the two stages had calls in flight simultaneously for 58% of steady decode time in the ordinary baseline and 0% in both full-batch runs. At 48 ms per row, the Linux worker alone would top out around 20.8 tok/s even if every handoff and all M5 work were hidden. The 30 tok/s target requires Linux service time at or below 33.3 ms per output row. The next batch width worth profiling is two, which the normal scheduler already produces while the other stage is busy.

All 48 measured replies reused 37–38 prior tokens and produced exactly 256 tokens each. Across all repetitions and configurations, the four seed sequences and four follow-up sequences matched their respective stock-baseline IDs exactly. This verifies greedy output parity on the tested prompts. Three waves per configuration ran consecutively in the order shown.

## Experiment

Qwen4-35B-A3B Q4_K_M ran with 2,048 tokens per conversation, greedy decoding and MTP off. The Linux Radeon 680M served layers 0–27. The Apple M5 served layers 28–39 and the output head, and hosted the coordinator and streaming client. Linux reached the M5 directly over its Wi-Fi interface. Both native C/wgpu contributors used CPU experts, eight threads on Linux and four on M5.

Each wave opened four separate conversations simultaneously. The topics were planetary geology, ocean navigation, forest ecology and solar astronomy. Each client sent `Name one topic within {topic}.` with an eight-token budget. Once all four answers finished, the clients simultaneously sent `Write 100 numbered paragraphs about {topic}, each with a distinct fact. Start immediately.` with a 256-token budget. The client checked that every follow-up reused conversation state and received 256 output IDs. Each configuration ran three waves against a freshly started service.

The opt-in native contributor flag `--packed-four-row-decode` applies when the contributor receives four aligned decode rows. On Linux it keeps residuals in one GPU buffer, batches normalization and shared-expert work, groups routed CPU expert work when the library supports it, and reads the stage boundary once. Attention, recurrence and positional state remain independent for each chat. The M5 configuration was identical across runs.

The normal scheduler gives each stage up to 4 ms to collect a batch. To exercise the four-row path, a second pair of runs gave Linux up to 220 ms to assemble four rows, dispatching immediately once full. M5 kept its 4 ms window. Compare packing on and off **within the same collection window** to measure its effect. The longer window was an experiment-only coordinator override.

## Measurement

Streamed TTFT measures request start to first visible text. Completion includes the whole request and stream. Per-chat decode latency divides first-to-last visible text time by 255 token intervals. Aggregate decode divides the four chats’ 1,020 intervals by elapsed time from the first visible text in any chat to the last in any chat. Per-chat figures are medians over 12 replies and aggregate figures are medians over three waves.

The coordinator timed every stage call. Stage service time is worker-reported execution time divided by the number of rows processed. The rest of the call includes transport and coordinator overhead. The stage profile includes only calls wholly inside the interval when all four chats were decoding. The stages can overlap across chats.

[Per-chat timings, reference token IDs, stage profiles and archive hashes](results/qwen4-vulkan/four-row-decode.json)
