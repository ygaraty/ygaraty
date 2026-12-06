# Linux n-gram lookup during four warm chats

Keep the 16 MiB decoded-row cache for this workload. Neither cache evicted a row. The largest observed per-chat cache used 5.79 MiB. All 36 warm replies (9,216 generated IDs) and their seed turns matched the saved reference. Three consecutive waves per configuration and uncontrolled OS page-cache residency limit attribution of small throughput differences.

| Linux cache per chat | Aggregate decode (tok/s) | Median TTFT (s) | Median token interval (ms) | Median completion (s) |
| --- | ---: | ---: | ---: | ---: |
| 16 MiB, stock | 15.28 | 2.99 | 260.8 | 69.60 |
| 16 MiB, profiled | 15.11 | 2.99 | 264.4 | 70.45 |
| 64 MiB, profiled | 15.30 | 3.05 | 260.4 | 69.43 |

### Linux lookup measurements

Full follow-up tasks, including the follow-up prompt and decode. The logical and physical read columns use different units.

| Cache | Wave | Mean lookup (ms) | Max lookup (ms) | Lookup share of worker time | Logical row reads (KiB) | Storage reads during lookup (MiB) | All worker storage reads (MiB) | Largest decoded cache per chat (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 MiB | 1 | 0.349 | 4.37 | 0.65% | 1181.8 | 24.6 | 27.5 | 2.37 |
| 16 MiB | 2 | 0.065 | 0.46 | 0.12% | 491.5 | 0.0 | 0.0 | 4.09 |
| 16 MiB | 3 | 0.063 | 0.19 | 0.12% | 478.0 | 0.0 | 0.0 | 5.79 |
| 64 MiB | 1 | 4.008 | 84.57 | 6.98% | 1181.8 | 104.4 | 107.1 | 2.37 |
| 64 MiB | 2 | 0.056 | 0.37 | 0.11% | 491.5 | 0.0 | 0.0 | 4.09 |
| 64 MiB | 3 | 0.018 | 0.05 | 0.03% | 0.0 | 0.0 | 0.0 | 4.09 |


Both profiled configurations requested the same 1.15 MiB of GGUF row payload in their first wave. Storage reads and latency varied substantially. The slower first wave with the larger cache reached 14.24 tok/s and one lookup took 84.57 ms. Because neither cache filled, increasing its capacity could not prevent these first-touch reads. In waves two and three, the Linux worker recorded exactly zero storage bytes in both configurations. Logical misses can still be served from filesystem cache. The cache belongs to each worker chat slot, and requests were launched concurrently without pinning topics to slots between waves.

## Method

The Radeon 680M native worker executed layers 0–27 of Qwen4-35B-A3B Q4_K_M, including the n-gram embedding at layer 1. The M5 executed layers 28–39 and hosted the streaming client and coordinator. Direct traffic from Linux used Wi-Fi. Both used packed CPU experts and the standard 4 ms batch collection window.

Each freshly started service ran three waves. Each wave used four distinct topics, eight-token seed turns, a warm follow-up per chat and 256 generated tokens per follow-up. Every response was checked against the saved stock greedy token IDs before proceeding. The experiment ran the uninstrumented control first, followed by the profiled default and the profiled larger cache. Linux kept its ordinary filesystem page cache between runs. This measures a warm-service workload, with a fresh process-local decoded-row cache at each service launch. [Exact prompts, metrics and token references](qwen4-four-row-decode.md)

The probe read Linux’s per-process storage counter (`read_bytes` in `/proc/self/io`) immediately before and after each n-gram lookup and each worker task. It timed lookups with a monotonic clock, excluding the counter reads. A second timer measured the seek and read of packed GGUF rows on decoded-cache misses. Logical bytes count the requested row payload. Storage bytes count block reads charged to the process during the interval and can include filesystem readahead. These counters do not report SSD hardware latency or identify individual blocks by file.

Coordinator task IDs align the Linux probe with client streaming timestamps. The full-follow-up window includes Linux tasks wholly inside the four concurrent requests, from earliest request start to latest completion. The steady-decode window includes only tasks while all four clients were streaming. Lookup times include hashing, cache handling, row reads and decoding. Worker time is summed across the serialized Linux tasks. Aggregate tok/s excludes the first token of each chat. Per-chat latency figures use medians over 12 replies and aggregate figures use medians over three waves.

The larger-cache test changes only the decoded n-gram cache limit in the Linux worker, from 16 to 64 MiB **per chat**. Entries are allocated on demand. The M5 always ran the original archive. No model files or persistent service settings were changed.

The temporary services and run directories were removed on both machines. No rented resources were used. [Per-wave measurements, per-chat latencies, token ID digests and archive hashes](results/qwen4-vulkan/ngram-lookup.json) · [Linux measurement patch against the stock benchmark archive](results/qwen4-vulkan/ngram-lookup-profile.patch)
