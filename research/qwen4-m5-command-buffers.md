# Qwen4 Metal command buffers on the M5

One 24 GiB Apple M5 ran all 40 layers of Qwen4-35B-A3B Q4_K_M. The control includes the optimized stream mixer, four packed CPU expert threads, shared-expert overlap and reusable staging. Both runtimes used the same weights, prompt token IDs and generated-token histories, with MTP off and a 2,048-token context. [Stream mixer baseline](qwen4-m5-stream-mixer.md) · [Per-step measurements and source hashes](results/qwen4-m5-metal/command-buffers.json).

## Where the extra commits come from

The C executor calls `wgpuQueueSubmit` once for a successful `yg_execute`. On wgpu-native v29.0.1.1, a stack sampled at Metal's `commit` went through `wgpu_hal::metal::Queue::submit`, `wgpu_core::device::queue::Queue::submit` and `wgpuQueueSubmit`. The first submission in the sampled sequence committed four distinct Metal objects. Their driver labels were `PendingWrites`, `Transit`, `Pre Pass` and `Signal`.

Previously the executor rewrote its transient uniform buffer on each compute submission, even when the kernel parameters were identical to the previous token. The stage also submitted attention, mixers and residual updates separately. These boundaries repeatedly incurred wgpu's per-submission work. Metal labels identify command buffers. They do not measure how much useful GPU work each contains.

The optimized executor committed **345 Metal command buffers per greedy decode token**, down from **1,342** (74.3%). Every one of the 30 post-prefill positions produced the same counts, with valid timestamps for every observed buffer. The earlier matched-history llama.cpp Metal trace recorded 42 per token. [Reference trace](qwen4-m5-dual-profile.md).

| Per greedy token | Previous | Uniform reuse only | Uniform reuse + layer batching |
| --- | ---: | ---: | ---: |
| Ygaraty queue submissions | 326 | 326 | 88 |
| Metal commits | 1,342 | 1,059 | 345 |
| GPU maps | 41 | 41 | 41 |

Uniform reuse alone removed 283 Metal commits without changing the number of queue submissions. Combining GPU operations between CPU handoffs then removed another 714.

| Metal command buffer label | Previous | Uniform reuse + layer batching |
| --- | ---: | ---: |
| PendingWrites | 325 | 42 |
| Transit | 326 | 88 |
| Pre Pass | 325 | 87 |
| Signal | 326 | 88 |
| Other labels | 40 | 40 |

The `Transit` and `Signal` counts followed submissions one-for-one in both configurations. llama.cpp's earlier trace used its native Metal graph scheduler with the same CPU expert placement.

## Changes

- The native executor interns identical uniform bytes at immutable, 256-byte-aligned offsets. It uploads newly allocated slots together. After 4,096 distinct bindings it keeps using the cache for hits and sends new values through the existing transient pool. A local Metal test checked 4,200 distinct bindings and their repeated use.
- The layer schedule submits routing with its staging copies. After mapping it submits the shared expert so that GPU work can overlap the CPU experts. It queues the routed CPU result upload, then joins combination, residual, and the next layer's attention and router in one submission. It flushes at stage exits, per-layer observers, resident-expert boundaries and before a layer embedding update. The 40 routed CPU handoffs and final token read still require 41 maps.

## Decode latency and throughput

Each cell gives mean milliseconds per generated token and tokens/s. The same-model test rotated the three Ygaraty implementations across successive positions after warmup. Each saw the same seven greeting and 23 primes positions twice. Model loading, prefill, first-token selection, hashing and Metal tracing were outside these intervals. Rates divide total timed tokens by total wall time.

| Same loaded model | Greeting, ms / tok/s | Primes, ms / tok/s |
| --- | ---: | ---: |
| Previous | 148.9 / 6.72 | 211.9 / 4.72 |
| Uniform reuse | 152.4 / 6.56 | 199.0 / 5.03 |
| Uniform reuse + layer batching | 156.2 / 6.40 | 222.7 / 4.49 |
| llama.cpp Metal, separate reference replay | 64.9 / 15.40 | 48.9 / 20.43 |

Independent Ygaraty processes gave a different timing result. Each build ran both prompts in both orders, except the uniform-only ablation, which ran greeting first once.

| Separate processes | Greeting, ms / tok/s | Primes, ms / tok/s |
| --- | ---: | ---: |
| Previous | 205.8 / 4.86 | 208.4 / 4.80 |
| Uniform reuse | 162.3 / 6.16 | 181.5 / 5.51 |
| Uniform reuse + layer batching | 145.2 / 6.89 | 204.8 / 4.88 |

Wide batching reliably reduced commits. Its latency advantage in separate processes disappeared when the implementations shared one warmed model. In that control the wide schedule took about 5% longer on both prompts. The narrower uniform-reuse schedule improved primes latency by 6.1% and increased greeting latency by 2.4%. The macOS native contributor uses the narrower schedule with packed CPU experts. Add `--cpu-expert-layer-batch` to test wide batching. These short runs leave substantial uncertainty about throughput on other prompts and devices.

## Correctness

Both schedules matched all 248,320 float32 logits byte-for-byte at all eight greeting and 24 primes prediction positions, including the first prediction after prefill. The independent GPU greedy path also reproduced all 32 Ygaraty token IDs. Equality is against the pre-change Ygaraty path. The historical first-token difference from llama.cpp on primes is documented in the [CPU expert comparison](qwen4-cpu-experts.md). The fresh reference replay used the same historical input IDs to time post-prefill positions.

The final source repeated the full-logit and greedy checks. An authenticated HTTPS chat through the regular native contributor returned the eight expected greeting tokens with the default schedule. The benchmark workers and loopback coordinator exited. The run used existing hardware and incurred no rental cost.

## Reproduce

Use the libraries and model from the [M5 setup](qwen4-cpu-experts.md). Run each process serially. Compare the original `all` schedule against `residual-all` in the candidate checkout. Repeat with prompt orders `01` and `10`. The full-vocabulary and normal greedy paths run separately.

```sh
P=tools/webgpu/qwen4_step_profile
PROMPTS=research/results/qwen4-m5-metal/prompts.json
HISTORY=research/results/qwen4-m5-metal/combined-readback.json

deno run --unstable-webgpu --allow-read --allow-ffi \
  tools/webgpu/qwen4_readback_compare.ts "$MANIFEST" "$LIB" "$CPU_LIB" \
  "$PROMPTS" combined 01 residual-all

clang++ -O2 -std=c++17 -fobjc-arc -dynamiclib -framework Foundation \
  -framework Metal -framework QuartzCore "$P/metal_timeline.mm" -o labels.dylib
deno run --unstable-webgpu --allow-read --allow-ffi "$P/profile_replay.ts" \
  "$MANIFEST" "$LIB" "$CPU_LIB" "$PROMPTS" "$HISTORY" \
  metal-labels "$PWD/labels.dylib" residual-all

deno run --unstable-webgpu --allow-read --allow-ffi "$P/rotate_submissions.ts" \
  "$MANIFEST" "$LIB" "$CPU_LIB" "$PROMPTS" "$HISTORY" \
  "file://$BASELINE/ygaraty/backends/webgpu/browser/qwen4_cwgpu.ts"
```
