# Qwen4 router handoffs on one M5

A shorter router-readback wait saved about 22 ms/token after the GPU finished its work. The native contributor's default schedule reached 14.29 tok/s on greeting and 14.96 on primes, up from 10.41 and 10.38 on the same loaded model.

This experiment profiles the [wide-batch result](qwen4-m5-command-buffers.md) with one 24 GiB Apple M5, all 40 layers of Qwen4-35B-A3B Q4_K_M, four CPU expert threads, greedy decoding and MTP off. Both schedules reuse immutable uniforms. Narrow batching submits intermediate attention and mixer work as the host encodes subsequent operations. Wide batching holds that work through the next router copy.

## What batching changed

The earlier 74% commit reduction was relative to the original 1,342-commit executor. Relative to uniform reuse, wide batching goes from 1,059 to 345 Metal commits. All three still have 40 serial dependencies on CPU-routed experts per token.

| Primes, instrumented mean ms/token | Uniform reuse | Wide batching |
| --- | ---: | ---: |
| Host work outside maps and packed CPU experts | 53.4 | 35.2 |
| Metal execution overlapping that host work | 16.2 | 1.8 |
| Host inside the 40 router maps | 91.3 | 92.8 |
| Metal execution overlapping those maps | 55.0 | 53.5 |
| Host inside packed CPU experts | 52.6 | 49.7 |
| Host inside the final token map | 11.1 | 11.6 |

Coalescing submissions reduced host work and also removed opportunities to start GPU work early. The earlier roughly 5% slowdown did not repeat consistently. In this first instrumented run, wide batching finished primes in 189.3 ms/token and uniform reuse in 208.4. The router maps were the largest host phase in both. Each map interval includes waiting for the GPU and waiting for the host to observe completion.

Two scheduling experiments moved the shared expert ahead of the map and waited for the router submission by its queue index. One also submitted attention earlier. In both, essentially zero measured GPU execution overlapped the packed CPU call on primes, down from 8.8 ms/token for ordinary wide batching in that trace. In the separate uninstrumented rotation they ran primes at 4.73 and 4.92 tok/s, respectively, versus 5.17 for uniform reuse and 5.26 for ordinary wide batching. Neither scheduling experiment was selected.

## The completion wait

In the pinned arm64 wgpu-native v29.0.1.1 library, the Metal device's blocking fence loop passes 1,000,000 ns to the thread sleep call between checks. The M5 library's SHA-256 matched the inspected binary. A staging copy can finish during that sleep. The change requests a nonblocking device poll, then yields for 50 µs between checks for up to 4 ms before falling back to the existing blocking wait. The timer is a requested sleep interval. The OS controls the actual wakeup. Longer-running kernels retain a blocking fallback. Power consumption was not measured.

The paired wide-batch trace isolated the completion delay. Both paths committed exactly 345 Metal buffers and performed 41 maps at every timed position. Every command buffer had valid GPU timestamps.

| Across 40 router maps, ms/token | Greeting, blocking → short wait | Primes, blocking → short wait |
| --- | ---: | ---: |
| Host inside router maps | 62.26 → 38.95 | 61.61 → 40.03 |
| GPU execution during those maps | 32.04 → 31.28 | 31.47 → 32.08 |
| Last overlapping GPU work to map return | **25.96 → 4.06** | **25.76 → 3.84** |

The old completion tail averaged about 0.65 ms per layer. With the new wait it averaged about 0.10 ms. On primes, almost all of the reduction in map time came after GPU execution had finished. This separates notification latency from the cost of computing the router inputs and copying the 9 KiB payload.

## Decode throughput

| Uninstrumented schedule | Greeting ms/token | Greeting tok/s | Primes ms/token | Primes tok/s |
| --- | ---: | ---: | ---: | ---: |
| Uniform reuse | 96.07 | 10.41 | 96.38 | 10.38 |
| Wide batching | 98.13 | 10.19 | 95.53 | 10.47 |
| Uniform reuse + bounded wait | **69.96** | **14.29** | **66.85** | **14.96** |
| Wide batching + bounded wait | 77.08 | 12.97 | 73.23 | 13.66 |

The bounded wait improved both batching strategies. Relative to the existing uniform-reuse baseline, the new narrow default increased throughput by 37% on greeting and 44% on primes. Wide batching with the fix gained 25% and 32% against that same baseline. The absolute rates varied across loaded processes, so the four values for each prompt come from one interleaved timing run.

The macOS native contributor uses the bounded wait for packed CPU experts when its C/wgpu library provides `yg_map_handoff`. Existing libraries use the original map. Rebuild the library to pick up the fix. Narrow batching remains the default, with `--cpu-expert-layer-batch` available for wide batching.

A final paired trace enabled the fix on both widths. On primes, the 40 maps spent 0.73 ms before the first overlapping GPU interval with narrow batching and 4.04 ms with wide batching. GPU execution inside those maps was nearly equal at 29.4 and 29.5 ms. Wide batching therefore shifted about 3 ms onto the front of the waits. Total instrumented token times were nearly tied in this run. The trace establishes the lost overlap, while the size of the end-to-end throughput difference varies across runs.

## Correctness and isolated control

Both new schedules matched the pre-change uniform-reuse SHA-256 digest of all 248,320 float32 logits at each of the 32 predictions. Independent GPU greedy runs matched all eight greeting and 24 primes IDs. This parity is with Ygaraty's previous implementation. An authenticated HTTPS chat using the regular native contributor, rebuilt library and wide-batch flag also returned the expected eight greeting tokens. The run used existing hardware and incurred no rental cost.

An isolated M5 test repeatedly copied the same resident scores and hidden state into reusable staging and checked all 2,304 floats. Mean copy-and-map time fell from 1.540 to 0.256 ms over 160 reads per mode. The full model performs more GPU work before each map. Its completion-tail measurements above quantify the saving that carried over to decode.

## Method

The timeline probe records host transitions on the same monotonic time base as Metal command-buffer timestamps. It intersects the union of observed GPU intervals with four mutually exclusive host phases. GPU and host columns overlap. The router completion tail runs from the last observed GPU interval overlapping a router map to the host leaving that map. Maps with no overlapping intervals are recorded separately.

Uninstrumented timing rotates schedules on one loaded model across successive generated-token positions and reverses prompt order across passes. Each schedule sees all seven greeting and 23 primes post-prefill positions twice. Throughput divides timed tokens by total decode wall time. Prefill, model loading and logit hashing are excluded. [Per-step timings, logit digests and source hashes](results/qwen4-m5-metal/router-wait.json).

## Reproduce

Use the libraries, prompts and history from the [M5 setup](qwen4-m5-command-buffers.md). Rebuild the C executor with the pinned wgpu-native SDK. For the uninstrumented rotation and full-logit replay, run the following from the checkout.

```sh
P=tools/webgpu/qwen4_step_profile
cc -std=c11 -O3 -dynamiclib ygaraty/backends/native/c_webgpu.c \
  -I"$SDK/include" -L"$SDK/lib" -lwgpu_native -Wl,-rpath,"$SDK/lib" -o worker.dylib
deno run --unstable-webgpu --allow-read --allow-ffi "$P/rotate_handoffs.ts" \
  "$MANIFEST" "$PWD/worker.dylib" "$CPU_LIB" "$PROMPTS" "$HISTORY" \
  all,residual-all,short-wide,short-uniform
deno run --unstable-webgpu --allow-read --allow-ffi tools/webgpu/qwen4_readback_compare.ts \
  "$MANIFEST" "$PWD/worker.dylib" "$CPU_LIB" "$PROMPTS" combined 01 short-wide
```

For the synchronized timeline, compile the sampler and wrapper and pass both to the same rotation.

```sh
clang++ -O2 -std=c++17 -fobjc-arc -dynamiclib -framework Foundation \
  -framework Metal -framework QuartzCore "$P/metal_timeline.mm" -o "$PWD/clock.dylib"
cc -std=c11 -O3 -dynamiclib "$P/handoff_phases.c" "$PWD/clock.dylib" \
  -I"$SDK/include" -L"$SDK/lib" -lwgpu_native -Wl,-rpath,"$SDK/lib" -o probe.dylib
deno run --unstable-webgpu --allow-read --allow-ffi "$P/rotate_handoffs.ts" \
  "$MANIFEST" "$PWD/probe.dylib" "$CPU_LIB" "$PROMPTS" "$HISTORY" \
  residual-all,short-wide "$PWD/clock.dylib"
```
