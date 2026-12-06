# Linux Qwen4 decode with packed CPU experts

On these prompts the largest avoidable cost on the Radeon 680M was streaming selected expert weights from the GGUF into GPU buffers. Moving the routed Q4_K experts into a reusable ggml CPU graph eliminated those uploads. The GPU still computes the router, shared expert, attention, recurrent layers and output head. Linux used a Ryzen 9 PRO 6950H with eight physical cores.

## Warm single-chat service results

| Runtime | Greeting tok/s | Completion | Primes tok/s | Completion |
| --- | ---: | ---: | ---: | ---: |
| Ygaraty Linux, GPU experts | 8.03 | 4.74 s | 7.29 | 7.49 s |
| Ygaraty Linux, 8 CPU threads | 12.10 | 2.76 s | 12.07 | 4.30 s |
| llama.cpp Linux Vulkan, 4 CPU threads | 13.77 | 1.08 s | 13.86 | 2.25 s |
| Linux + M5, Linux GPU experts | 7.74 | 3.68 s | 6.93 | 6.47 s |
| Linux + M5, Linux 8 CPU threads | 8.49 | 2.70 s | 8.34 | 4.81 s |

The previous 28/12 Wi-Fi report recorded 7.32 tok/s and 3.78 s for greeting, and 6.54 tok/s and 6.75 s for primes. The fresh GPU-expert control above uses the same placement. [Earlier timing](qwen4-vulkan.md).

Linux served all 40 layers for the first three rows. The Wi-Fi runs put layers 0–27 on Linux and 28–39 plus the output head on M5. M5 used four CPU expert threads throughout. The GPU-expert control includes the [previous Radeon Q8 optimization](qwen4-vulkan.md) and a 2 GiB expert cache on Linux. Packed experts need 432 MiB per assigned layer, or 16.9 GiB for 40 layers and 11.8 GiB for 28, plus the rest of the model and runtime. Repacking takes place on worker startup.

## Where a decode step goes

An instrumented full-model run drained the Vulkan queue at named boundaries. The table shows milliseconds for the first decode step after each prompt, averaged across greeting and primes. Ygaraty uses the warmed samples with four CPU threads and the narrow overlap schedule in this diagnostic. llama.cpp uses the mean of two warmed graph-boundary traces per prompt. Boundaries differ slightly and synchronization adds overhead. Use the uninstrumented service table for throughput.

| Stage | Ygaraty GPU experts | Ygaraty packed CPU experts | llama.cpp Vulkan + CPU |
| --- | ---: | ---: | ---: |
| Stream mixers | 21.2 | 20.5 | 21.9 |
| Attention and recurrent layers | 36.9 | 36.8 | 32.6 |
| Routed experts and router handoff | 84.9 | 27.1 | 25.0 |
| Shared expert | 7.9 | 7.7 | 4.2 |
| N-gram embedding update | 0.7 | 0.6 | included in other intervals |
| Output projection, residuals and remaining work | 19.4 | 16.8 | 10.6 |

The llama.cpp mixer interval includes graph entry. Ygaraty’s remaining-work interval includes submitting the output projection. Both traces include residual work at their respective boundaries. The measurements file retains each llama.cpp layer boundary, Ygaraty per-layer host times and counters for every sampled decode.

## Sleep and synchronization audit

- The short `nanosleep` in the C readback path is compiled only on Apple. Linux blocks in `wgpuDevicePoll` while the queue runs. The HTTPS coordinator’s condition waits are notified when work or a response arrives. The CPU helper requests an idle worker pool between compute graphs.
- A separate Linux probe waited for GPU completion immediately before each map. Across 30 full-model GPU-expert decode steps, the 40 router fences together averaged 53.3 ms/token. Mapping all 40 buffers after the fence took 0.23 ms/token. The final output fence averaged 9.2 ms and the ready token map 0.01 ms. This diagnostic intentionally serializes execution.
- On primes the 2 GiB cache still uploaded about 171 MiB of routed weights per warm decode token. CPU placement reduced that counter to zero. On the full model, the GPU-expert path submitted 646 batches per decode token. The wide CPU handoff schedule cut this to 88, but its four-thread decode rate was similar to the ordinary four-thread CPU path. A fused GPU gate/up kernel combined with attention batching preserved tokens and failed to improve either prompt. The aligned Q8 load experiment produced identical projection outputs and mixed timing results. Neither candidate is enabled.

## Threading and the remaining gap

| Linux executor, no HTTP | Greeting tok/s | Primes tok/s |
| --- | ---: | ---: |
| GPU experts | 8.14 | 7.31 |
| 2 CPU threads | 10.52 | 10.60 |
| 4 CPU threads | 11.86 | 11.88 |
| 8 CPU threads | 12.29 | 12.23 |
| 4 threads, narrow overlap | 11.61 | 11.61 |
| 4 threads, wide overlap | 11.82 | 11.83 |

The reference has a larger advantage during prefill. Ygaraty’s direct eight-thread run spent 2.16 s on the 30-token greeting and 2.36 s on the 33-token primes prompt. llama.cpp reported 0.56 s and 0.58 s respectively. The native Ygaraty scheduler advances prompt positions individually. Batched prefill is the next experiment for reducing completion time.

## Run on Linux

Use the shared ggml CPU libraries built with CPU repacking from the pinned llama.cpp revision. Here `LLAMA` is the Linux llama.cpp source directory, `GGML_LIB` is its build’s library directory and `DEST` is the desired installation directory. Run from the Ygaraty checkout.

```sh
mkdir -p "$DEST"
cp -L "$GGML_LIB/libggml-cpu.so.1" "$GGML_LIB/libggml-base.so.1" "$DEST/"
c++ -O3 -std=c++17 -fPIC -shared ygaraty/backends/native/qwen4_cpu_experts.cpp \
  -I"$LLAMA/ggml/include" -L"$GGML_LIB" -Wl,-z,defs '-Wl,-rpath,$ORIGIN' \
  -lggml-cpu -lggml-base -o "$DEST/libqwen4-experts.so"
```

Append `--cpu-expert-library "$DEST/libqwen4-experts.so" --cpu-expert-threads 8` to the Linux native contributor command. Supplying the library selects CPU-resident experts. The thread count defaults to four and accepts 1–64.

## Protocol and limits

Qwen4-35B-A3B Q4_K_M was text-only, greedy, MTP off, context 2,048. Each service process ran greeting, primes, primes, greeting, greeting, primes. The first two requests warmed the process. Decode throughput pools seven or 23 post-prefill tokens over decode duration. Completion is mean client wall time, excluding server and worker startup. Each configuration supplied two warm requests per prompt, or four for the optimized Wi-Fi pair across two fresh sessions. These are short, repeated chats.

The pinned llama.cpp server used Vulkan, four CPU threads, CPU experts, float32 KV, explicit mmap, lazy n-gram reads, and ordinary host memory. Its automatic load mode exceeded the integrated GPU’s memory budget. The optional Vulkan performance logger asserted in a separate diagnostic. The reference stage measurements above use the successful graph callback traces. All measured service configurations returned the same eight greeting and 24 primes IDs as the saved Ygaraty reference. Full-vocabulary logit equivalence was outside this test.

[Raw measurements, source hashes and reference revision](results/qwen4-vulkan/linux-expert-placement.json) · [Contributor setup](../docs/qwen4.md).
