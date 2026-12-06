# CPU-resident packed Qwen4 experts on one M5

This experiment changes placement for the eight selected experts per layer. Ygaraty computes router scores on GPU and selects expert IDs on the host as before. It reads the 2,048-element layer input back once, runs gate, up, SwiGLU, down and the weighted sum on CPU, and writes the result back to the GPU. The shared expert, attention and output head use the existing GPU path.

The optional library repacks the three Q4_K expert tensors for each assigned layer into ggml CPU_REPACK buffers at startup. It keeps one graph per layer and one four-thread pool for the worker. All 40 layers require 16.875 GiB of packed expert storage, in addition to the GPU tensors, KV and recurrent state, executable and operating system. Weights stay allocated across conversation resets. Setup time is outside the decode measurements.

## Results

CPU placement was slower on the 24 GiB M5 with Qwen4-35B-A3B Q4_K_M, context 2048 and MTP off. Both Ygaraty modes ran on this machine with the same preceding tokens. Decode excludes prompt processing and first-token selection. Each cell below is the second request for that prompt in a four-request process (greeting, primes, primes, greeting). Short runs and uncontrolled file caches limit timing precision.

| Fixed-history decode | Native GPU experts (2 GiB cache) | CPU-resident packed experts | GPU / CPU ms per step |
| --- | ---: | ---: | ---: |
| Greeting, 7 timed steps | 3.77 tok/s | 2.86 tok/s | 265 / 350 |
| Primes, 23 timed steps | 4.37 tok/s | 2.73 tok/s | 229 / 367 |

The corrected GPU and CPU versions of the complete layer-0 MoE block took **5.46 ms and 6.58 ms** per input on their respective second passes. Both include routing, the shared expert, and a synchronized read of the output. This comparison used the same 33 layer inputs; cache initialization and the first pass are recorded separately. Whole-model GPU timings use the default GPU arithmetic.

With llama.cpp's exact layer inputs, eight expert IDs and weights, the CPU routed output matched the independently captured reference contributions to **6.54e-8 relative L2** across all 33 positions. Against the corrected GPU block including the shared expert, worst per-position relative L2 was **2.68e-4**. Full-model fixed-history predictions matched all 8 greeting choices and 23/24 primes choices. The first primes token remained 760 (**The**) instead of 8160 (**Here**).

This placement removes expert weight uploads and adds a synchronized activation readback at each of the 40 layers. The isolated block time and the full-model measurements both favor the existing GPU path here. They do not attribute the entire gap to readbacks. CPU placement remains opt-in.

A separate single-worker HTTPS loopback session exercised the normal `ygaraty contribute --runtime native --cpu-expert-library` entry point on the M5. Its OpenAI-compatible chat response matched all eight reference greeting tokens. The coordinator and contributor exited after the request. [Raw timings, generated token IDs, source hashes and session check](results/qwen4-m5-metal/cpu-resident-experts.json).

## Reproduction

Use an arm64 macOS Release build of llama.cpp at commit `7a7142b20f012d06e9a351e3ab0bc9b6553b9475` with shared ggml libraries and CPU repacking enabled. Build from the Ygaraty checkout with `LLAMA` set to the absolute path to that checkout of llama.cpp.

```sh
c++ -O3 -std=c++17 -dynamiclib ygaraty/backends/native/qwen4_cpu_experts.cpp \
  -I"$LLAMA/ggml/include" -L"$LLAMA/build/bin" \
  -Wl,-rpath,"$LLAMA/build/bin" -lggml -lggml-cpu -lggml-base \
  -o libqwen4_cpu_experts.dylib
export CPU_EXPERT_LIBRARY="$PWD/libqwen4_cpu_experts.dylib"
```

Append `--cpu-expert-library "$CPU_EXPERT_LIBRARY"` to the [Qwen4 native contributor command](../docs/qwen4.md). The benchmark loads the same stage directly on a single M5. For the raw token inputs and reference responses, use the [Metal experiment fixtures](results/qwen4-m5-metal/).

```sh
deno run --unstable-webgpu --allow-read --allow-write=. \
  --allow-ffi="$LIB,$CPU_EXPERT_LIBRARY" tools/webgpu/qwen4_metal_compare.ts \
  "$MANIFEST" "$LIB" prompts.json ref-repeat.json cpu-experts cpu.json \
  "$CPU_EXPERT_LIBRARY" --replay
```

Use `baseline` with `--replay` for the GPU control. Omit `--replay` to generate freely. For isolated block measurements, capture layer 0 with the [expert trace instructions](qwen4-m5-metal.md) and run:

```sh
deno run --unstable-webgpu --allow-read --allow-ffi="$LIB,$CPU_EXPERT_LIBRARY" \
  tools/webgpu/qwen4_cpu_block_check.ts "$MANIFEST" "$LIB" \
  "$CPU_EXPERT_LIBRARY" expert-trace
```
