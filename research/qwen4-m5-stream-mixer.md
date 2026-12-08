# Qwen4 stream mixer on the M5

Qwen4-35B-A3B Q4_K_M on one 24 GiB Apple M5, 40 local layers, 2,048-token context, greedy decoding, MTP off. Both builds used the same four-thread packed CPU experts and [overlapped router schedule](qwen4-m5-decode-step.md). The [earlier profile](qwen4-m5-dual-profile.md) attributed 56% of Metal command-buffer duration to stream-mixer submissions.

## Warm decode

| Comparison | Prompt | Before → after latency | Before → after tok/s | Latency reduction |
| --- | --- | ---: | ---: | ---: |
| Separate processes | Greeting | 277.4 → 156.6 ms/token | 3.60 → 6.39 | 43.6% |
| Separate processes | Primes | 238.7 → 205.2 ms/token | 4.19 → 4.87 | 14.0% |
| Same loaded model | Greeting | 207.3 → 171.4 ms/token | 4.82 → 5.83 | 17.3% |
| Same loaded model | Primes | 257.6 → 212.3 ms/token | 3.88 → 4.71 | 17.6% |

The independent processes ran in baseline, candidate, candidate, baseline order. Each build ran both prompt orders. The rotation kept one model loaded, alternated implementations across positions and reversed the assignment on successive passes. Each implementation saw every timed position twice. Rates use total timed tokens divided by total decode time. The rotation retains weights for both mixer implementations. The two short prompts provide 14 and 46 timed steps per implementation in each comparison. Startup, prefill and first-token selection are outside these intervals.

## Isolated mixer

| Mixer | GPU dispatches per call | Before → after ms/call |
| --- | ---: | ---: |
| Q8_0 attention mixer | 9 → 6 | 0.322 → 0.203 |
| BF16 feed-forward mixer | 9 → 3 | 1.454 → 0.319 |
| BF16 output mixer | 8 → 3 | 0.906 → 0.284 |

Full decode used **1,649 → 1,284 WebGPU compute dispatches/token**. The Metal commit observer recorded **1,342 → 1,342 command buffers/token** across both prompts. The driver baseline is from the prior matched-history profile. The command-buffer count and the compute-dispatch count measure different events.

The isolated test used identical model weights and five deterministic, distinct four-stream inputs per mixer. Each wall-time sample queued 20 mixer calls and waited for completion. Two processes per build ran in reversed order and the first input in each process was excluded from timing. The artifact includes a separate hardware timestamp sample per dispatch; those samples serialize kernels, changing the schedule.

## Implementation and correctness

All mixer layouts normalize the residual streams in a single dispatch using the weight vector for each stream. Supported four-stream BF16 mixers keep the original two-byte weights on the GPU. The down projection computes the activation and the injection rows together. The up projection computes the gates and combines the four normalized streams directly. Both preserve the original 64-lane dot-product reduction order. Other weight layouts use the general projection kernels. The tested checkpoint has 41 BF16 mixers and 40 Q8_0 mixers. Keeping BF16 packed reduces their resident weight buffers by 346,554,368 bytes (330.5 MiB), calculated from the checkpoint tensor sizes.

All 32 full-vocabulary logit arrays matched the baseline SHA-256 digests, and both prompts retained every greedy prediction. The isolated hidden outputs and applicable injection outputs matched byte-for-byte across all five inputs. An HTTPS loopback chat through the regular native contributor reproduced the eight-token greeting. [Per-trial timings, input/output checks and source hashes](results/qwen4-m5-metal/stream-mixer.json).

The fused mixer is selected automatically for eligible tensors. The reported throughput is specific to the M5 and this CPU-expert schedule.

## Reproduce

Use the libraries, model and prompt fixtures from the [M5 setup](qwen4-cpu-experts.md). Run the same command from both checkouts.

```sh
deno run --unstable-webgpu --allow-read --allow-ffi="$LIB,$CPU_LIB" \
  tools/webgpu/qwen4_readback_compare.ts "$MANIFEST" "$LIB" "$CPU_LIB" \
  research/results/qwen4-m5-metal/prompts.json combined 01 all
```

For isolated results, build the timestamp-enabled wrapper with the same wgpu-native SDK and run against each checkout.

```sh
P=tools/webgpu/qwen4_step_profile
cc -O3 -std=c11 -dynamiclib "$P/mixer_times.c" -I"$SDK/include" \
  -L"$SDK/lib" -lwgpu_native -Wl,-rpath,"$SDK/lib" -o mixer.dylib
deno run --unstable-webgpu --allow-read --allow-ffi="$PWD/mixer.dylib" \
  "$P/stream_mixer.ts" "$MANIFEST" "$PWD/mixer.dylib"
```

For the matched-position rotation, point the last argument to the previous checkout’s generated stage module.

```sh
deno run --unstable-webgpu --allow-read --allow-ffi="$LIB,$CPU_LIB" \
  "$P/rotate_mixer.ts" "$MANIFEST" "$LIB" "$CPU_LIB" \
  research/results/qwen4-m5-metal/prompts.json \
  research/results/qwen4-m5-metal/combined-readback.json \
  "$BASELINE/ygaraty/backends/webgpu/browser/qwen4_gpu.mjs"
```
