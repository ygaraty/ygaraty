# Where one Qwen4 decode step spends time on the M5

## Workload

One 24 GiB Apple M5, all 40 layers local, Qwen4-35B-A3B Q4_K_M, MTP off, context 2048. Each repetition resets the model state, processes the same 30 greeting prompt IDs, verifies token 9419 (“Hello”), feeds it back, and times selection of the next token, 0 (“!”). Prompt processing, loading and network transport are outside that interval. Both Ygaraty placements use C/wgpu, fast Q8 kernels and the same output head. The CPU placement uses the four-thread CPU_REPACK library. The GPU placement uses the default expert arithmetic and a 2 GiB expert cache.

## Measurements

On this step the ordinary CPU expert computation accounts for only part of the gap. The clearest avoidable cost is a second GPU-to-host map in every Ygaraty CPU-expert layer. The activation is already ready after the preceding router-score read, yet fetching it costs about 62–65 ms per token.

| Control path | Median step | Warm observations |
| --- | ---: | --- |
| llama.cpp probe, normal graph | 62.6 ms | 52.4–64.8 ms (3) |
| Original llama-server | 57.3 ms | 54.5–84.5 ms (4) |
| Ygaraty, GPU experts | 215.2 ms | 183.7–245.9 ms (3) |
| Ygaraty, CPU experts | 243.0 ms | 184.0–256.1 ms (3) |

**Where the ordinary schedule spends time.** llama.cpp submitted 41 CPU subgraphs (one embedding gather and 40 expert graphs) and 41 Metal subgraphs. The 40 CPU expert graphs took **9.9 and 26.6 ms** in the two natural-timing trials. Metal graph calls took **1.8 and 2.2 ms** on the host. The 180 explicit Metal synchronizations took **53.9 and 50.2 ms** in total. In each trial only 41 exceeded 0.1 ms. This counts ggml backend calls, not individual Metal kernels.

Ygaraty’s CPU placement issued **366 queue submissions, 81 maps and 1,649 bindings** in each natural trial. The 40 packed CPU calls, including the weighted sum and FFI overhead, took **21.1–36.4 ms**. Its map calls took **143–275 ms**, including pending GPU work; the range spans two trials. The GPU placement issued **646 submissions, 41 maps and 3,249 bindings**, missing on 264 expert matrices and uploading 148.5 MiB. Its maps took **69 ms** in both natural trials. These host durations overlap device execution and use different APIs across engines.

**Readback isolation.** The CPU placement makes two consecutive reads per layer: 1 KiB of router scores, then 8 KiB of hidden activations. Ordinary score reads took 137–250 ms summed over 40 layers. The following activation reads took 61.9–65.4 ms. To see whether the second read was waiting for earlier computation, we explicitly drained the queue just before each read. For the 40 activation reads combined, the drain took **0.09–0.19 ms**, then the reads still took **62.3–64.5 ms**. The C/wgpu reader allocates a staging buffer, submits a copy, maps and polls it, copies to host memory, and releases it. This result measures that path collectively. It does not identify a particular driver call as the cause.

**Phase localization.** Median wall milliseconds across six warm reference trials and three warm trials per Ygaraty placement. These measurements add GPU barriers and substantially inflate the totals.

| Synchronized interval | llama.cpp | Ygaraty CPU experts | Ygaraty GPU experts |
| --- | ---: | ---: | ---: |
| Recurrent and full attention | 30.8 | 92.0 | 97.2 |
| Routing, selected experts and combine | 35.7 | 207.9 | 331.1 |
| Shared expert through final addition | 10.3 | 69.1 | 72.3 |
| Vocabulary projection | 4.4 | 18.0 | 18.8 |
| Stream mixers, residuals, PLE and other measured intervals | 35.2 | 335.2 | 342.0 |
| Complete step with phase barriers | 117.3 | 714.0 | 863.0 |

The routed region and stream-mixing regions deserve separate investigation. Their fenced timings include the cost of the fences; those timings cannot establish how many milliseconds either region contributed under normal scheduling. The readback diagnostic gives a more specific next experiment: copy the router scores and hidden activation into one 9 KiB staging buffer and map once per CPU-expert layer. Check for 41 maps per token instead of 81, identical outputs, and a lower *uninstrumented* decode time. The 62–65 ms spent in the second reads is a target, not a predicted speedup.

## Method and reproduction

The controls use the pinned llama.cpp Release build and the same CPU-expert placement as the [single-M5 benchmark](qwen4-m5-metal.md). The reference probe includes logits availability and greedy selection; the stock server control reports `predicted_ms` for exactly one post-prefill step. The native controls end at GPU greedy-token readback. The profile runs were serial. Frequency, thermals and filesystem caches were uncontrolled. A single token position does not establish a sustained generation rate.

The instrumentation has three levels.

- **Natural scheduling.** Timers wrap the normal ggml graph calls and explicit synchronization without adding barriers. The graph layout was logged on a separate trial. Ygaraty records its normal submission and map counters and times the call into the packed CPU expert library. Metal graph-call time primarily measures host submission; GPU work can finish during a later wait. Ygaraty's map time includes waiting for prior GPU work and copying the result.
- **Synchronized phases.** The reference callback stops at named tensor boundaries. Ygaraty drains its GPU queue around corresponding operations. Routed time includes routing and combination. Shared time includes the shared expert and final addition. Scheduled graph order can move work across boundaries, including PLE projections near the first shared-expert interval. The output interval on Ygaraty also includes greedy selection. “Other” includes stream mixing, residual updates, PLE and surrounding work. Extra barriers change the schedule. These rows compare instrumented phases; they cannot be added to the control times to attribute the production gap.
- **Readbacks.** The ordinary diagnostic records which read call blocks. A separate diagnostic first drains the queue, then measures the staging copy, map and host read. This deliberately shifts work between timers and tests whether GPU work was already pending at that boundary.

Use [the CPU expert build instructions](qwen4-cpu-experts.md) and [the pinned model and prompt IDs](qwen4-m5-metal.md). From a Ygaraty checkout on macOS, set `LLAMA` to the llama.cpp checkout with its Makefile Release build and `compile_commands.json` (`CMAKE_EXPORT_COMPILE_COMMANDS=ON`). Set `MODEL` to the first GGUF shard, `MANIFEST` to the local JSON manifest, and `LIB` and `CPU_LIB` to the two native libraries. Use a fresh output directory.

```sh
P=tools/webgpu/qwen4_step_profile
D="$PWD/step-profile"
mkdir -p "$D"
python3 -c 'import json;from pathlib import Path;p=Path("research/results/qwen4-m5-metal/prompts.json");print(*json.loads(p.read_text())[0],9419)' > "$D/ids"
python3 "$P/build_probe.py" "$LLAMA" "$D/build"
for mode in natural sections; do
  "$D/build/decode" "$MODEL" "$D/ids" "$mode" > "$D/$mode.jsonl" 2> "$D/$mode.log" || exit 1
done
for mode in cpu gpu; do
  deno run --unstable-webgpu --allow-read --allow-ffi="$LIB,$CPU_LIB" \
    "$P/worker.ts" "$MANIFEST" "$LIB" "$D/ids" "$mode" "$CPU_LIB" > "$D/$mode.jsonl" || exit 1
done
for mode in gpu cpu; do
  deno run --unstable-webgpu --allow-read --allow-ffi="$LIB,$CPU_LIB" \
    "$P/worker.ts" "$MANIFEST" "$LIB" "$D/ids" "$mode" "$CPU_LIB" --plain > "$D/$mode-control.jsonl" || exit 1
done
python3 "$P/server_control.py" "$LLAMA/build/bin/llama-server" "$MODEL" "$D/ids" \
  "$D/stock-server.log" 19851 > "$D/stock-server.jsonl"
python3 "$P/collect.py" "$D" "$D/results.json"
```

The profiling build relinks a separate ggml-base library from the original build's objects. It adds timers only to that copy. [Per-trial results](results/qwen4-m5-metal/decode-step.json).

## Combined router and activation readback

The native CPU-expert path now copies both GPU buffers into one staging buffer, submits the two copies together, and maps the 9 KiB result once. The CPU takes two views of that result for routing and expert execution. For a 40-layer generation step, the expected map count is 40 layer reads plus the final token or logits read.

We compared two isolated checkouts on the same M5 with the same three Q4_K_M shards, native C/wgpu library, four-thread packed CPU expert library, 2,048-token context, greedy selection and MTP off. Four serial processes ran in baseline, combined, combined, baseline order. The first pair ran greeting then primes; the second pair reversed the prompt order. Each process generated both continuations twice with a conversation reset before every request. The first pass captured all 248,320 float32 logits at every prediction, including the final prompt projection. The second pass used ordinary GPU greedy selection and measured each post-prefill decode step. Each reported rate uses total timed steps divided by total decode seconds.

| Prompt | Separate reads | Combined read | Decode speed | Latency reduction |
| --- | ---: | ---: | ---: | ---: |
| Greeting | 354.6 ms/token | 255.5 ms/token | 2.82 → 3.91 tok/s | 28.0% |
| Primes | 375.7 ms/token | 253.1 ms/token | 2.66 → 3.95 tok/s | 32.6% |

Map count fell from **81 to 41** at every measured prediction for both prompts. The SHA-256 digests of the full float32 logit arrays matched at all eight greeting positions and all 24 primes positions in both repeats. Greedy token IDs from ordinary generation also matched. This establishes parity with the previous Ygaraty CPU-expert path, including its previously observed first primes token (760).

The greeting rate pools 14 timed steps per build and the primes rate pools 46. These are warm decode measurements on one M5; startup and time to first token are outside the timed interval. [Individual step timings, map counts, tokens and logit digests](results/qwen4-m5-metal/combined-readback.json).

For reproduction, run the [comparison harness](../tools/webgpu/qwen4_readback_compare.ts) from each checkout using the corresponding readback implementation. Use the same libraries and [raw prompt IDs](results/qwen4-m5-metal/prompts.json) for both. The last two arguments select the expected map count and prompt order.

```sh
deno run --unstable-webgpu --allow-read --allow-ffi="$LIB,$CPU_LIB" \
  tools/webgpu/qwen4_readback_compare.ts "$MANIFEST" "$LIB" "$CPU_LIB" \
  research/results/qwen4-m5-metal/prompts.json combined 01
```

## CPU/GPU scheduling on one M5

We compared three ways to shorten the handoff between the Metal GPU and the four-thread packed CPU experts on Qwen4-35B-A3B Q4_K_M. The current native control reads router scores and activations in one map per layer. All runs used the same 40 layers, 2,048-token context and MTP off. Model loading, prompt processing and first-token selection are outside the throughput interval.

- **Overlap.** Submit the GPU shared expert immediately after the router map returns, run the routed experts on CPU and join their outputs on GPU. The native map polls the whole device, so submitting the shared expert before that map can serialize the branches. Scheduling them independently adds a separate submission to combine their outputs.
- **Staging reuse.** Keep one 9 KiB staging buffer per executor for the combined router read. Each synchronous map is unmapped before reuse.
- **Submission batching.** The narrow batch appends the two readback copies to the router dispatch. The layer batch also includes the attention mixer, attention or recurrent kernels, residual update and feed-forward mixer. It ends at the first CPU dependency, when router scores and hidden activations must be available.
- **Metal shared buffers.** A separate layer-zero prototype reads GPU-produced scores and activations directly from an MTLBuffer and writes the packed CPU expert result to another shared buffer. Both Metal paths use the real router weights, eight selected experts, four-thread packed library and 33 captured hidden states. The GPU consumes the CPU output in a residual add. The control explicitly blits through private storage in both directions. CPU and GPU synchronization and ggml's internal input copy are present in both. The prototype covers the routed branch and this consumer only.

| Schedule | Submissions/token | Greeting ms/token | Greeting tok/s | Primes ms/token | Primes tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current CPU-expert path | 326 | 276.6 | 3.62 | 257.5 | 3.88 |
| Shared-expert overlap | 366 | 192.0 | 5.21 | 264.0 | 3.79 |
| Reusable staging | 326 | 295.3 | 3.39 | 276.5 | 3.62 |
| Router + copies in one submission | 286 | 212.1 | 4.71 | 265.6 | 3.76 |
| Router batch + overlap + reuse | 326 | 214.3 | 4.67 | 216.1 | 4.63 |
| Attention through router in one submission | 126 | 249.4 | 4.01 | 330.6 | 3.02 |
| Layer batch + overlap + reuse | 166 | 339.9 | 2.94 | 343.7 | 2.91 |
| llama.cpp Metal, fixed history | — | 51.1 | 19.58 | 56.5 | 17.70 |

Every full-model Ygaraty schedule made 41 maps per prediction and matched the previous CPU path byte-for-byte on all eight greeting and 24 primes full-vocabulary logit arrays. Ordinary greedy outputs also matched at every position. Each Ygaraty cell pools two runs with reversed prompt order, totaling 14 greeting and 46 primes timed steps. The llama.cpp control consumed the same Ygaraty-generated histories, even where free generation would choose a different token. It used the existing pinned Metal build, four CPU threads and two measured repeats after warmup.

A final control after the layer-batch trials reached 4.03 and 3.33 tok/s on greeting and primes. Trial order, memory pressure and thermals can affect short runs. The first overlap pilot submitted the shared expert before the whole-device map fence. Its timings are preserved separately and excluded from the overlap row.

### How much CPU work overlaps the GPU

On the first post-prefill greeting step after warmup, the observer measured 14.5 ms summed over 40 ordinary CPU calls, of which at least 14.2 ms elapsed after the GPU queue drained. With shared-expert overlap these figures were 42.3 ms and 2.3 ms. The first control encountered a 393 ms CPU interval and is retained as cold. This leaves one warm control and two overlap observations. These are separate instrumented measurements. Each overlap step adds 40 GPU submissions if batching is disabled.

### Direct access on one layer

| Scope | Staged ms/step | Shared ms/step |
| --- | ---: | ---: |
| Standalone Metal routed branch, 33 inputs | 0.756 | 0.738 |
| Complete Ygaraty layer zero, greeting | 3.669 | 3.866 |
| Complete Ygaraty layer zero, primes | 5.365 | 5.088 |

The standalone Metal comparison matched all output floats at all 33 captured positions; the first staged/shared pair warmed up. A first complete-layer pilot showed a slow initial staged trial. We repeated the test with an explicit warmup for each placement before four measured trials. The full layer comparison matched all 8,192 output floats at each of the 30 post-prefill positions. These are layer timings. A full-model tokens/s rate cannot be derived by multiplying them by 40. [Per-trial measurements, source hashes and control results](results/qwen4-m5-metal/cpu-handoff-schedules.json).

### Same-process timing control

We also kept one full model loaded, warmed both prompts and rotated all seven schedules across successive steps. Seven passes assign every schedule exactly once to every one of the 30 post-prefill positions. Each prediction had to match the pinned continuation. This controls for run-order drift across separate worker processes.

| Schedule | Greeting ms/token | Greeting tok/s | Primes ms/token | Primes tok/s |
| --- | ---: | ---: | ---: | ---: |
| Current CPU-expert path | 234.2 | 4.27 | 345.3 | 2.90 |
| Shared-expert overlap | 236.3 | 4.23 | 213.2 | 4.69 |
| Reusable staging | 216.8 | 4.61 | 303.1 | 3.30 |
| Router + copies in one submission | 289.6 | 3.45 | 238.9 | 4.19 |
| Router batch + overlap + reuse | 204.3 | 4.90 | 227.1 | 4.40 |
| Attention through router in one submission | 278.7 | 3.59 | 280.4 | 3.57 |
| Layer batch + overlap + reuse | 219.4 | 4.56 | 284.6 | 3.51 |

Overlap, reusable staging and the narrow router batch together improved both prompts in both timing protocols. In the same-process control that combination reduced greeting latency from 234.2 to 204.3 ms/token and primes from 345.3 to 227.1 ms/token. Broader batching reduced submissions further but delivered less consistent throughput. These short single-M5 results support keeping the narrow combination as the next candidate for longer decode benchmarks.

### Reproduce the full-model ablations

From the checkout, use the libraries and manifest described above. Run each schedule in both prompt orders. The harness resets state between prompts, captures logits and times ordinary GPU greedy selection in separate passes. Absolute throughput for these short prompts depends on prompt order and machine state.

```sh
deno run --unstable-webgpu --allow-read --allow-ffi="$LIB,$CPU_LIB" \
  tools/webgpu/qwen4_readback_compare.ts "$MANIFEST" "$LIB" "$CPU_LIB" \
  research/results/qwen4-m5-metal/prompts.json combined 01 layer
```

The last argument accepts `current`, `overlap`, `reuse`, `batch`, `all`, `layer` or `layer-all`. The two `all` configurations combine staging reuse and overlap with the indicated batch width.

Build the standalone probe on macOS and run it against the captured layer-zero inputs described in the [CPU expert experiment](qwen4-cpu-experts.md).

```sh
clang++ -O3 -fobjc-arc -std=c++17 -framework Foundation -framework Metal \
  tools/webgpu/qwen4_step_profile/metal_handoff.mm "$CPU_LIB" -o metal-handoff
./metal-handoff "$MANIFEST" expert-trace/hc_mixed-0_1.f32
```

For the integrated shared-buffer test the probe requests wgpu-native's `MappablePrimaryBuffers` feature, creates the actual layer input, scores and routed output as mappable storage, and maps all three in one poll. The CPU expert writes directly to the mapped output. Both modes run the same embedding, mixer, attention, routed and shared experts and residual code, followed by the same hidden-state read. Each trial repacks layer zero, processes each entire prompt, then feeds the same predicted token history. SHA-256 covers all 8,192 floats at every measured position.

```sh
P=tools/webgpu/qwen4_step_profile
cc -O3 -std=c11 -dynamiclib "$P/primary_buffers.c" -I"$SDK/include" \
  -L"$SDK/lib" -lwgpu_native -Wl,-rpath,"$SDK/lib" -o primary.dylib
deno run --unstable-webgpu --allow-read --allow-ffi="$PWD/primary.dylib,$CPU_LIB" \
  "$P/primary_layer.ts" "$MANIFEST" "$PWD/primary.dylib" "$CPU_LIB" \
  research/results/qwen4-m5-metal/prompts.json \
  research/results/qwen4-m5-metal/combined-readback.json
```

The queue diagnostic uses a dedicated observer thread during each packed CPU call. It records wall time from the start of the instrumented call and the part remaining after the queue wait returned. That remaining time is a lower bound on idle time for this worker's GPU queue. The observer can wake late, and the extra wait alters scheduling. Run it separately from throughput measurements.

```sh
cc -O3 -std=c11 -dynamiclib "$P/queue_tail.c" -I"$SDK/include" \
  -L"$SDK/lib" -lwgpu_native -Wl,-rpath,"$SDK/lib" -o tail.dylib
deno run --unstable-webgpu --allow-read --allow-ffi="$PWD/tail.dylib,$CPU_LIB" \
  "$P/queue_tail.ts" "$MANIFEST" "$PWD/tail.dylib" "$CPU_LIB" \
  research/results/qwen4-m5-metal/prompts.json
```

For the fixed-history llama.cpp control, build the existing decode probe as above. Make a whitespace-delimited file containing the prompt IDs followed by all generated IDs except the final one. Pass the original prompt length. The probe clears the KV state before each repetition, times one-token decode including logits availability and greedy selection, and leaves sampling decisions out of the replay history.

```sh
"$D/build/decode" "$MODEL" "$IDS" replay "$PROMPT_LENGTH"
deno run --unstable-webgpu --allow-read --allow-ffi="$LIB,$CPU_LIB" \
  "$P/interleave.ts" "$MANIFEST" "$LIB" "$CPU_LIB" \
  research/results/qwen4-m5-metal/prompts.json \
  research/results/qwen4-m5-metal/combined-readback.json
```

The full-model schedules are available in the research harness. The regular CPU-expert contributor retains the combined-readback schedule. Its loopback chat returned all eight expected greeting tokens after the trials. The benchmark workers and loopback coordinator exited.

[Matched decode profiles for the winning schedule and llama.cpp Metal](qwen4-m5-dual-profile.md).
