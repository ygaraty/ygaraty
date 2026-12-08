# Qwen4 decode on one M5: Ygaraty and llama.cpp Metal

One 24 GiB Apple M5, Qwen4-35B-A3B Q4_K_M, 40 local layers, 2,048-token context, greedy decoding and MTP off. Ygaraty uses the [winning CPU-expert schedule](qwen4-m5-decode-step.md#cpugpu-scheduling-on-one-m5): four CPU expert threads, shared-expert overlap, one reusable staging buffer and the router batched with its readback copies. llama.cpp uses the pinned Metal build, four CPU threads, CPU-routed experts, CPU n-gram table and float32 KV. Each engine replayed identical input token IDs for seven post-prefill greeting steps and 23 primes steps. Loading and first-token latency are outside the timed interval.

The clearest optimization target is Ygaraty’s stream mixer. It accounts for 56% of observed Metal command-buffer duration on both prompts. Once the queue drains, mapping all 40 layer results costs about 0.2 ms per token.

## Wall time per generated token

| Measurement | Greeting | Primes |
| --- | ---: | ---: |
| Ygaraty ordinary control | 265.9 | 234.7 |
| Ygaraty profiled wall | 239.4 | 193.0 |
| Ygaraty map call | 160.9 | 133.9 |
| Ygaraty packed CPU experts | 44.0 | 37.4 |
| Ygaraty submit | 14.1 | 8.8 |
| Ygaraty write and bind | 12.4 | 7.8 |
| Ygaraty remaining | 8.0 | 5.2 |
| llama.cpp ordinary control | 47.5 | 47.0 |
| llama.cpp profiled wall | 49.0 | 48.9 |
| llama.cpp CPU graphs | 11.3 | 12.2 |
| llama.cpp Metal synchronize | 35.2 | 34.3 |
| llama.cpp Metal graph calls | 1.9 | 1.9 |
| llama.cpp remaining | 0.6 | 0.4 |

These are mean milliseconds per step. Each control and native host profile includes two warm passes. The host rows below each profiled wall time partition time spent by the calling thread. Ygaraty's packed call includes CPU execution and FFI. The llama.cpp CPU graph category includes its embedding gather and routed experts. The Metal synchronization row includes time waiting for GPU work. Time inside a Ygaraty map also includes pending GPU work, staging and driver synchronization. Device work can overlap these host intervals.

Ygaraty recorded 326 queue submissions, 41 maps, 367 writes and 1,649 bind-group creations per token. Its explicit tensor reader recorded no file reads or expert-weight uploads during the measured steps. Operating-system paging is outside that counter. llama.cpp invoked 41 CPU and 41 Metal subgraphs per token. Its explicit Metal synchronization function ran 180 times. A subgraph call, a synchronization call and a Metal command buffer are different units.

## Metal command-buffer timeline

| Engine | Prompt | Wall ms | Covered by Metal intervals, ms | Outside observed intervals, ms | Command buffers/token | Unavailable/token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ygaraty | Greeting | 105.4 | 64.9 | 40.6 | 1342.0 | 0.0 |
| Ygaraty | Primes | 284.2 | 154.4 | 129.8 | 1342.0 | 0.0 |
| llama.cpp | Greeting | 49.6 | 26.8 | 22.8 | 42.0 | 0.0 |
| llama.cpp | Primes | 47.2 | 25.2 | 22.0 | 42.0 | 0.0 |

The profiler observes commits inside each test process and reads the driver's GPU start/end timestamps once the token has been selected. The covered column is the union of observed command-buffer execution windows clipped to that token. Time outside those windows includes CPU work, gaps between submissions and scheduling. These timestamps measure command buffers and can include stalls within a buffer. This run used one warm Ygaraty pass and two llama.cpp passes. The host and Metal tables describe overlapping work on separate runs.

Ygaraty's GPU durations by submission site are below. The eight buckets sum individual command-buffer durations, which can overlap. A batched buffer takes the label of the method that submitted it. “Other” includes residual updates and greedy token selection. The routed category includes the router and GPU combination work; CPU expert computation is outside this table.

| Measurement | Greeting | Primes |
| --- | ---: | ---: |
| Other | 0.5 | 1.1 |
| Stream mixers | 36.4 | 86.2 |
| Recurrent attention | 13.6 | 31.8 |
| Full attention | 2.8 | 7.0 |
| Router and routed combination | 3.0 | 7.0 |
| Shared expert | 3.3 | 9.5 |
| Per-layer embedding | 0.3 | 0.6 |
| Output head | 5.1 | 11.2 |

The second Metal probe tags each commit on its calling thread while it is inside a named native ABI function. Counts describe which call causes the commit; previously queued writes can be part of the resulting GPU work.

All 1,342 observed commits per token occurred inside the C executor’s `yg_execute` call on the same thread, on every measured step of both prompts. This locates the commits at command execution. A buffer committed here can still contain transfers enqueued earlier. The experiment did not label the encoders inside individual Metal command buffers.

## Reference operation groups

| Measurement | Greeting | Primes |
| --- | ---: | ---: |
| attention | 30.1 | 33.5 |
| routed | 35.1 | 50.5 |
| shared | 10.1 | 11.1 |
| head | 4.1 | 4.9 |
| other | 35.9 | 41.7 |

These are wall milliseconds at the first post-prefill position, averaged over two warm trials per prompt. A separate ggml evaluation callback synchronizes at named tensor boundaries. Routed and shared intervals end at their respective mixture-of-experts outputs. Other includes stream mixing, residual updates and unassigned intervals. The extra fences change graph scheduling, so these rows describe the instrumented workload and do not partition ordinary reference decode time.

## Separating queue wait from mapping

| Measurement | Greeting | Primes |
| --- | ---: | ---: |
| 40 router maps, ordinary | 81.6 | 196.9 |
| 40 queue waits inserted before router maps | 78.9 | 129.4 |
| 40 router maps after those waits | 0.2 | 0.2 |
| Final token map, ordinary | 6.7 | 18.4 |
| Final token map after a queue wait | 0.0 | 0.0 |

The diagnostic first measured ordinary maps, then repeated the same token histories with a native queue wait just before each map. Both passes used the same diagnostic binary. Ygaraty’s wall time varied substantially between independent processes; compare intervals within each pass. Predraining changes the schedule. The remaining map time includes issuing a mapping request, polling, copying mapped bytes to the host and unmapping. The 40 layer reads transfer 9 KiB each and the final token read transfers four bytes.

## Finding

The ordinary controls took 235–266 ms/token in Ygaraty and 47–48 ms/token in llama.cpp. Both hosts spend roughly 70% of their profiled wall time waiting at the GPU boundary. Ygaraty waits much longer in absolute terms. After draining the queue, the combined 40 router maps cost only 0.19 ms on greeting and 0.22 ms on primes.

Stream-mixer submissions accounted for about 56% of Ygaraty’s captured Metal duration on both prompts. Recurrent attention was second at about 21%. The next experiment should isolate one stream mixer and time its normalization, projections and gating, then test a fused implementation against the same hidden inputs. Measure both Metal commits and full-model latency. Reducing submission count alone gave mixed results in the earlier scheduling comparison.

The [stream-mixer follow-up](qwen4-m5-stream-mixer.md) measures the implemented change on the same M5.

## Reproduction and evidence

Use the model, native and packed CPU expert libraries from the [single-M5 setup](qwen4-cpu-experts.md). Run each process serially. All predicted IDs were checked against the prior run of the same engine at the same input histories. The reference instrumented and control modes share the pinned ggml build. Raw results include every measured step, source and binary hashes, and per-phase reference timings. [Numerical results](results/qwen4-m5-metal/winning-schedule-profile.json).

```sh
P=tools/webgpu/qwen4_step_profile
PROMPTS=research/results/qwen4-m5-metal/prompts.json
HISTORY=research/results/qwen4-m5-metal/combined-readback.json
python3 "$P/build_probe.py" "$LLAMA" "$D/build"
clang++ -O2 -std=c++17 -fobjc-arc -dynamiclib -framework Foundation \
  -framework Metal -framework QuartzCore "$P/metal_timeline.mm" -o "$D/timeline.dylib"
cc -O3 -std=c11 -dynamiclib "$P/map_drain.c" -I"$SDK/include" \
  -L"$SDK/lib" -lwgpu_native -Wl,-rpath,"$SDK/lib" -o "$D/drain.dylib"

for mode in control host timeline drain; do
  native="$LIB"
  if [ "$mode" = drain ]; then native="$D/drain.dylib"; fi
  deno run --unstable-webgpu --allow-read --allow-ffi="$native,$CPU_LIB,$D/timeline.dylib" \
    "$P/profile_replay.ts" "$MANIFEST" "$native" "$CPU_LIB" "$PROMPTS" "$HISTORY" \
    "$mode" "$D/timeline.dylib"
done
"$D/build/decode" "$MODEL" "$IDS" replay-profile "$PROMPT_LENGTH"
"$D/build/decode" "$MODEL" "$IDS" replay-timeline "$PROMPT_LENGTH" "$D/timeline.dylib"
"$D/build/decode" "$MODEL" "$IDS" replay-sections "$PROMPT_LENGTH"
```

For each reference prompt, `IDS` contains whitespace-separated prompt IDs followed by the Ygaraty-generated IDs except the final one. `PROMPT_LENGTH` counts only the input prompt. The command-buffer observer and predrain library are research tools for macOS. The regular contributor uses the ordinary native library.


To reproduce the native API count, link the diagnostic library against the same timestamp observer that Deno loads. Use absolute paths for the libraries.

```sh
cc -O3 -std=c11 -dynamiclib "$P/metal_api.c" "$D/timeline.dylib" \
  -I"$SDK/include" -L"$SDK/lib" -lwgpu_native -Wl,-rpath,"$SDK/lib" -o "$D/api.dylib"
deno run --unstable-webgpu --allow-read --allow-ffi="$D/api.dylib,$CPU_LIB,$D/timeline.dylib" \
  "$P/profile_replay.ts" "$MANIFEST" "$D/api.dylib" "$CPU_LIB" "$PROMPTS" "$HISTORY" \
  metal-api "$D/timeline.dylib"
```
