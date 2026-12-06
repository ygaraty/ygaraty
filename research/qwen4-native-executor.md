# Qwen4 C/wgpu executor integration

## What changed

Qwen4's existing worker was already native Deno/WebGPU, without a browser.
The new opt-in `--native-library` path runs the same WGSL kernels through
Ygaraty's existing `c_webgpu.c` command executor and wgpu-native v29.0.1.1:
Metal on Apple Silicon, Vulkan on Linux. TypeScript still schedules the model,
reads GGUF shards, selects experts, handles CPU/disk n-grams and serves HTTPS.
This is a **C GPU executor integration, not a standalone C contributor**.

Each submission becomes a six-word-per-operation command stream passed across
FFI in one call. The C executor creates GPU bindings, encodes dispatches and
copies, submits work and maps readbacks. Uniform data is pooled. Submitted
bindings are released after submission; the GPU command buffer retains the
resources it needs. Expert-cache behavior and kernels are unchanged. Intrusive
profiling is rejected for this path, and the original executor remains default.

## Validation and method

- M1 tiny-model logits versus the independent llama.cpp golden: maximum absolute
  error **4.768e-7**.
- Independent float64 Q8 dot-product checks pass on M1, M5 and Radeon 680M,
  including uneven row counts and output offsets. Hardware adapters only.
- Real Qwen4-35B-A3B Q4_K_M: all eight full-vocabulary logit vectors are
  **bit-identical** between Deno and C/wgpu at the Linux/M5 28/12 split.
  Both generate `Hello! How can I help you today`, stopping at eight tokens.

The full-model check preserves the current runtime's output. It does not resolve
the earlier discrepancy versus llama.cpp CPU on the real checkpoint.

The model revision is `06c1bf24df22f0045948928730f4ac8169a81f30`; source base
is commit `7090dd3` plus this experimental patch. Both processes use `fast-q8`,
a 1 GiB expert cache, text only and no MTP. Prompt: `Say hello in one short
sentence.` (30 encoded tokens), eight generated tokens, 37 processed positions.
The n-gram table remains on CPU/disk. No model precision or weights change.

Four token-only timed trials use Deno/C/C/Deno order, with fresh worker processes
and expert caches. OS filesystem caches are not flushed. The final worker is
ready before timing the client. Completion includes client initialization,
prefill and generation through decoded text. Decode tokens/s uses the last seven
steps, excluding the first generated token. Every timed step must reproduce its
executor's validation logit hash. GPU profiling is disabled.

Both routes and inference URLs use Wi-Fi; no Thunderbolt, SSH relay or WebRTC.
Remote watchdogs bound the server process lifetime; clients also have deadlines.
These are two short repetitions per executor, not a general performance guarantee.

## Matched timing results

| Executor | Completion trials (s) | Mean completion (s) | Decode trials (tok/s) | Mean decode (tok/s) |
| --- | --- | ---: | --- | ---: |
| Deno WebGPU | 35.841 / 35.097 | 35.469 | 1.098 / 1.128 | 1.113 |
| C/wgpu via FFI | 13.005 / 12.804 | **12.905** | 3.620 / 3.947 | **3.783** |

**3.40× decode throughput and 63.6% shorter completion** on this short workload.
All 37 full-logit hashes match across executors and all four timed runs. Cache
hits, misses, evictions and uploaded expert bytes also match. Wi-Fi RX error
counters did not increase.

This comparison changes the execution bindings, submission/readback path and
wgpu build. It does not isolate a language effect or prove the arithmetic kernels
became faster. The original Deno path already used native GPU execution. Longer
prompts, different expert routing, concurrency and other GPUs remain unmeasured
for this executor; keep it opt-in.

[Individual timings](results/qwen4-native-executor/timings.json),
[correctness](results/qwen4-native-executor/correctness.json) and
[exact tested sources and SDK hashes](results/qwen4-native-executor/source.json)
are retained. CLI changes after measurement only add early rejection of intrusive
C profiling, one-worker executor reporting and clearer help; their tests pass.

## Use and remaining integration

Follow the [C executor instructions](../docs/qwen4.md#experimental-cwgpu-executor).
Pass the trusted local library to both `qwen4 worker` and `qwen4 run` with
`--native-library`. GPU allocation, dispatch encoding and readback use the C API;
the model scheduler, tokenizer, disk access and HTTPS still need Deno/Python.

The next distinct step toward a standalone native contributor is porting the
model's host orchestration and transport into that process, preserving CPU/disk
n-grams and dynamic expert selection. Normal `launch`/`contribute` support,
shared-weight concurrent requests and recovery remain separate product work.
No claim is made that the existing standalone C contributor already runs Qwen4.

Seventeen Qwen4 Python tests, five browser-module tests, Deno type checks and
formatting checks pass. The independent real-GPU checks ran on M1, M5 and Radeon;
the full real model ran on Linux + M5. No paid resources were used. Workers were
verified stopped and temporary credentials removed; model caches retained. No
new M5 panic or reboot was observed. This cannot guarantee future driver safety.
