# Qwen4 Q8 kernel experiment

## Scope

Qwen4-35B-A3B Q4_K_M, text only, no MTP; native Deno/WebGPU workers on
Radeon 680M (layers 0–19) and Apple M5 (layers 20–39). Both use a 1 GiB
expert cache. The n-gram table stays on CPU/disk. This is the experimental
`ygaraty qwen4` runtime, not the general browser contributor or OpenAI server.

The candidate selects the existing vectorized Q8_0 matrix-vector kernel with
`--kernels fast-q8`. The reference selects the generic Q8_0 kernel. No model
weights or quantization change; Q4_K expert kernels are unchanged. The switch
is local to Qwen4 and remains opt-in.

## Protocol

The model revision is `06c1bf24df22f0045948928730f4ac8169a81f30` from
`ggml-org/Qwen4-35B-A3B-GGUF`. Source base is
`c8d0255fc16b2299505c23bf8b29223b0b8054ef` plus the uncommitted candidate
recorded in [source.json](results/qwen4-kernel-profile/source.json).
Deno 2.9.8 uses hardware Metal on M5 and Vulkan/RADV on Linux.

Prompt: `Say hello in one short sentence.` (30 encoded tokens), greedy,
8 generated tokens, 37 processed positions. Correctness runs return full logits;
timing runs return four-byte token IDs and verification hashes. Each trial
starts fresh worker processes and expert caches; filesystem caches are not
flushed. The final worker is listening before client timing starts.

Wi-Fi routes were verified on both hosts and the live inference socket was
checked. Inference uses direct authenticated HTTPS, no SSH relay or WebRTC.
A five-ping sample was 2.36–71.53 ms (mean 16.37 ms, zero loss); it is a small
sample, not a network SLA. Four timing trials use reference/fast/fast/reference
order. Decode tokens/s is seven tokens divided by the last seven step times.
Completion includes client initialization and generation through decoded text,
not final-worker startup. All trials use the same short prompt; longer answers
and different routing distributions need separate measurements.

GPU profiles capture zero-based position 30 with timestamp queries. Detailed
profiling adds forced synchronization and readbacks. Profiled runs are excluded
from throughput measurements.

## Correctness criteria

The independent Q8 kernel check compares generic and vectorized output against
float64 dot products, including non-multiple row counts and output offsets.
Limits: relative L2 ≤ 2e-6 and maximum absolute error ≤ 1e-4. The full-model
comparison requires identical eight greedy tokens and relative L2 ≤ 1e-3 for
each generated-token logit vector. Different reduction order can change hashes;
bitwise equality is not required between kernel modes.

The earlier discrepancy against llama.cpp CPU logits remains unresolved;
preserving Ygaraty's reference does not establish tighter llama.cpp parity.

## Exclusions

An earlier Thunderbolt reference validation was interrupted by an M5 kernel
panic in AppleCIO firmware (controller watchdog timeout). It is not a GPU
optimization result. Testing then switched to Wi-Fi at the user's request.
The reboot removed the temporary M5 environment, which was restored. Two
Wi-Fi setup attempts failed before inference: missing temporary Python
environment and an invalid test-certificate configuration. Neither is included
in performance measurements; TLS verification remained enabled.

## GPU timestamps and numerical results

| Worker | Q8 reference (ms) | Q8 vectorized (ms) | Reduction |
| --- | ---: | ---: | ---: |
| Linux / Radeon 680M | 9.373 | 6.364 | 32.1% |
| Apple M5 | 544.443 | 105.143 | 80.7% |

Q8 accounts for 60.5% of Linux and 62.3% of M5 recorded GPU time in the
reference profile. These are one-step intrusive profiles, not isolated repeated
microbenchmarks. Other kernels also vary; use the unprofiled end-to-end trials
for the actual speed claim.

All eight generated IDs match: `9419, 0, 2500, 628, 353, 1438, 488, 3242`
(`Hello! How can I help you today`, stopped at the token cap). Across eight
full-vocabulary logit vectors, worst absolute difference is **2.146e-5** and
worst relative L2 is **1.562e-6**. The baseline final logit hash also matches
the earlier Thunderbolt reference. See [per-step correctness](results/qwen4-kernel-profile/correctness.json)
and the [reference](results/qwen4-kernel-profile/profile-reference.json) and
[vectorized](results/qwen4-kernel-profile/profile-fast-q8.json) profiles.

## Unprofiled Wi-Fi performance

| Mode | Trial 1 tok/s | Trial 2 tok/s | Mean tok/s | Mean completion (s) |
| --- | ---: | ---: | ---: | ---: |
| Reference | 0.743 | 0.727 | 0.735 | 50.257 |
| Vectorized Q8 | 1.010 | 0.985 | 0.997 | 39.013 |

**35.8% higher decode throughput and 22.4% shorter completion time** in this
four-trial comparison. Individual completion times: reference 50.191/50.324 s;
vectorized 38.891/39.135 s. These are descriptive results from two repetitions
per mode, not a statistical guarantee or a general benchmark of model quality.

Each trial matches all 37 logit hashes from its corresponding profiled
validation. Both modes produce the same eight generated tokens. Wi-Fi RX error
counters did not increase. Total round-trip time minus reported remote compute
was about 1.53 s per request in both modes; this includes transport,
serialization and scheduling, not just network latency.

The independent Q8 hardware checks pass on M1, M5 and Radeon 680M; no software
adapter was used. See [kernel checks](results/qwen4-kernel-profile/kernel-correctness.json)
and [individual timing results](results/qwen4-kernel-profile/timings.json).
TypeScript/generated-module checks, Deno type checks, 16 Qwen4 Python tests,
five browser-module tests and formatting checks passed.

## Use and next steps

Add `--kernels fast-q8` to both `ygaraty qwen4 worker` and
`ygaraty qwen4 run`; keep the same expert-cache budget on both sides when
reproducing these results. Leave `--profile-token` off for normal use.
See [setup and flags](../docs/qwen4.md#kernel-experiments-and-profiling).

Keep the vectorized path opt-in until longer prompts and varied MoE routing
are validated. Q8 remains the largest measured M5 kernel group, followed by
F32 matrix-vector and element operations. Candidate next experiments are
shape-specific Q8 output-head tuning and reducing host submission/readback
cost; each needs numerical and end-to-end gates rather than kernel time alone.

Workers were stopped and temporary test credentials removed after measurement;
model files were retained. No paid
resources were used. Source and documentation remain uncommitted.
