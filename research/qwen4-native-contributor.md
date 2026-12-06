# Qwen4 native contributor sessions

## Result

Qwen4 now joins through `ygaraty contribute --runtime native` using an
experimental `ygaraty qwen4 serve` session. C/wgpu executes the GPU work;
TypeScript still schedules the model. **This is not a standalone C Qwen4 agent.**

One M5 worker and a Linux → M5 28/12 layer split passed. Every native-session
request matched all **37 full-logit SHA-256 hashes** from the corresponding
C/wgpu baseline. A second conversation on each placement also matched after
reset, with weights retained.

## Performance

Means of two fresh-process runs. Same Q4_K_M model, prompt, eight generated
tokens, `fast-q8` kernels and 1 GiB expert cache per worker:

| Placement | Path | Decode (tokens/s) | Generation completion (s) |
| --- | --- | ---: | ---: |
| M5, all 40 layers | Existing C/wgpu executor | 2.81 | 14.50 |
| M5, all 40 layers | Native contributor session | 2.59 | 14.51 |
| Linux 28 → M5 12 | Existing C/wgpu executor | 3.76 | 11.36 |
| Linux 28 → M5 12 | Native contributor session | 3.41 | 12.60 |

**The integration adds functionality, not a measured speedup.** Decode was
about 8% slower on M5 and 9% slower across both machines in these short runs.
Two samples are insufficient to establish a stable regression or its cause.

Generation completion starts after model setup/tokenization and includes lazy
weight loading and all 37 token steps. The session interval also includes reset
and text decoding. Model-file hashing, joining and server startup are excluded.
OS file and driver shader caches were not controlled; “fresh process” does not
mean cold disk or shader cache.

Entrypoint wall times are recorded separately: baseline CLI **15.45 / 12.79 s**
versus native API **14.53 / 12.61 s**, for one / two workers. These are different
startup boundaries and must not be presented as an API speedup.

Native-session time outside worker execution averaged **1.22 ms per decode
token** on M5 and **14.36 ms** for the pair. This includes coordinator work,
transport and scheduling; it is not a network RTT measurement. Worker execution
also varied between trials.

The second, warm conversation took **13.17 s / 2.49 tokens/s** on M5 and
**10.56 s / 3.71 tokens/s** for the pair. These runs validate reset and weight
reuse; they are excluded from the fresh-process table.

## Method and correctness

- Model: `ggml-org/Qwen4-35B-A3B-GGUF`, revision
  `06c1bf24df22f0045948928730f4ac8169a81f30`, all three Q4_K_M shards.
- Prompt: `Say hello in one short sentence.` Thirty prompt tokens and eight
  output tokens; decode speed is seven subsequent tokens divided by their time.
- Output: `Hello! How can I help you today` (length-capped).
- Hardware: Apple M5 and Radeon 680M/RADV. Deno 2.9.8, wgpu-native v29.0.1.1,
  Metal/Vulkan; hardware adapters confirmed.
- Native coordinator: M5, including the two-worker case. Contributors establish
  outbound authenticated HTTPS connections. Linux/M5 cross-machine sockets and
  OS routes used Wi-Fi. No Thunderbolt inference route, SSH tunnel or WebRTC.
- Existing baseline: one-worker local execution, or Linux directly calling the
  final M5 stage over authenticated HTTPS. Same C library and model kernels.
- Each placement has two independent baseline and native runs, plus one warm
  reset request. All ten recorded runs match their placement's reference hashes.
- Tiny-model reset on M1 is also bit-identical across two conversations.
  This extends the [executor validation](qwen4-native-executor.md); it does not
  resolve the previously documented full-model llama.cpp discrepancy.

Two setup failures are excluded: a test certificate marked as a CA was rejected
by Deno; a Linux coordinator port worked locally but timed out from the control
Mac. The certificate was corrected without bypassing TLS, and the coordinator
moved to M5 without changing firewall rules. A baseline CLI bug treating an
unset profiling option (`null`) as enabled was fixed before paired measurements.

## Scope

Implemented: explicit layer slots, full-shard model identity verification,
binary relay, greedy non-streaming OpenAI text chat, separate API/contributor
credentials, reset with cached weights, timeouts and fail-closed worker loss.
The normal `contribute` launcher selects this adapter from the invitation.

Still pending: standalone C model scheduling, ordinary `launch` bundles,
automatic library/weight installation, streaming and cancellation, browser/web
chat, concurrent conversations and worker replacement. Every contributor still
needs all GGUF shards locally. Full-file hashing can make joining slow.

All benchmark processes stopped and test listeners closed. No new M5 panic or
reboot was observed; this is not a guarantee against OS/driver failures. No paid
resources were used. Temporary credentials and invitation-bearing logs were
removed; model caches were retained.

[Usage](../docs/qwen4.md#native-contributor-sessions-preview) ·
[Individual runs and summary](results/qwen4-native-contributor/summary.json) ·
[Correctness](results/qwen4-native-contributor/correctness.json) ·
[Exact source records](results/qwen4-native-contributor/source.json)
