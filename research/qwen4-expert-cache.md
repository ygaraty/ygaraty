# Qwen4: GPU expert cache and token-only responses

**2026-12-04.** On Linux Radeon 680M + Apple M5 over Thunderbolt, a 1 GiB
expert cache per worker plus token-only responses reduced mean completion time
by **7.1%** and increased mean decode throughput by **8.9%**. All 37 full-logit
hashes matched the baseline in every trial. This is a short, two-repeat experiment.

## Results

Same Qwen4-35B-A3B Q4_K_M checkpoint and 20/20 layer split as the
[initial experiment](qwen4-q4-k-m.md). Prompt: `Say hello in one short sentence.`
Reasoning off, greedy generation, 30 input tokens and an eight-token output cap.
Every run returned `Hello! How can I help you today`; the cap, not EOS, stopped it.

| Configuration | Completion time, mean | Decode tokens/s, mean | Individual completion times | Individual tokens/s |
| --- | ---: | ---: | --- | --- |
| Baseline: no cache, full logits | 52.37 s | 0.726 | 52.21, 52.52 s | 0.742, 0.709 |
| Cache only: 1 GiB per GPU | 48.69 s | 0.785 | 47.72, 49.66 s | 0.778, 0.793 |
| Token-only responses | 51.10 s | 0.750 | 50.38, 51.82 s | 0.747, 0.753 |
| Cache + token-only responses | **48.67 s** | **0.790** | 47.67, 49.67 s | 0.812, 0.768 |

The cache produced most of the overall gain. Token-only responses reduced
network cost, but their added completion-time benefit over caching alone was
negligible in these trials. GPU execution remains dominant.

| Resource metric | Baseline | Cache + token-only |
| --- | ---: | ---: |
| Expert uploads: Linux / M5, per run | 10.48 / 10.48 GB | 3.34 / 3.12 GB |
| GPU expert-matrix cache hit rate: Linux / M5 | 0 / 0% | 68.2 / 70.2% |
| Tracked peak GPU buffers: Linux / M5 | 1.328 / 1.863 GB | 2.401 / 2.936 GB |
| Response bodies across 37 steps | 36,751,360 bytes | **148 bytes** |
| Median response overhead, pooled samples | 18.8 ms | **2.6 ms** |

Response bodies exclude TLS/HTTP headers and the unchanged 32 KiB residual
request per step. Response overhead is round-trip time minus final-worker
execution, not ping RTT. GPU figures exclude driver memory and some transient
allocations; the cache budget is additional to dense weights and model state.

## Implementation and correctness

- `--expert-cache-mib N` sets a byte-bounded packed-weight LRU independently
  on each worker; default `0` preserves streaming. Admission and eviction happen
  after the current expert's GPU work is submitted, preserving operand lifetime.
- The final worker selects the greedy token. The client defaults to four-byte
  token responses; `--response-format logits` restores full logits.
- `--verify-logits` returns a SHA-256 of every final-stage logit vector in either
  mode. All 37 hashes were identical across all eight runs. The baseline's final
  hash also matched the retained original implementation's full-logit file.
- Local GPU tests covered disabled caching, a 128 KiB eviction-heavy cache and
  a 16 MiB cache. Outputs were bit-identical and matched the independent
  llama.cpp miniature fixture within 4.77e-7 maximum absolute error.
- 26 Python tests, five JavaScript tests, TypeScript/generated-file checks,
  Deno type checks and wheel asset checks passed. The earlier real-model
  llama.cpp numerical discrepancy remains unresolved; these changes preserve
  Ygaraty's output, not establish new cross-runtime parity.

The n-gram table stays on CPU/disk. No batching, expert prefetch, GPU argmax,
MTP or production coordinator integration was added. Token-only mode still
reads the full logits from the final GPU locally before selecting the token.

## Protocol and limits

Order: baseline → cache → token → both → both → token → cache → baseline.
Each trial started fresh worker processes and empty GPU expert caches; prefill
warmed the caches. OS file-cache state and GPU clocks were not controlled.
Both hosts used Deno 2.9.8 and the same hash-verified source candidate and model
revision `06c1bf24df22f0045948928730f4ac8169a81f30`. Only existing local hosts
were used, with a worker watchdog and no paid resources.

Completion measures the client's execution through decoded text, including
model-header reads, tokenization and native-process startup; the final worker
was already listening. Decode rate uses the seven transitions after the first
generated token. All arms enabled logit hashing. Full-logit mode also retains
its diagnostic logit writes to temporary files. Prompt-processing means were
41.28 s baseline and 38.37 s combined; the terminal output is not streamed.

Inference sockets were verified on Thunderbolt, with Linux initiating direct
trusted HTTPS to M5, without an SSH data tunnel. Preflight ping averaged
0.266 ms with no loss across three pings. The experimental Linux driver used
`sw_crc=Y`. Interface receive errors increased by 265/256 in baseline runs and
189/203 with cache-only, but by zero in all token-only runs. These are
interface-wide observations, not proof that the underlying link is fixed.

One prompt and two repeats per arm cannot establish general speedups. Larger
outputs, other prompts, cache budgets and batched prefill remain separate tests.
Workers and temporary credentials were cleaned up; verified model caches remain.

[Usage and flags](../docs/qwen4.md#gpu-expert-caching) ·
[Individual samples, hashes and cache counters](results/qwen4-expert-cache/results.json) ·
[Uncommitted source pins](results/qwen4-expert-cache/source.json).
