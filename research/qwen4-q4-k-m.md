# Qwen4 Q4_K_M: text inference on M5 and Linux + M5

Follow-up: [GPU expert caching and token-only responses](qwen4-expert-cache.md).
The measurements below describe the initial streaming implementation.

**2026-12-04 — experimental.** The real Qwen4-35B-A3B checkpoint runs through
Ygaraty's WebGPU kernels on one M5 or two physical GPUs. The two-worker run uses
Linux Radeon 680M layers 0–19 followed by M5 layers 20–39. All eight generated
token choices match the pinned llama.cpp CPU reference for the tested prompt.
This is a narrow correctness and execution test, not a model-quality evaluation.

Use the [experimental command guide](../docs/qwen4.md). Normal `launch`, browser
contributors, web chat and the OpenAI API are not integrated for this family.

## Implementation

- Text-only `qwen4exp`, Q4_K_M mixed packed weights, no MTP or vision.
- Four residual streams, hyper-connections, recurrent gated DeltaNet, full
  attention, selected MoE experts and the gated shared expert.
- Exact uint64 n-gram hashing and EOS history; IQ4_NL rows read from local GGUF
  files. The 11.52 GB table stays off the GPU; decoded row cache is at most 16 MiB.
- Dense weights and recurrent/KV state stay on GPU. Selected expert weights
  stream from disk per layer and are released after submission.
- One conversation, one token per invocation, at most 2,048 total tokens.
  Within that conservative limit, sparse QSA selection can include all visible
  context. The long-context sparse indexer is **not** implemented.
- TypeScript GPU/host implementation, an independent NumPy equation reference,
  and native Deno commands included in the wheel. No private dependencies or
  remote model Python code.

## Method and results

Model: [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/06c1bf24df22f0045948928730f4ac8169a81f30),
revision `06c1bf24df22f0045948928730f4ac8169a81f30`, all three Q4_K_M shards,
32.90 GB total, SHA-256 verified on both hosts.
Reference: [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/7a7142b20f012d06e9a351e3ab0bc9b6553b9475),
commit `7a7142b20f012d06e9a351e3ab0bc9b6553b9475`.

Prompt: `Say hello in one short sentence.` Reasoning off, 30 input tokens,
greedy decoding, eight generated tokens, float32 state and boundaries.
All real-model runs produced `Hello! How can I help you today` and stopped at
the token budget, not EOS. Deno 2.9.8 reported real Apple M5 and AMD Radeon
hardware adapters, neither a software fallback. M5 has 24 GiB unified memory;
Linux has about 28.16 GiB system memory. GPU buffers below are not total RAM.

The initial head implementation read back each of 122 vocabulary chunks.
Keeping those chunks on GPU until one final readback removed 121 synchronization
points per token without changing the generated sequence.

| Configuration | Prompt processing, including lazy load | Decode tokens/s | Tracked peak GPU buffers |
| --- | ---: | ---: | ---: |
| Initial M5 | 111.66 s | 0.259 | 3.188 GB |
| Initial Linux 20 + M5 20 | 101.62 s | 0.300 | Linux 1.328 GB; M5 not recorded |
| Optimized M5, packaged CLI | 46.01 s | 0.658 | 3.189 GB |
| Optimized Linux 20 + M5 20, packaged CLI | 42.19 s | 0.728 | Linux 1.328 GB; M5 not recorded |

One trial per configuration, sequential order as listed, seven timed decode
transitions per trial. OS file-cache state was not controlled. Prompt timing
starts inside the GPU runner and excludes Python/tokenizer/process startup;
the CLI prints the answer after generation. These are exploratory timings, not
stable speedup claims or user-visible streaming TTFT. No Linux-alone baseline.
The initial full run read just 39,744 packed n-gram bytes for 37 processed tokens.

The initial real-model distributed traffic used **direct authenticated HTTPS over Wi-Fi
LAN**, with verified TLS and Linux-initiated connections. Socket destinations
were checked; no SSH inference relay or public sharing endpoint was used.
Mean optimized transfer-plus-HTTP time was 74.5 ms per token, including a 32 KiB
residual request and approximately 0.99 MB full-logit response; this is not ping
RTT. Thunderbolt worked for the earlier miniature fixture but later failed
reachability checks after Linux's experimental driver options disappeared.
The initial rows above are Wi-Fi measurements; the follow-up below uses Thunderbolt.

## Numerical checks and unresolved reference gap

| Check | Result |
| --- | --- |
| Deterministic F32/IQ4_NL miniature vs independent llama.cpp CPU | NumPy max absolute logit error 7.75e-7 |
| Miniature split across Linux/M5 over Thunderbolt | Max error 6.11e-7 vs llama.cpp |
| Optimized miniature on M1 GPU | Max error 4.77e-7 vs llama.cpp |
| Real model, M5 GPU vs sequential NumPy equations, eight steps | Same top token throughout; maximum absolute error 1.82e-5, maximum relative L2 1.45e-6 |
| Real model, initial Linux/M5 vs M5, final logits | Max error 6.56e-6; relative L2 4.20e-7; same eight generated tokens |
| Real model vs llama.cpp CPU, same prefixes | 8/8 top tokens agree; relative L2 **0.082–0.252**, max absolute error up to **4.03** |

The real model **does not have tight numerical parity with llama.cpp CPU**.
Changing llama.cpp from chunked to sequential prefill produced identical logits
in this test. Differences already occur at the first layer for one token;
Ygaraty GPU and its float32 NumPy equations agree closely there. The CPU
quantized/BF16 arithmetic is a plausible contributor, but this experiment does
not establish it as the sole cause. Wider prompt and routing checks remain
necessary before production admission. Matching one greedy continuation is
not sufficient evidence for general correctness.

An all-Metal llama.cpp attempt failed with `Insufficient Memory` during decode
on the 24 GiB M5, after placing approximately 20.8 GB of model buffers on Metal.
Its n-gram table was lazy CPU-mapped. This failed run provides no Metal parity
or throughput result. Ygaraty's streamed expert path completed on the same host.

## Reproducibility and next work

[Raw timings, token IDs, model checksums and parity metrics](results/qwen4-q4-k-m/results.json)
and [source pins/hashes](results/qwen4-q4-k-m/source.json) identify uncommitted
candidates based on `c8d0255fc16b2299505c23bf8b29223b0b8054ef`, not a release.
The optimized single-worker and two-worker candidates share the head change;
the latter also refactors local IO and adds stricter input checks.

The fixture generator is in `tests/webgpu/fixtures/qwen4/`; the standalone
llama.cpp logit probe is `tools/webgpu/qwen4_llama_logits.cpp`. Optional
`QWEN4_ALL_LOGITS=1` captures every continuation step, and `QWEN4_TRACE_DIR`
captures selected intermediate tensors. `QWEN4_GPU_LAYERS` selects reference
offload and `QWEN4_SEQUENTIAL_PREFILL=1` forces tokenwise prefill.

Validation: 25 Python tests covering the new backend and existing CLI/preparation,
two host-side JavaScript tests, TypeScript generated-file checks, Deno type
checks, an isolated wheel asset/import check, and the hardware runs above.
Test workers, download jobs and reference processes were stopped; verified
model caches were retained. No paid resources were used.

Next: resolve the real-reference logit gap across more prompts, implement
batched prefill and GPU expert caching, avoid returning the full vocabulary
across the network, add conversation reset/recovery, then integrate the normal
coordinator, model bundles and browser contributor flow. Long-context QSA,
other quantizations and MTP need separate implementations and validation.

## Thunderbolt follow-up

After connectivity was restored, the same final candidate, 20/20 split, prompt
and eight-token budget completed over direct trusted HTTPS on Thunderbolt.
Linux-initiated SSH worked; five pings averaged **0.267 ms**, with no loss.
The active inference socket used the Thunderbolt interface and addresses.
All eight generated token IDs matched the Wi-Fi run and the earlier llama.cpp
continuation. No new full-logit comparison was made in this CLI rerun.

| Transport | Prompt processing | Decode tokens/s | Median / mean transfer + HTTP |
| --- | ---: | ---: | ---: |
| Wi-Fi, earlier trial | 42.19 s | 0.728 | 69.1 / 74.5 ms |
| Thunderbolt, follow-up | 42.04 s | 0.704 | 21.5 / 65.6 ms |

Thunderbolt lowered median transport overhead, but **did not improve end-to-end
throughput in this single trial**. GPU/weight-streaming work still dominates;
the network also had outliers. Linux's interface-wide receive-error counter
increased from 71 after token 5 to 225 by the end, and missed packets from 63
to 185. These are partial-run observations, not isolated per-request counts.
The loaded driver exposed `sw_crc=Y`; this does not establish a clean or stock
Thunderbolt link. Resolve those errors and repeat controlled trials before
attributing small throughput differences to the cable. The worker was stopped
and temporary credentials removed after collection.
