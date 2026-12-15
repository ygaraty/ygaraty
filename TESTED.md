# Tested

Ygaraty's goal is to **compile any computation into a distribution plan**: one
program, split across the devices people contribute, with the plan saying who
computes what and what crosses the network. This page records how far that is
true today, from measured runs only.

- **Verified: inference.** Qwen3.5-family language models (and earlier Phi-4,
  TwIL-8B and Kolibri-1) run as WebGPU pipelines across browser and native
  contributors, with answers checked against reference implementations.
- **In progress: training.** The Tape compiler and DiLoCo rounds run locally
  and in tests (including a real Chromium WebGPU round). Experimental native
  workers have also completed a
  [one-versus-four physical-GPU peer-tree comparison](research/vast-native-one-vs-four.md).
  That synchronous shared-Adam experiment is distinct from DiLoCo. Training
  measurements and limitations live in the research reports, not here.

Every number below comes from a run, its log or its report. A dash (—) means
**not collected**, not zero. "Not collected yet" at the end lists the gaps.

## How to read the tables

- **TTFT**: time to first token, from sending the request to the first streamed
  text, including the prompt's prefill.
- **tok/s per chat**: streamed tokens after the first one, divided by the time
  they took. **Combined**: all chats' tokens divided by wall time. Reports that
  measured milliseconds per token are converted (1000 / ms).
- **Concurrency**: conversations decoding at the same time (`--slots`).
- **Context**: the conversation capacity the run was prepared for, and the
  position measured at when the report says so. Short prompts (under 100
  tokens) say little about speed at long positions.
- **Workers on one GPU** share it, so those speeds are lower than the same
  split on separate GPUs, and no network is involved.

## Native Metal & Vulkan MoE + Tape Runs (2026-12)

Measured runs on the unified Native Metal & Vulkan `StageImageV2` Tape pipeline (`qwen35`, `qwen3moe`) and Native Metal/Vulkan Qwen4-35B-A3B MoE stages. Full per-prompt parity and `llama.cpp` comparisons live in [docs/model-review.md](docs/model-review.md), [docs/qwen4.md](docs/qwen4.md), and [research/qwen4-hybrid-moe-mtp-32k.md](research/qwen4-hybrid-moe-mtp-32k.md).

The [managed SSH split check](research/qwen3-coder-ssh-recovery.md) also
ran Qwen3-Coder-30B-A3B on two physical workers with a 512-token context.
The same short streaming request returned the expected answer before and
after reconnect and restart. At 2,048 and 8,192 configured context
tokens, all eight short replies matched the NumPy reference output.

The same report covers native Inkling-2-Mini IQ4_NL on Metal (layers
0–17) and Vulkan (18–23). A browser recovered from a mid-stream SSH
disconnect and waited for an explicit retry. A cached restart reused
both stages.

### Sparse MoE (~3B Active Parameters)

| Model | Hardware | Workers, backend | Context | TTFT / Prefill | Decode (tok/s) | Check |
| --- | --- | --- | ---: | --- | --- | --- |
| Qwen3-Coder-30B-A3B (`Q4_K_M`) | Apple M5 (24 GB) | 1, Native Metal Tape (`17.51 GiB`) | 2,048 | 0.173 s (29 tok, 167 tok/s) / 2.304 s (989 tok, 429 tok/s; 471 tok/s at `tile=512`) | **47.4–48.4** (short) · **43.7** (1K) | 32/32 `primes` & `coding`, 26/32 `archive` vs `llama.cpp` |
| Qwen4-35B-A3B (`IQ2_S`) | Apple M5 (24 GB) | 1, Native Metal (40/40 resident) | 32,768 | — | **38.6** plain · **44.9** MTP `K=1` | 32K QSA verified ([report](research/qwen4-hybrid-moe-mtp-32k.md)) |
| Qwen4-35B-A3B (`IQ2_S`) | AMD Radeon 680M (28 GB RAM) | 1, Native Vulkan (40/40 resident) | 32,768 | — | **13.7–14.8** (`0.00` memory pressure) | verified ([docs/qwen4.md](docs/qwen4.md)) |
| Qwen4-35B-A3B (`IQ2_S`) | AMD Linux + Apple M5 | 2, Vulkan + Metal over Wi-Fi | 32,768 | — | **22.9** single-chat (DFlash2 `K=3`) · **13.03** single / **31.95** aggregate (MTP) | verified ([report](research/qwen4-hybrid-moe-mtp-32k.md)) |
| Bienenelfe-Mini (`Q4_K_M`, 11.9B / 0.65B active) | Apple M5 (24 GB) | 1, Native Metal Tape (`8.0 GB`, 50 layers) | 2,048 | 0.357 s (52 tok, **145.6 tok/s**) | **108.7** | coherent 79-tok MoE reply & `"Berlin."`, clean EOS |
| Bienenelfe-Mini (`Q4_K_M`, 11.9B / 0.65B active) | AMD Radeon 680M (28 GB RAM) | 1, Native Vulkan Tape (`8.0 GB`, 50 layers) | 2,048 | 0.981 s (52 tok, **53.0 tok/s**) | **41.7** | coherent 72-tok MoE reply & `"Berlin."`, clean EOS |
| Inkling-2-Mini (`IQ4_NL`, 26.4B / 3.4B active, looped) | Apple M5 (24 GB) | 1, Native Metal Tape (`17.6 GB`, FP16 KV, 48 visits) | 2,048 | **0.97 s** (28 tok, 28.9 tok/s) · **8.93 s** (786 tok, **88.0 tok/s**) | **15.6–16.0** | 79-tok reasoning + `"The capital of France is Paris."`, clean EOS (token-identical to WebGPU) |
| Inkling-2-Mini (`IQ4_NL`, 26.4B / 3.4B active, looped) | Apple M5 + AMD Radeon 680M | 2, Deno WebGPU Metal `[0,18)` + Vulkan `[18,24)` over LAN | 1,024 | — | **7.2** | coherent output; looped core `6..17` intact on M5 |

### Dense & Hybrid Native Metal/Vulkan Tape (`Q4_K_M`)

| Model | Hardware | Workers, backend | Context | 1K-Token Prefill | Decode (tok/s) | Check |
| --- | --- | --- | ---: | --- | --- | --- |
| Qwen3.5-0.8B | Apple M5 (24 GB) | 1, Native Metal Tape | 32,768 | 0.247 s (**4,277 tok/s**) | **165.9** (short) · **163.3** (1K) | 16/16 vs `llama.cpp`; 32K retrieval |
| S5-Nano | Apple M5 (24 GB) | 1, Native Metal Tape | 32,768 | 1.340 s (**790 tok/s**) | **41.5** (short) · **40.8** (1K) | 16/16 vs `llama.cpp`; 32K retrieval |
| Qwen3.5-9B | Apple M5 (24 GB) | 1, Native Metal Tape | 32,768 | 2.007 s (**527 tok/s**) | **22.0** (short) · **21.9** (1K) | 16/16 vs `llama.cpp`; 32K retrieval |
| Qwen3.8-27B | Apple M5 (24 GB) | 1, Native Metal Tape (`0.8B` draft + 5-tok verify) | 2,048 | 7.665 s (**138 tok/s**) | **8.83–8.99** (1.15–1.18× vs `llama.cpp` 7.69) | 48/48 bit-exact vs 1-tok; 16/16 short vs `llama.cpp` |
| Qwen3.8-27B | AMD Radeon 680M + Apple M5 | 2, Native Vulkan + Native Metal Tape | 2,048 | **136 tok/s** | **6.26** | verified |

## Native contributors (2026-11-30)

The standalone C contributor ran dense Qwen3.5-0.8B on Apple M1 and M5, and pruned Qwen3.5-9B and S5-nano on Apple M5 Metal and Radeon 680M Vulkan. Cold join and reconnect matched the reference token IDs for each model tested. During a mixed Chrome/Metal S5-nano request, the M5 disconnected and rejoined with the same link. The next request matched all 128 reference tokens. [Contributor setup](docs/contributing-gpu.md#native-contributor)

For pruned 9B, one Linux coordinator served the same greedy 128-token request over LAN relay. Each row gives the median of three requests after one warmup with weights resident. Every request matched all 128 reference IDs and the streamed text.

| Placement | TTFT (s) | Decode (tok/s) | Time to token 128 (s) |
| --- | ---: | ---: | ---: |
| M5 Metal, all 32 layers | 2.038 | 14.18 | 10.991 |
| Radeon Vulkan, all 32 layers | 1.314 | 12.64 | 11.362 |
| M5 Metal → Radeon Vulkan, 16 layers each | 1.949 | 11.40 | 13.100 |

## Current code (2026-11-16)

The public presets (`ygaraty launch --model ...`), Chrome or headless Chromium
contributors. Context 4,096 tokens and replies capped at 128–256 tokens in
every row; prompts were one short question (about 60 tokens with the template).

| Model | GPU | Workers, route | Concurrency | TTFT (s) | tok/s per chat | Combined tok/s | Check |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | Radeon 680M laptop | 2 on one GPU, WebRTC | 1 | 0.08 | 54 | — | answers coherent; — reference |
| Qwen3.5-0.8B | Radeon 680M | 2, relay | 1 | 0.08 | 40 | — | same answers |
| Qwen3.5-0.8B | Radeon 680M | 2, WebRTC over LAN (`--lan`) | 1 | 0.08 | 52 | — | same answers |
| Qwen3.5-0.8B | Radeon 680M | 2, Cloudflare quick tunnel (relay) | 1 | 0.28 | 6.5 | — | same answers |
| Qwen3.5-0.8B | Radeon 680M | 2, WebRTC | 1 / 2 / 3 / 4 | 0.09–0.25 | 50 / 33–34 / 29–34 / 26–29 | 46 / 63 / 78 / 92 | — |
| S5-Nano | Radeon 680M | 2, WebRTC | 1 / 2 / 3 / 4 | 0.39–1.19 | 16 / 9–11 / 8–9 / 6.5–7.8 | 14 / 17 / 20 / 24 | — |
| Qwen3.5-9B | RTX 3090 (Vast.ai) | 2 on one GPU, WebRTC | 1 / 2 / 4 | 0.22–1.4 | 33 / 22–25 / 16–18 | 22 / 41 / 59 | — |
| Qwen3.8-27B | RTX 3090 (Vast.ai) | 1 | 1 / 4 | 0.43–2.27 | 20 / 7.5–9.4 | 17 / 29 | answers = 2- and 4-worker runs |
| Qwen3.8-27B | RTX 3090 | 2 on one GPU, WebRTC | 1 / 2 / 4 | 0.57–1.78 | 13 / 8.4–9.2 / 6.4–7.3 | 10 / 16 / 24 | matches llama.cpp, see below |
| Qwen3.8-27B | RTX 3090 | 4 on one GPU, WebRTC | 1 / 4 | 0.95–1.84 | 12 / 6.4–7.3 | 9.5 / 24 | answers = 1- and 2-worker runs |

- **Qwen3.8-27B correctness:** greedy answers equal llama.cpp's (b12432, same
  Q4_K_M file, thinking off) for the first 37–483 characters of four answers,
  one of them entirely, then differ where two next words are nearly tied. On
  the same GPU llama.cpp decodes at 39.5 tok/s alone, against 20 tok/s here
  with one worker.
- **Qwen3.5-0.8B correctness** (2026-11-15): greedy tokens equal the
  transformers reference on the same quantized weights.
- **Concurrency fix:** before this release Qwen3.5-0.8B crashed a contributor
  with three or more simultaneous chats (Qwen3.8-27B would have too); the rows
  above are after the fix.
- **localhost.run** tunnel: the model never became ready (pieces truncated,
  tunnel expired); it is not a supported share route.
- **Ready time** (contributors joining to chat): 0.8B 67–121 s, 27B 76 s (4
  workers) to 184 s (1 worker), 9B 396 s including a 7.4 GB download.

## Earlier verified runs (research reports, pre-release code)

Same kernels' lineage, run through the experiment harness or the hosted
panel; numbers are per report and were not rerun on the current code. Links
go to the report.

### Across real networks

| Model | GPUs and places | Workers, route | Context, measured at | Concurrency | TTFT (s) | tok/s per chat | Combined | Check | Report |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-9B | 3× RTX 3060 + Quadro RTX 4000; Poland, Spain, Sweden | 4, relay via Amsterdam | 8,320; 24 / 1,024 / 8,192-token prompts | 1 | 3.7 / 8.1 / 37.3 | 1.8 / 1.7 / 1.7 | — | first 48 tokens = transformers | [092](research/092-qwen35-webgpu-four-contributors.md) |
| Qwen3.5-9B | 4× RTX 3060, Poland | 4, relay | — | 1 / 8 | — | 1.7 / 1.2–1.6 | 1.7 / 16.2 | tokens = runs alone (12,098 tokens) | [093](research/093-qwen35-interleaved-conversations.md) |
| Qwen3.5-9B | 2× RTX 3060, Poland | 2, relay | 8,320; 24 / 8,192-token prompts | 1 | 1.1 / 29.2 | 4.1 / 3.9 | — | identical across runs | [095](research/095-qwen35-two-stages.md) |
| Qwen3.5-9B | 2× / 4× RTX 3060, Poland | 2 (one copy) / 2 copies of 2 | — | 8 / 32 / 16 | — | ≥ 0.6–1.8 | 15.6 / 19.6 / 29.1 | 360/360 conversations = alone | [096](research/096-qwen35-copies-on-one-coordinator.md) |
| Qwen3.5-9B | 2× RTX 3060, Poland, different machines | 2, relay → WebRTC | 24 / 8,192-token prompts | 1 | 0.9–1.2 / 24–31 | relay 4.7, WebRTC 12.0 | — | identical | [097](research/097-qwen35-webrtc-direct-links.md) |
| Qwen3.5-9B | 2× RTX 3060, Poland | 2, WebRTC | — | 1 / 8 | — | 9.6 / 4.6 | 9.6 / 36.2 | tokens identical | [110](research/110-batched-decode-rented.md) |
| S5-Nano | RTX 3060 + RTX 3060 Ti; Poland, Sweden | 2, relay / WebRTC / TURN | — | 1 | 0.95–1.4 (31 when a link failed to open) | 3.6 / 4.0 / 3.5 | — | texts identical; some links never opened | [098](research/098-user-sessions-webrtc-routes.md) |
| S5-Nano | 2× RTX 3060, Poland | 2, relay / WebRTC | — | 1 | 0.64–0.97 | 3.4 / 9.1 | — | identical after cancel and replace | [103](research/103-fast-sessions-rollout-rerun.md) |
| Kolibri-1 | A100 80 GB, Montana; production coordinator | 1, relay | 4,096 | 1 | 0.8–1.3 | 3.5 | — | coherent; — reference | [113](research/113-kolibri-single-a100-contributor.md) |

### One machine

| Model | GPU | Workers | Context, measured at | Concurrency | TTFT (s) | tok/s per chat | Combined | Check | Report |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-9B | Radeon 680M | 4 on one GPU | 8,192-token prompt | 1 | 92 | 6.3 | — | = single-browser pipeline | [092](research/092-qwen35-webgpu-four-contributors.md) |
| Qwen3.5-9B | Radeon 680M | 1, chat path | 1,024 positions | 1 | 0.59 | 8.0 | — | — | [118](research/118-webgpu-gap-webllm-llamacpp-680m.md) |
| Qwen3.5-9B | Radeon 680M | 1, production contributor, resident decode | 64-token turns | 1 | — | 11.1 | — | tokens = non-resident | [129](research/129-resident-decode-qwen35.md) |
| Qwen3.5-9B | Radeon 680M | 2 on one GPU | — | 1 / 8 | — | 7.1 / 2.5 | 7.1 / 19.4 | tokens identical | [108](research/108-batched-decode-rows-per-thread.md) |
| Qwen3.5-9B | A100 80 GB | 1, pipeline harness | — | 1 | — | 24.4 | — | = NumPy reference (32 tokens) | [121](research/121-coalesced-matvec-kernel.md) |
| Qwen3.5-9B | A100 40 GB | 1, bench | 64 / 1,024 positions | 1 / 8 / 32 | — | 28 / — / — | 28 / 85 / 107 (Chrome); Node+Dawn 29 / 88 / 109; Deno+wgpu 17 / 47 / 58 | tokens identical across runtimes | [128](research/128-native-webgpu-a100.md) |
| TwIL-8B | Radeon 680M | 2, 3, 4 on one GPU | 4,096 | 1 | — | 6.6–7.1 | — | 32/32 tokens = reference | [101](research/101-twil-8b-dense-webgpu-family.md), [102](research/102-three-four-worker-plans.md) |
| Phi-4 | RTX 3090 | 2 on one GPU | 19-token prompt | 1 | — | 10.9 | — | 32/32 tokens = reference | [106](research/106-phi4-dense-webgpu-family.md) |
| Kolibri-1 | A100 80 GB | 1, pipeline harness, fused | 19-token prompt | 1 | — | 21 | — | 32/32 tokens = reference | [117](research/117-webgpu-fused-norms.md) |
| S5-Nano | Radeon 680M | 2 on one GPU, WebRTC | **16,384**, replies to 2,048 | 1 | 0.61 | 10.2 | — | — | [149](research/149-long-replies-full-context-local.md) |
| S5-Nano | Radeon 680M | 2, TURN with 1 / 123 / 243 ms RTT | 16,384 | 1 | 0.4 / 0.9 / 2.2 | 10.8 / 2.9 / 1.7 | — | — | [151](research/151-turn-rtt-decode-local.md) |

Kernel benchmarks (no served chat), for the ceiling: Qwen3.5-9B on an A100
reaches 13.65 ms per step (73 tok/s) at 64 positions with repacked weights
([142](research/142-k-repack-a100.md)); on the 680M 89–90 ms per step (11 tok/s)
([135](research/135-matvec-group-680m.md)). WebLLM on the same 680M: 8.9 tok/s
([118](research/118-webgpu-gap-webllm-llamacpp-680m.md)).

## Not collected yet

- **Qwen3.8-27B across machines:** every 27B run had all workers on one RTX 3090;
  no network between stages, no separate GPUs, no home links.
- **Current code over real networks:** today's runs are all on one machine;
  the cross-network numbers above are from pre-release code.
- **Long context on the current presets:** published bundles hold 4,096
  tokens; speed and TTFT were measured with short prompts only. Long-context
  results exist only for S5-Nano at 16,384 (research build) and Qwen3.5-9B at
  8,192.
- **More than 4 concurrent chats** on the current code (up to 32 in research
  benches).
- **Reference checks** for S5-Nano and Qwen3.5-9B on the current code, and
  TTFT under load for Qwen3.5-0.8B over LAN or Cloudflare with more than one chat.
- **Native contributors** (`--runtime deno`, `node`, `bun`) with the current
  presets: only research benches (A100) measured them.
- **Browsers other than Chrome/Chromium** (Firefox, Safari), Windows and macOS
  contributors, phones.
- **3-worker presets:** prepared and validated, never run.
- **Memory peaks:** GPU RAM per worker is the planner's estimate; peaks were
  not measured.
- **Training:** no timed distributed training run of the current code.
