# Qwen4 single-M5 Metal decode and resident layer routing

One 24 GiB Apple M5 ran all 40 layers. The two runtimes used the same three Q4_K_M shards, raw prompt token IDs, context 2048, greedy sampling, reasoning off and MTP off. No inference crossed the network.

The [single-step M5 profile](qwen4-m5-decode-step.md) compares identical token histories and measures CPU expert calls, Metal scheduling and native GPU readbacks.

## Full-model decode

Warm throughput in tokens/s. Each Ygaraty cell uses the second occurrence of that prompt in a four-request process. The llama.cpp cell pools both reference processes by total timed tokens divided by total decode seconds. Replay feeds the exact preceding reference tokens while recording Ygaraty's greedy prediction at each position.

| Prompt | llama.cpp Metal | Ygaraty greedy | Grouped layer 0 greedy | Ygaraty replay | Grouped layer 0 replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greeting | 13.87 | 3.94 | 3.92 | 4.20 | 3.12 |
| Primes | 16.57 | 2.78 | 3.02 | 4.16 | 3.62 |

The greeting used 30 prompt IDs and eight output tokens. The primes prompt used 33 IDs and 24 output tokens. Decode timing excludes prefill and first-token selection, leaving seven and 23 timed steps respectively. The request order was greeting, primes, primes, greeting. Conversation state reset each time. File caches and CPU/GPU frequency were uncontrolled.

The separate within-process comparison replayed the primes sequence six times. Both modes warmed once before four measured trials in baseline/grouped/grouped/baseline order. Warm throughput was **2.81 tokens/s baseline** and **2.98 tokens/s grouped** (+6.1%). Only one of 40 layers changed. Two short observations per mode leave appreciable timing uncertainty.

## Isolated layer and correctness

Layer 0 processed the same reference tokens with hidden-state readback at each decode step. Warm pooled time fell from **8.16 to 3.38 ms per layer step** (122.5 to 295.4 layer steps/s). These rates measure a single layer. Full-model trials above measure generated tokens/s.

The candidate holds all 256 experts' Q4_K gate, up and down tensors for layer 0 on GPU (432 MiB). A GPU router selects and normalizes eight expert IDs. Grouped dispatches read weights by those IDs, apply SiLU gating and reduce eight weighted outputs on GPU. The shared expert follows the existing path. The baseline uses CPU top-eight selection, per-expert dispatch and a 2 GiB LRU. This comparison combines residency, routing and dispatch changes. The remaining 39 layers use the existing implementation.

- On 37 real layer inputs, all 296 selected IDs matched the CPU router. Maximum absolute normalized weight error was 4.95e-8. Worst layer-output relative L2 error was 1.44e-7 and maximum absolute error was 1.79e-7. Diagnostic readbacks were disabled in timing runs.
- Baseline and grouped Ygaraty produced identical greedy continuations for both prompts. The greeting matched all eight llama.cpp tokens.
- On primes, llama.cpp selected token 8160 first and both Ygaraty modes selected 760. With reference-history replay, the other 23 top-token choices matched. The ordinary greedy continuations differ because their histories diverge. This discrepancy also occurs with the experimental layer disabled. The earlier real-model CPU [logits comparison](qwen4-q4-k-m.md) gives context.

## Reproduction

Model revision `06c1bf24df22f0045948928730f4ac8169a81f30`, ggml-org/Qwen4-35B-A3B-GGUF. llama.cpp commit `7a7142b20f012d06e9a351e3ab0bc9b6553b9475`, Release, GGML_METAL enabled. The reference server ran with the following options:

```sh
llama-server -m "$MODEL" --host 127.0.0.1 -c 2048 -np 1 -ngl 99 \
  --cpu-moe --moe-cache-mib 2048 -ot per_layer_token_embd=CPU \
  --no-warmup -ctk f32 -ctv f32 --fit off
```

The verbose reference log selected MTL0 Apple M5, reported 41/41 layers offloaded and 17,280 MiB of CPU repacked model buffers. It disabled its requested MoE cache because no layer met its host-memory eligibility check. This result measures that Metal/CPU placement. The two runtimes use different weight execution strategies. The previous all-Metal attempt exhausted memory.

Send the arrays from [prompts.json](results/qwen4-m5-metal/prompts.json) to `/completion` as `prompt`, with `n_predict` 8 or 24, temperature 0, seed 1, `cache_prompt: false` and `return_tokens: true`. All reference responses reported zero cached prompt tokens. The prompts are “Say hello in one short sentence.” and “List the first ten prime numbers in ascending order.”

The [Ygaraty runner](../tools/webgpu/qwen4_metal_compare.ts) loads a local Qwen4 manifest and uses native C/wgpu Metal, fast Q8 kernels, 2 GiB expert cache, GPU greedy selection and skipped intermediate prompt projections. In an isolated process per mode:

```sh
deno run --unstable-webgpu --allow-read --allow-write=. --allow-ffi="$LIB" \
  tools/webgpu/qwen4_metal_compare.ts "$MANIFEST" "$LIB" prompts.json \
  ref-results.json grouped grouped.json
```

Modes include baseline, grouped, check, layer-base, layer-group and paired. Append `--replay` to baseline or grouped for the fixed-history comparison. Grouped mode is a research hook and requires this exact layer geometry. [Per-request rates, generated IDs and layer checks](results/qwen4-m5-metal/).

## Tracing the first primes token

Both prompts were rerun with the original raw IDs and settings on the same M5. These are warm decode rates from the second request for each prompt in each process. The greeting timed seven decode steps and primes timed 23. The two engines followed different continuations on primes. Each rate describes one short trial.

| Prompt | llama.cpp Metal | Ygaraty | Experimental Q8_K expert inputs | Exact greedy sequence |
| --- | ---: | ---: | ---: | --- |
| Greeting | 13.80 tok/s | 4.66 tok/s | 4.27 tok/s | All three matched 8/8 |
| Primes | 19.57 tok/s | 2.95 tok/s | 4.00 tok/s | First token differed in both Ygaraty runs |

The server chose **Here** (8160) over **The** (760) by 0.186 log-probability units. Removing optional samplers or reducing the reference prefill microbatch to one preserved its choice. Ygaraty selected **The** by 0.158 logit units. [Generated token IDs and decode seconds](results/qwen4-m5-metal/primes-parity.json).

The standalone Metal probe needed automatic flash attention and the same CPU-expert placement to reproduce the server's winning token. Its margin was 0.660, so the intermediate comparisons below apply to the instrumented graph. With flash attention disabled, the probe itself chose **The**.

At the last prompt position, the first substantial error appeared in layer 0's feed-forward output (about 1.0% relative L2). The residual error reached 6.7% after layer 3 and 20.3% after layer 39. Feeding the Metal layer-2 residuals into layer 3 reduced the error of its attention output to 0.085%. Feeding the final Metal residual into Ygaraty reproduced the two disputed output logits within 0.000002. Across all 248,320 logits the output projection had a relative L2 error of 1.72e-7.

The CPU reference quantizes inputs to its Q4_K expert dot products. A trial rounded Ygaraty's routed expert inputs and intermediate activations in blocks of 256. Layer-0 residual error fell from 0.801% to 0.325%, but final residual error rose to 21.8% and primes still began with **The**. The production kernels retain their previous arithmetic.

Expert choices also diverged. At prompt position 0, layer 11 was the first to select a different expert. Examining layers across the whole prompt, the earliest affected layer was layer 2 at position 5. Ygaraty chose expert 205 in place of 181, with just 0.00232 between the reference router scores at the cutoff. Indices start at zero. The top-eight set differed at 417 of 1,288 comparable layer/position pairs. Replacing Ygaraty’s router scores with Metal’s at every comparable position changed the first prediction to token 16 (“1”). This rules out a router-only correction for this trace. The remaining discrepancy is in values computed along the selected paths. Exact primes parity remains open.

### Reproduce the residual comparison

Build the [reference probe](../tools/webgpu/qwen4_llama_logits.cpp) against the pinned llama.cpp build with ggml CPU, backend and base libraries. Put the 33 primes prompt IDs in a whitespace-separated file. Use a fresh trace directory and a single prompt batch. Each captured layer output becomes the input to Ygaraty's next layer. This isolates layer errors while preserving within-layer recurrence across prompt positions.

```sh
QWEN4_METAL_REFERENCE=1 QWEN4_TRACE_DIR=trace QWEN4_RESIDUAL_ONLY=1 \
  ./probe "$MODEL" primes-ids.txt 33 metal-logits.f32
deno run --unstable-webgpu --allow-read --allow-ffi="$LIB" \
  tools/webgpu/qwen4_residual_trace.ts "$MANIFEST" "$LIB" \
  primes-ids.txt trace metal-logits.f32
```

## Selected expert projection parity

The first projection mismatch came from activation precision. The pinned llama.cpp Metal server places routed Q4_K experts on the CPU, where their dot products quantize groups of 256 input activations to Q8_K. Ygaraty's default GPU path multiplies by float32 activations. The experimental `reference-experts` mode applies the corresponding rounding on GPU and reuses the rounded input across the eight gate and up projections.

We captured the actual eight expert IDs at each of the 33 primes prompt positions in layer 0. For each of the 264 selections, both engines received the same feed-forward input for gate and up, and the same captured SwiGLU output for down. Each error below covers every output channel of all 264 selections.

| Projection | Baseline relative L2 | Corrected relative L2 | Corrected max absolute error |
| --- | ---: | ---: | ---: |
| Gate | 0.00961 | 2.11e-7 | 1.43e-6 |
| Up | 0.01080 | 2.30e-7 | 1.91e-6 |
| Down | 0.02444 | 1.75e-7 | 4.77e-7 |

The projection correction is opt-in. The greedy greeting matched the reference for all eight tokens, and both Ygaraty modes still opened the primes response with token 760 (**The**) while llama.cpp selected 8160 (**Here**). When fed the reference token history at every step, the corrected worker matched all 8 greeting decisions and 23 of 24 primes decisions. Only the first primes decision differed in both replay trials.

| Warm decode | llama.cpp Metal | Ygaraty baseline | Ygaraty reference experts |
| --- | ---: | ---: | ---: |
| Greeting | 15.34 tok/s | 2.90 tok/s | 2.98 tok/s |
| Primes | 14.86 tok/s | 3.19 tok/s | 2.90 tok/s |

Each cell uses the second occurrence of that prompt, with seven or 23 timed steps. One warm trial per cell and diverging primes continuations limit performance conclusions. [Projection measurements, request timings and token IDs](results/qwen4-m5-metal/expert-projections.json).

To repeat the projection test, use a fresh trace directory and the same reference probe and prompt IDs as above. The replay exits with an error if any corrected projection exceeds 1e-5 relative L2. To repeat full-model generation, pass `reference-experts` as the mode to the Metal comparison runner.

```sh
QWEN4_METAL_REFERENCE=1 QWEN4_EXPERT_LAYER=0 QWEN4_TRACE_DIR=expert-trace \
  ./probe "$MODEL" primes-ids.txt 33 metal-logits.f32
deno run --unstable-webgpu --allow-read --allow-ffi="$LIB" \
  tools/webgpu/qwen4_expert_projections.ts "$MANIFEST" "$LIB" expert-trace 0
```
