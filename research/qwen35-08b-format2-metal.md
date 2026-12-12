# Qwen3.5-0.8B Tape decode on Apple M5

One Metal contributor ran all 24 layers of the Q4_K_M checkpoint in a format-2 image. Unfused projections delivered the higher median decode rate on both prompts. The quantized 0.8B native session uses the unfused path.

| Raw prompt | Fused trials (tok/s) | Unfused trials (tok/s) | Median gain from unfused |
| --- | --- | --- | ---: |
| The first five prime numbers are | 151.9, 151.8, 153.3 | 151.7, 161.1, 165.4 | 6.0% |
| The capital of France is | 153.1, 153.6, 153.8 | 166.9, 160.3, 166.4 | 8.4% |

Both variants matched llama.cpp's 16 greedy token IDs for each prompt in every trial. The table below compares every final-prompt vocabulary logit against llama.cpp Metal. The values retain numerical differences between the implementations.

| Prompt | Variant | RMS difference | Maximum absolute difference | Cosine similarity |
| --- | --- | ---: | ---: | ---: |
| Primes | Fused | 0.02645 | 0.13165 | 0.999968 |
| Primes | Unfused | 0.02645 | 0.13172 | 0.999968 |
| France | Fused | 0.03226 | 0.16438 | 0.999972 |
| France | Unfused | 0.03225 | 0.16432 | 0.999972 |

## Measurement

- The checkpoint was unsloth/Qwen3.5-0.8B-GGUF, revision `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0`, Q4_K_M SHA-256 `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`. The reference used libllama build `7a7142b` with Metal offload.
- Both runtimes used the same llama.cpp input token IDs, one sequence, context 128, greedy sampling and 16 output tokens. After prefill, the native contributor timed 15 autoregressive steps including model execution, sampling and token readback. Image loading, pipeline compilation during prefill, first-token latency, and HTTP delivery were outside the interval.
- Each prompt ran in fused, unfused, unfused, fused, fused, unfused order. The fusion switch controls the DeltaNet input and FFN gate/up projections together.
- A separate M5 loopback run exercised `ygaraty launch`, automatic `ygaraty contribute --runtime native` resolution, GPU admission, weight loading and the chat completions API. The generated reply to “What is 2 + 2?” began “The answer is **4**.”

## Replaying a checkpoint

Compile each image with `inspect_qwen35_gguf` and `compile_qwen35_direct_stage` from `ygaraty.models.qwen`. Set `target="metal"`, the complete layer range, and `fuse_projections=True` or `False`. Serialize each returned image as JSON. With the packed Metal contributor built, the primes run takes this request file:

```json
{"prompt":[760,1118,4097,9944,4947,513],"generate":16,"logits":"prompt-logits.f32"}
```

```sh
ygaraty-agent --gguf-dir "$MODEL_DIR" --replay fused.json request.json
ygaraty-agent --gguf-dir "$MODEL_DIR" --replay unfused.json request.json
```

Each run emits generated IDs and decode seconds. The optional logits file contains the final-prompt vocabulary vector in native float32 order.
