# Qwen3.5-family 32K retrieval on Apple M5

The subsequent [four-token 0.8B prefill experiment](qwen35-08b-prefill-four-metal.md) reduces near-full model TTFT to 165.76 s. The table below preserves the original serial baseline.

## Results

| Model | Tape TTFT (s) | llama.cpp TTFT (s) | Tape peak footprint (GiB) | llama.cpp peak footprint (GiB) | RMS logit error | Cosine | Greedy IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3.5-0.8b | 265.04 | 11.40 | 1.15 | 0.63 | 0.04931 | 0.999838 | 8/8 |
| s5-nano | 956.75 | 63.92 | 4.13 | 1.29 | 0.04241 | 0.999805 | 8/8 |
| qwen3.5-9b | 1665.78 | 68.41 | 6.41 | 1.30 | 0.03362 | 0.999876 | 8/8 |

All three retrieved **purple**. The [machine-readable results](evidence/correctness/qwen35-32k-m5.json) include maximum resident set size, peak footprint, worst logit error, token IDs, checkpoint revisions and SHA-256 values. A single retrieval location measures this archive and question.

## Experiment

One 24 GiB Apple M5 runs one chat at a time with the Q4_K_M weights, all text layers on Metal, a 32,768-position cache and greedy decoding. Each input contains 32,640 tokens. A shipping archive records a locker color after row 800, then asks for that color at the end. The fact starts at zero-based token 13,513. The color appears once, at position 13,522, more than 19,000 tokens before the answer. The llama.cpp tokenizer constructs the complete input once. Both executors receive those exact IDs, including the user and assistant chat markers.

The llama.cpp Metal reference submits up to 512 prompt tokens together. The Ygaraty format-2 path runs the decode program once per prompt token, including the output projection, with unfused projections and persistent recurrent state and FP16 attention KV. This experiment measures the cost of those complete prefill paths. Long attention computes the causal softmax in 128-position tiles and merges the normalized results using each tile's log partition function.

We grade retrieval through the first end-of-message token and record eight greedy IDs, including any continuation after that marker. We also compare **every** final-prompt vocabulary logit. The acceptance criteria are correct retrieval, equal top token, RMS error at most 0.1 and cosine similarity at least 0.999.

TTFT here is model-prefill wall time from a loaded model to the first result. Each executor gets a new process and an empty context. These timings include first-use kernel work during the prompt. macOS `/usr/bin/time -l` records peak physical footprint and maximum resident set size over the process lifetime. File-backed weights can contribute to RSS differently from physical footprint. Neither measure isolates GPU allocations. For 0.8B, S5 and 9B respectively, peak RSS was 0.73, 3.05 and 4.50 GiB for Tape and 1.12, 3.78 and 6.52 GiB for llama.cpp. The table uses the awake repeat for 0.8B and one trial per executor for each larger model.

## Native launch

For an explicitly requested extended window, the coordinator checks the published manifest against the verified tensor layout and SHA-256 hashes for every weight piece. The public 0.8B, S5 and 9B bundles had 323, 433 and 437 pieces respectively, all identical to the weights used in the corresponding direct GGUF image. Default public sessions retain their 16,384-token manifest. A 32K named session prepares a separate local manifest, hosts the weights and admits one full-model Metal Tape contributor.

During prefill the contributor reports how many input tokens it has processed. The coordinator renews the request's idle deadline only for increasing counts on the current slot, generation and epoch. Streaming clients receive SSE keep-alive comments while they wait. The first generated text still determines streamed TTFT.

### Streamed chat through launch

Each named preset started a loopback coordinator with one native contributor. The archive was submitted as chat text. Tokenizing the complete message merged one token at a line boundary, giving 32,639 input tokens. The 9B endpoint check used a short arithmetic prompt. The 32,640-token 9B retrieval and logit comparison appear in the model results above.

| Model | Input tokens | First streamed text (s) | Reply |
| --- | ---: | ---: | --- |
| qwen3.5-0.8b | 32,639 | 261.33 | purple |
| s5-nano | 32,639 | 960.83 | purple |
| qwen3.5-9b | 23 | 1.61 | 4 |

## Reproduction

Build [the reference](src/qwen35_context/reference.cpp) against the Metal build of libllama used for comparison. In a separate directory for each checkpoint, run the oracle and keep its request and vocabulary vector.

```sh
/usr/bin/time -l "$REFERENCE" "$GGUF" > reference.out 2> reference.log
```

Compile a single full-model image from the same GGUF. The script below reads the checkpoint path from the command line.

```sh
python - "$GGUF" <<'PY'
import json
import sys
from pathlib import Path
from ygaraty.models.qwen import compile_qwen35_direct_stage, inspect_qwen35_gguf

model = inspect_qwen35_gguf(sys.argv[1], context=32768)
image = compile_qwen35_direct_stage(
    model, 0, model["config"]["layers"], target="metal", fuse_projections=False
)
Path("image.json").write_text(json.dumps(image))
PY
/usr/bin/time -l "$AGENT" --gguf-dir "$(dirname "$GGUF")" \
  --replay image.json request.json > tape.out 2> tape.log
python "$REPO/research/src/qwen35_context/compare.py" .
```

The native executable builds with `sh ygaraty/backends/native/agent/build_packed_metal.sh "$AGENT"` from the repository. Replay reports prefill separately from the seven subsequent decode steps.

## Diagnostic runs

The first raw-text 0.8B reference emitted chat markers before answering. The measured trials use the non-thinking chat template in both runtimes. An early native replay reached 3.1 GiB RSS after 51 seconds. Scoping temporary Objective-C readback objects to a per-call autorelease pool stopped this growth. A serial-attention pilot was stopped before the end of prefill. The numerical comparison uses the tiled kernel. The first complete 0.8B replay crossed multiple macOS maintenance sleep intervals. Its active-clock prefill took 267.96 s and the process took 955.19 s of wall time. It contributes correctness evidence. Subsequent timing trials hold an AC sleep assertion for the duration of the process.
