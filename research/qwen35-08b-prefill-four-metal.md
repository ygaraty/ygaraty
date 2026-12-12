# Four-token prompt batches on one M5

Qwen3.5-0.8B Q4_K_M processes a 32,640-token prompt in **165.76 seconds** using the unfused format-2 Metal Tape executor. The previous single-token path took **265.04 seconds**. Both produced identical final-prompt FP32 logits and eight identical greedy IDs, including the retrieved answer, “purple”.

| Prompt path | 257 input tokens, seconds | 32,640 input tokens, seconds | Long prompt tokens/s |
| --- | ---: | ---: | ---: |
| Serial, vocabulary projection at every position | 1.72 | 265.04 | 123 |
| Serial, final vocabulary projection only | 1.06 | 196.85 | 166 |
| Four-token prompt batches, final projection only | 0.81 | 165.76 | 197 |
| llama.cpp Metal | — | 11.40 | 2,864 |

Skipping intermediate vocabulary projections and sampling saved 68.20 seconds. Four-row execution saved a further 31.09 seconds. The reference still processes this prompt 14.5 times faster. Peak physical footprint was 1.19 GiB for the batched run and 1.15 GiB for the original replay on the 24 GiB M5.

The named launch and native contributor also served the archive through the streaming chat API. With 32,639 input tokens, the first text was “purple” at **165.32 s**, down from 261.33 s on the previous build.

## Execution

For each group of four intermediate prompt positions, Tape emits a layer-by-layer program. Quantized input and feed-forward gate/up projections use a single two-dimensional dispatch per matrix. Independent row groups run the existing GEMV kernel. This prototype relies on the GPU cache for weight reuse. It does not implement a tiled matrix-matrix kernel. Each row has private activation storage. DeltaNet updates its shared state in token order, and attention uses the absolute position of each row. The terminal input token executes the ordinary decode program to produce the first reply. Short tails run one row at a time. This path is enabled automatically on single-stage unfused 0.8B Metal Tape images.

## Reproduction and limits

Use the [32K archive procedure](qwen35-32k-metal.md#reproduction) to compile an unfused full-model Metal image and construct the reference IDs. Run the same eight-output replay with the compiled image. For the scalar final-projection-only control, remove the optional `prefillFour` field from a copy of the image. Removing both `prefillFour` and `prefillSingle` restores the serial decode schedule. The recorded serial reference used the original image with its smaller scalar scratch allocation.

Short trials used the first 257 archive tokens twice per mode, in serial/skip/four/four/skip/serial order. The table shows medians. Each long variant ran once, with an empty context, a new process and an AC sleep assertion. Serial and llama.cpp long timings come from the earlier awake trial. The trial clock starts after weight loading and stops after the first token readback. The all-vocabulary comparison against llama.cpp gave RMS 0.04931 and cosine 0.999838. Both new replay paths matched the original Tape logit file byte for byte. The live build adds validation for row offsets. Individual timings, peaks, tokens, hashes and source identities are in the [benchmark record](evidence/correctness/qwen35-08b-prefill-four-m5.json).
