# Qwen3.5-9B feed-forward gate on M5

A 32-token × 32-output-channel Metal tensor tile ran the first layer’s Q4_K gate projection **6.40× faster** than the native four-row Tape kernel. Both kernels consumed the same packed weights and 512 saved FP32 activation rows. Each produced 6,291,456 FP32 values.

| Projection | GPU time, median | Worst token relative L2 error vs FP32 |
|---|---:|---:|
| Tape four-row GEMV | 89.78 ms | 0.00013% |
| Metal tensor matmul | 14.03 ms | 0.02822% |

## What ran

One Apple M5, macOS 27.0.1. The input was the first 512 archive prompt IDs from the [previous 9B experiment](qwen35-9b-tiled-projection-metal.md). A llama.cpp Metal graph callback at revision `7a7142b` saved the inputs, packed weights and output of `blk.0.ffn_gate.weight` from the 9B Q4_K_M checkpoint. The matrix has 4,096 input features and 12,288 output channels.

Both paths began with GPU-accessible buffers. Tape used the production `gemv_Q4_K` shader and 128 four-token dispatches. The candidate used one dispatch with four SIMD groups per threadgroup. Each threadgroup unpacked 32 × 32 weight tiles into FP16 shared memory, converted activation tiles to FP16 and accumulated the matrix products into FP32. Unpacking and conversion are included in the timing. Both paths used one command buffer per trial. Metal GPU start/end timestamps exclude loading, shader compilation, CPU submission time and output verification. Two warm-up rounds preceded ten measured rounds with alternating order. The result covers the isolated projection. Full-model TTFT, decode and generated tokens require a separate integration test.

## Numerical checks

Every output was finite. The tensor kernel’s relative L2 error against Tape was 0.02136% globally and 0.02821% on the worst token. The largest absolute difference was 0.000361. Both kernels passed the 0.2% worst-token relative L2 criterion against an independent CPU calculation using GGML’s Q4_K dequantizer and Accelerate FP32 SGEMM.

Both kernels exceeded that criterion against the saved llama.cpp Metal output. The worst-token differences were 0.8470% for Tape and 0.8472% for the tensor kernel. The saved llama.cpp output itself differed from the independent FP32 result by 0.8467% on its worst token. The source of that reference deviation remains unresolved. The verifier retains the failed comparison and exits nonzero. The offline Metal compiler component was unavailable on the test host. The measured runs used Metal runtime shader compilation.

## Reproduction

The [harness](src/qwen35_projection_m5/) uses the public shader from Ygaraty base `831bd4d03d3e7d9a2d4986398e272a29f2d3b2c3`. Use the shader hashes in the [raw trials and errors](evidence/correctness/qwen35-9b-tensor-gate-m5.json) to identify the tested working tree. In an empty run directory, copy the harness files and set `REPO` to the Ygaraty checkout, `LLAMA` to the matching llama.cpp checkout with its shared libraries in `build/bin`, and `MODEL` to the checkpoint documented in the previous 9B experiment.

```sh
python3 -c 'import json,sys; print(*next(r for r in json.load(open(sys.argv[1]))["reference"] if r["name"]=="archive")["ids"][:512])' "$REPO/research/evidence/correctness/qwen35-9b-tiled-projection-m5.json" > input.ids
clang++ -std=c++17 capture.cpp -I"$LLAMA/include" -I"$LLAMA/ggml/include" -L"$LLAMA/build/bin" -Wl,-rpath,"$LLAMA/build/bin" -lllama -lggml-base -o capture
./capture "$MODEL" input.ids > shape.txt
python3 assemble.py "$REPO/ygaraty/backends/native"
clang++ -fobjc-arc -framework Metal -framework Foundation replay.mm -o replay
./replay > times.txt
clang++ -std=c++17 -DACCELERATE_NEW_LAPACK -framework Accelerate oracle.cpp -I"$LLAMA/ggml/include" -L"$LLAMA/build/bin" -Wl,-rpath,"$LLAMA/build/bin" -lggml-base -o oracle
./oracle
python3 verify.py "$REPO/ygaraty/backends/native" > result.json
```
