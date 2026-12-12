# Tiled Q4_K prompt projections on one M5

The fastest tiled archive configuration used 4 prompt positions and took 36.42 s to the first token. The existing four-row path took 31.92 s. At exactly the same 4-row schedule, ordinary GEMV took 32.62 s.

| Projection path | 33-token TTFT (s) | Prompt tok/s | Decode tok/s | 1,058-token TTFT (s) | Prompt tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current four-row GEMV | 1.00 | 33.04 | 22.83 | 31.92 | 33.15 | 20.14 |
| 4 | 1.11 | 29.78 | 22.85 | 36.42 | 29.05 | 20.06 |
| 16 | 1.21 | 27.38 | 22.89 | 39.17 | 27.01 | 20.12 |
| 32 | 1.28 | 25.86 | 22.92 | 41.64 | 25.41 | 20.23 |
| 64 | 1.27 | 25.95 | 22.91 | 41.94 | 25.22 | 20.19 |
| Ordinary GEMV at width 4 | 1.00 | 33.16 | 22.41 | 32.62 | 32.44 | 19.93 |
| llama.cpp | 0.18 | 186.09 | 24.06 | 1.90 | 557.44 | 23.90 |

## Execution and measurement

The experimental Metal kernel assigns one threadgroup to one output channel. It unpacks blocks of 1,024 Q4_K weights into threadgroup memory. Four SIMD groups reuse each block for all active prompt positions before advancing to the next block. Scale and minimum handling and the reduction order follow the scalar kernel. Q4_K input projections use this kernel. Other quantization formats and residual projections retain their existing implementations. A full tile contains 107 of the new Q4_K dispatches at every width. Total dispatches per full tile grow from 892 at four positions to 10,552 at 64 because other operations still execute per row. The counts describe the compiled schedule. After prefill, the ordinary single-position program generates the reply.

Each configuration used one unfused native 9B Q4_K_M Tape worker on a 24 GiB Apple M5, 2,048 context positions, greedy decoding, MTP off and 16 output IDs. The prompts and input IDs are the same as the [earlier 9B profile](qwen35-9b-batched-prefill-metal.md). A 33-token prompt has only 32 intermediate positions. The 64 configuration therefore runs its 32-position fallback on that prompt. The archive exercises every requested maximum width. Short tails fall back to smaller compiled programs and scalar steps.

One warm-up and two measured repeats ran per prompt and configuration. Width order was reversed in the first measured round. The table shows medians. TTFT starts after weight loading and includes first-use shader work; prompt tok/s is input length divided by TTFT. Decode covers the following 15 tokens. The separately run matched-width control retained the same image schedule, grid-independent row offsets, buffers and remaining kernels, and restored ordinary Q4_K GEMV dispatches. llama.cpp ran on Metal with fresh contexts and up to 512 prompt tokens per batch.

All 16 greedy IDs matched llama.cpp on both prompts at every width, including warm-ups. Maximum absolute final-prompt logit difference against the current Tape path was 0. A separate named launch and native contributor ran the 4-width session image and streamed 16 reply tokens. Its chat template used 1047 input tokens; that request is separate from the timing matrix. [Raw timings, token IDs and source identities](evidence/correctness/qwen35-9b-tiled-projection-m5.json)

The experimental compiler option is available through `compile_qwen35_direct_stage(..., target="metal", fuse_projections=False, projection_tile=4)`. The admitted session image compiler accepts the same keyword. Omit the option for the original four-row GEMV path. The first prototype failed Metal compilation due to a reserved parameter name; no timing from that build is included.
