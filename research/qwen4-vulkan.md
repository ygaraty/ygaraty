# Faster Qwen4 decode on Radeon 680M and M5

Linux ran layers 0–27 on Radeon 680M Vulkan with a 2 GiB GPU expert cache. Apple M5 ran layers 28–39 and the output head, using Metal and four packed CPU expert threads. The M5 hosted the coordinator. Direct authenticated HTTPS used Wi-Fi in both directions. The only execution change was the Linux Q8 matrix-vector kernel.

| Prompt | Previous tok/s | Fresh control tok/s | Optimized tok/s | Previous completion | Fresh control completion | Optimized completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greeting | 5.61 | 5.64 | 7.32 | 4.64 s | 4.60 s | 3.78 s |
| Primes | 5.43 | 5.39 | 6.54 | 8.01 s | 8.05 s | 6.75 s |

## Where Linux waited

Greeting Linux stage time fell from 98.3 to 76.7 ms per warm decode token. Time blocked in readback fell from 44.0 to 26.9 ms. Primes Linux stage time fell from 99.6 to 81.3 ms per warm decode token. Time blocked in readback fell from 43.9 to 27.4 ms. The readback waits for queued GPU work before the host can select experts or send a stage boundary. File reads and command submission also contribute to stage time.

Hardware timestamps identified Q8_0 matrix-vector projections as the largest GPU kernel group in the control. Across the 28 layers, their summed duration fell from 37.5 to 18.9 ms (49% lower). This separate diagnostic processed token 9419 followed by token 0 and timed the second position. Each of its 1,936 dispatches ran separately to collect timestamps. Service timings above used normal queue scheduling.

The contributor uses the existing coalesced Q8_0 kernel with 32 threads per row and eight lanes reading consecutive packed words. This activates automatically in native Linux fast-Q8 mode for RADV Rembrandt. The six projection microbenchmarks used real checkpoint weights, a fixed input vector and repeated dispatches. Relative L2 error against the previous kernel was below 1e-6 for the selected geometry on all six. Coalescing changes floating-point summation order.

## Protocol and correctness

- Qwen4-35B-A3B Q4_K_M ran greedy, text-only, MTP off, with pipelined prefill, skipped intermediate prompt projections and token-only responses. Each fresh session ran greeting, primes, primes, greeting, greeting, primes. The first two requests warmed the workers. The timing table pools decode tokens over elapsed decode time and averages end-to-end client completion time, excluding server startup.
- Two optimized and two clean control sessions contributed four warm requests per prompt per build. Their timing order was optimized, control, optimized, control. Host-profile sessions and an initial control that could overlap a diagnostic were excluded. Wi-Fi latency and OS caches vary between sessions.
- “Say hello in one short sentence.” used 30 prompt IDs and eight output IDs. “List the first ten prime numbers in ascending order.” used 33 prompt IDs and 24 output IDs. Decode rates exclude the first output token. All recorded requests matched the respective saved Ygaraty token sequence, including warmups.
- Across the 8,192 floats sent by Linux at the separately replayed boundary, relative L2 error was 2.99e-07. The service runs verified token IDs. Full-vocabulary logit equivalence was outside this comparison.
- The Radeon hardware check compares the scalar-reference, prior vectorized and coalesced Q8 paths with float64 dot products on three shapes, including output-offset sentinels. Run `tools/webgpu/qwen4_matvec_check.ts` with Deno WebGPU and the native library to repeat it.

[Previous Wi-Fi benchmark](qwen4-m5-wifi-rerun.md) · [Per-request timings, token IDs, source hashes and Vulkan profiles](results/qwen4-vulkan/wifi-28-12.json).
