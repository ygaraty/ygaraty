# Qwen3-Coder-30B split recovery

On 2026-12-13, a local coordinator relayed FP32 activations over SSH
between a Linux Vulkan worker (layers 0–16) and an Apple Metal worker
(layers 17–47). One chat slot, 512-token context, native workers.
Automatic placement selected the ranges for the original transfer.
The first launch and manual reconnect pinned those ranges. To repeat the
automatic placement trials, omit `--splits 0,17,48` from the command below.
The actual ranges depend on free memory.

```sh
ygaraty run qwen3-coder-30b --remote first --remote second --context 512 --splits 0,17,48 --port 8894
ygaraty status 8894
ygaraty reconnect 8894
ygaraty restart 8894
ygaraty stop 8894
```

Wait for both workers to become ready after each operation. Send a fresh
authenticated streaming request to `/v1/chat/completions` with a 32-token
output limit and one user message, “What is 7 times 8? Answer with the
number only.” Require exactly `56` after trimming whitespace and a final
`[DONE]` event. Each successful trial reported 22 prompt and 3 completion
tokens. Timings are client wall time in seconds from the HTTP request,
excluding preparation and worker startup.

| Trial | First text | Stream complete | Answer |
| --- | ---: | ---: | --- |
| First successful launch | 1.46 | 2.32 | 56 |
| Manual reconnect | 0.78 | 1.06 | 56 |
| Restart from failed state | 0.92 | 1.22 | 56 |
| Automatic placement, 15 + 33 layers | 2.24 | 2.35 | 56 |
| Live restart, 14 + 34 layers | 0.68 | 0.92 | 56 |

The first placement attempt underestimated host-visible Vulkan memory.
After transfer, the coordinator rejected the prepared MoE bundle because
the estimator only handled Qwen3.5. Adding expert weights, routing scratch
and attention state allowed the coordinator to start. Competing allocations
also blocked a retry and two live restarts with a fixed 17-layer first
stage. Automatic placement reduced the first stage to 15 layers, reusing
the larger sparse file after SHA-256 verification of the assigned ranges.
The live restart reduced it again to 14 layers and reused the cached
stage. The final planner budgets the
larger coherent heap on this Vulkan device and rechecks failed placement
once during restart.

The source was `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`, Q4_K_M,
18,556,689,568 bytes, SHA-256
`fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad`.
The coordinator used development changes on
`c66d51e3de2a3325e4f69e14c33ea0287d46752e`. SHA-256 of
`git diff -- ygaraty` was
`2cfe3b409c1160ed3e1b02ea9da6e9f4553673cb54c71d45d3e9230ac4566e85`
for launch and reconnect and
`a1c96bfd3d2ef34e8ed5d158dd82d24483cf94aadcfdbb607869592c455f978b`
for the restart from failed state. Automatic placement used
`e499941f29867e7cb2a2e5dead0f683e6106a5ef938b37dce4393469584ff900`.
Both installed workers reported 0.1.0a1.
Their Python package sources matched (SHA-256 of concatenated sorted
`.py` files
`7b26790afb739728d2e71ffd4fb04d1cc27c9220eed4e793e9faacdda9142329`).
The installed wheels did not identify an exact Git revision.

One short request per condition checks the streaming and recovery path.
Model parity, long contexts and sustained throughput require separate tests.
