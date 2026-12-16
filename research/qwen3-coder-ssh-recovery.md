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

## Native SSH validation for P9 and P10

The coordinator and both managed worker installations used
`d96fa2e371351ccdcf119caea3fdf6aee561774c`. The two workers were an
Apple M5 (24 GB, Metal) and a Ryzen 9 PRO 6950H (Radeon 680M, Linux
RADV Vulkan). Both retained their cached weights through the update.
Each run used one chat slot. Startup times below run from the CLI
invocation to the first ready status, sampled about once per second.
Worker allocations are bytes reported at load. These workers do not
sample peak allocation during generation, so separate first-request
and warm peak measurements are unavailable.

### Inkling-2-Mini recovery

```sh
ygaraty run inkling-2-mini --remote metal --remote vulkan --generate 1024 --bg
```

Here `metal` and `vulkan` are example SSH profiles. The IQ4_NL GGUF
had SHA-256 `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`.
Metal held layers 0–17 (11,832,584,272 bytes) and Vulkan held 18–23
(6,211,166,032 bytes). Both were ready after 55.7 s.

In Chrome 158, the test closed only the Vulkan SSH tunnel during a reply
to “What is the capital of France? Give a one-sentence answer.” Metal
stayed ready. After heartbeat expiry at about 90 s, chat showed the
missing range and kept Retry disabled. Both workers were ready at 94 s.
The browser had sent one completion request. Clicking Retry sent exactly
one more and the answer named Paris.

A full `ygaraty restart` reused both ranges without transferring weights
and reached readiness in 46.7 s. A fresh arithmetic request returned
4 for 2 + 2, with extra reasoning despite the number-only instruction.
The session was stopped before the Qwen runs.

### Qwen3-Coder-30B context checks

Use the Q4_K_M file identified above. Reverse the worker order for
Qwen. Run the preview and launch for each context separately, stopping
the first session and waiting for worker memory to return before switching.

```sh
ctx=2048  # repeat with 8192
ygaraty run qwen3-coder-30b --remote vulkan --remote metal --splits 0,17,48 --context "$ctx" --generate 1024 --dry-run --live
ygaraty run qwen3-coder-30b --remote vulkan --remote metal --splits 0,17,48 --context "$ctx" --generate 1024 --bg
```

The fixed split reused the verified Vulkan stage and the Metal source
with zero weight transfer. Automatic placement proposed 19/29 layers,
requiring another transfer and leaving only about 0.1 GiB on Vulkan
at 8,192. An initial 8,192 launch shortly after stopping the 2,048
session failed placement with only 5.13 and 4.05 GiB usable. The next
live preview after cleanup passed without a budget override.

The full 48-layer NumPy `StageReference` used FP16 KV, the checkpoint
chat template and greedy decoding on the same arithmetic prompt as above.
The 32-token request cap overrides the 1,024-token server default.
Reference IDs were 20, 21 and 151645 (5, 6, end of message).

Each fresh launch used cached weights and a new process. Each request
used a new conversation and temperature zero. All eight streams emitted
`5` then `6`, finish reason `stop` and `[DONE]`, with 22 prompt and
three generated tokens. No visible divergence occurred. The API does
not expose the raw stop ID. The preview columns show estimated headroom
after reserves. Allocations are actual worker reports at startup.

| Context | Ready (s) | Vulkan preview (GiB) | Metal preview (GiB) | Vulkan bytes | Metal bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 46.1 | 0.95 | 1.37 | 6,742,908,560 | 12,115,416,208 |
| 8,192 | 41.6 | 0.81 | 0.85 | 7,008,722,576 | 12,557,390,992 |

| Context | Request | Server TTFT (s) | Client first text (s) | Client total (s) | Server decode (tok/s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,048 | First | 0.780 | 0.789 | 0.907 | 17.0 |
| 2,048 | Warm 1 | 0.706 | 0.712 | 0.827 | 17.2 |
| 2,048 | Warm 2 | 0.707 | 0.711 | 0.822 | 18.2 |
| 2,048 | Warm 3 | 0.890 | 0.894 | 1.006 | 17.9 |
| 8,192 | First | 0.838 | 0.845 | 0.967 | 16.3 |
| 8,192 | Warm 1 | 0.796 | 0.799 | 0.913 | 17.7 |
| 8,192 | Warm 2 | 0.727 | 0.731 | 0.837 | 19.0 |
| 8,192 | Warm 3 | 0.764 | 0.768 | 0.872 | 19.6 |

These short requests check both configured capacities. They leave most
of the context unused. Decode rates span only two steps after the first
token and cannot predict sustained coding speed.
