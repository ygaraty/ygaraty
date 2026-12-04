# Qwen4 layer placement over Wi-Fi

![Completion time by layer placement and workload](results/qwen4-wifi-placement/placement-comparison.png)

## Question and protocol

Can unequal layer placement reduce Qwen4-35B-A3B Q4_K_M completion time on
Radeon 680M + Apple M5, and how do the best placements behave with two chats?
This experiment uses the native Deno/WebGPU `ygaraty qwen4` runtime, text only,
no MTP, `--kernels fast-q8`, and a 1 GiB expert cache per process. The 11.52 GB
n-gram table stays on CPU/disk. No GPU profiling is enabled during these trials.

Splits denote **Linux layers / M5 layers**: 16/24, 20/20, 24/16 and 28/12.
The embedding remains on Linux and the output head on M5. Layer count is not
an equal-compute measure: the model mixes layer types and the final stage has
additional output work.

Source and model pins match the [Q8 kernel experiment](qwen4-kernel-profile.md).
Both hosts verified candidate archive SHA-256
`c578e3339876e12ac33ac3c92cf71f7abdbc17e1f1b1abbcd3202126e4c0c68e`;
this is an uncommitted candidate, not a released version. Both use Deno 2.9.8
with hardware GPUs (Metal on M5, Vulkan/RADV on Linux).

Prompt: `Say hello in one short sentence.`, 30 encoded tokens, greedy,
8 generated tokens, 37 processed positions. Each run starts fresh processes and
expert caches; filesystem caches are not flushed. The final worker is ready
before client timing begins. Completion includes client initialization through
decoded text; decode rate is seven tokens divided by the last seven step times.
The CLI prints the reply at completion, so internal first-token timing is not
user-visible streaming latency.

Correctness is checked with eight full-vocabulary logit vectors per split
against the 20/20 reference: identical generated tokens and relative L2 ≤ 1e-3.
Timing runs use token-only responses and require every one of their 37 logit
hashes to match the corresponding placement's numerical run. This does not
resolve the previously documented gap against llama.cpp CPU logits.

Single-chat timing order: 20/20, 16/24, 24/16, 28/12, then reverse order.
Select the two lowest mean completion times for concurrency; retain all trials.
The short workload and two repeats per placement do not establish general model
quality, long-context performance or statistical significance.

## Transport and stability

All inference and management connections use Wi-Fi addresses. Routes were checked
on Linux (`wlp3s0`) and M5 (`en0`), including the live direct HTTPS socket.
No Thunderbolt inference path, SSH forwarding or WebRTC is used.

An earlier experiment encountered a controller-firmware kernel panic. Wi-Fi
routing avoids that tested Thunderbolt data path but **cannot guarantee absence
of kernel panics**. Runs use bounded process lifetimes, memory checks and no
intrusive GPU profiling. Physical cable presence and unrelated OS activity are
not controlled by this benchmark. Runtime stability is an observation, not a
hardware safety guarantee.

## Two-chat meaning

Qwen4 currently holds one conversation per worker process. Two chats therefore
use two independent Linux/M5 worker pairs, separate ports and separate recurrent
and KV state, on the same two physical GPUs. Weights and expert caches are
allocated separately. This is **not shared-weight batching or a shared pipeline
scheduler**. It tests existing concurrent capacity and exposes its memory cost.

Both clients start together from one Linux launcher. Pair completion is wall time
from spawning the clients until both finish. Aggregate completion throughput is
16 generated tokens divided by that interval, including prefill and startup.
Per-chat decode rates remain separate; summing rates with different intervals
would not be a measured aggregate decode rate.

## Reproduction

Follow the [Qwen4 LAN setup](../docs/qwen4.md#two-workers-on-a-lan), using the
M5's Wi-Fi address and a trusted certificate for that address. For each boundary
`SPLIT` in `16 20 24 28`, start a fresh final worker:

```bash
# On M5; MODEL and TLS are local paths from the setup guide.
SPLIT=24
PORT=18875
ygaraty qwen4 worker --gguf "$MODEL" --first-layer "$SPLIT" \
  --bind "$M5_IP" --port "$PORT" \
  --cert "$TLS/cert.pem" --key "$TLS/key.pem" --auth-file "$TLS/auth.key" \
  --expert-cache-mib 1024 --kernels fast-q8
```

Then run Linux with the same boundary and port:

```bash
SPLIT=24
PORT=18875
ygaraty qwen4 run --gguf "$MODEL" --num-workers 2 --split "$SPLIT" \
  --worker-url "https://$M5_IP:$PORT/step" \
  --ca "$TLS/cert.pem" --auth-file "$TLS/auth.key" \
  --expert-cache-mib 1024 --kernels fast-q8 \
  --response-format token --verify-logits \
  --prompt "Say hello in one short sentence." --max-tokens 8 \
  --report "split-$SPLIT-trial-1.json"
```

Restart the final worker before every request. Use unique report names. For two
chats, launch two fresh final workers on different ports and start two Linux
clients together, each using its assigned port and report filename. Do not send
two conversations to the same worker or run them with inconsistent boundaries.
The paired test duplicates weight/cache allocations and needs additional memory.

## Numerical validation

All four placements produced `Hello! How can I help you today`, stopped at the
eight-token cap, with identical token IDs. Relative to 20/20:

| Linux/M5 layers | Worst absolute logit difference | Worst relative L2 |
| --- | ---: | ---: |
| 16/24 | 1.550e-5 | 1.194e-6 |
| 20/20 | 0 | 0 |
| 24/16 | 1.431e-5 | 8.983e-7 |
| 28/12 | 1.287e-5 | 1.039e-6 |

These compare eight full-vocabulary vectors per placement, not only top tokens.
See [per-step metrics](results/qwen4-wifi-placement/correctness.json).

## Single-chat timing results

| Linux/M5 layers | Trial completion (s) | Mean completion (s) | Mean decode (tok/s) | Tracked GPU MiB, Linux / M5 |
| --- | --- | ---: | ---: | ---: |
| 16/24 | 40.932 / 41.197 | 41.064 | 0.956 | 2042 / 3049 |
| 20/20 | 38.594 / 38.185 | 38.389 | 1.037 | 2290 / 2800 |
| 24/16 | 37.295 / 37.231 | 37.263 | 1.074 | 2539 / 2552 |
| 28/12 | 35.467 / 35.572 | **35.519** | **1.121** | 2787 / 2303 |

28/12 is the fastest tested placement: **7.5% shorter completion and 8.1% higher
decode rate than 20/20**. 24/16 is the runner-up. These two advance to concurrency.
Every timed run matches all 37 logit hashes from its corresponding correctness
run. Wi-Fi RX error counters did not increase.

GPU numbers are tracked buffer peaks per process, not total system RAM, driver
allocation or measured hardware VRAM residency. Radeon 680M has shared-memory
access; duplicating processes can exceed dedicated VRAM and must be measured.
See [single-chat data](results/qwen4-wifi-placement/single-summary.json).

## Two concurrent chats

| Linux/M5 layers | Pair completion, trials (s) | Mean pair completion (s) | Mean per-chat decode (tok/s) | Aggregate completion throughput (tok/s) |
| --- | --- | ---: | ---: | ---: |
| 24/16 | 38.968 / 39.561 | 39.265 | 1.022 | 0.407 |
| 28/12 | 36.863 / 36.357 | **36.610** | **1.113** | **0.437** |

Aggregate completion throughput includes prefill/startup: 16 generated tokens
divided by mean pair completion. It must not be compared directly with decode-only
tokens/s. Compared with completing one request at a time, two chats deliver about
**1.90× completed-token throughput at 24/16 and 1.94× at 28/12**. The pair finishes
5.4% and 3.1% later, respectively, than the corresponding single-chat mean.

Each of the eight concurrent requests matches all 37 logit hashes from its
placement's numerical reference. Both requests start within 0.3 ms of each other
in each paired trial. Live sockets confirmed two separate Wi-Fi HTTPS connections.
The two-pair order was 28/12, 24/16, 24/16, 28/12.

This gain is consistent with overlapping independent requests and filling idle
intervals, but these measurements do not isolate the gain's cause. They do not
prove shared-weight batching or a new pipeline scheduler. Both chats used the
same prompt; diverse prompts, sustained traffic and fairness remain untested.

Sum of tracked process GPU-buffer peaks (not measured simultaneous device
residency): 24/16 uses 5077 MiB Linux / 5104 MiB M5; 28/12 uses 5574 / 4607 MiB.
The sampled M5 free-memory percentage stayed at least 36% during paired trials.
The harness would stop below 15% on M5 or 4 GiB available system RAM on Linux;
neither threshold was reached. Free-memory percentage does not measure GPU
health and cannot guarantee freedom from driver failures.

See [concurrent trial data](results/qwen4-wifi-placement/concurrent-summary.json).

## Conclusion and cleanup

**Use 28 Linux layers / 12 M5 layers for this tested workload.** It is the best
of the four measured choices, not a proven global optimum. Two independent worker
pairs nearly double completion throughput while preserving per-chat decode speed,
at the cost of duplicated weights, state and caches.

No new M5 panic or reboot was observed during this Wi-Fi experiment. All test
workers and ports were verified stopped, temporary credentials removed, and
model caches retained. No paid resources were used. This observation is not a
guarantee against future OS, firmware or hardware failures.

The single chart uses one metric: workload completion time. Each stacked bar
shows mean Linux and M5 elapsed stage durations plus remaining wall time. For
two-chat bars, stage durations come from the longer-running request in each trial;
the remainder closes to pair wall time. These are elapsed durations, not GPU busy
time or sums of work across concurrent requests. End ticks show individual trials.
The cream, forest and terracotta colors follow [ygaraty.com](https://ygaraty.com)'s
CSS variables. Rebuild the [PNG](results/qwen4-wifi-placement/placement-comparison.png)
and [SVG](results/qwen4-wifi-placement/placement-comparison.svg) with
`python research/results/qwen4-wifi-placement/plot.py` (requires matplotlib).
