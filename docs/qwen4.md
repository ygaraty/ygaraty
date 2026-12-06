# Qwen4: experimental text inference

Ygaraty can run **Qwen4-35B-A3B Q4_K_M** on one native WebGPU worker or
split its 40 layers across two workers. This is an experimental, one-conversation
command, separate from `ygaraty launch`. Browser invitations, web chat and the
OpenAI-compatible server are not integrated for Qwen4 yet.

The initial implementation supports text only, greedy generation and at most
2,048 total tokens. It does not execute vision, MTP or long-context sparse QSA.
It streams selected experts and keeps the 11.52 GB n-gram table on CPU/disk,
reading only the rows needed by each token. The decoded row cache is bounded
to 16 MiB. Both workers currently need all three local GGUF shards.

## One worker

From this source checkout, install the optional tokenizer dependency:

```bash
python -m pip install -e '.[qwen4]'
```

Install Deno 2 with hardware WebGPU support. The measured version was 2.9.8.
Download all three `Qwen4-35B-A3B-Q4_K_M-*.gguf` files from the
[pinned GGUF release](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/06c1bf24df22f0045948928730f4ac8169a81f30).
Keep them together; they occupy 32.90 GB. No remote model Python code is needed.
Set `MODEL` to the first shard on this machine:

```bash
export MODEL="$HOME/models/qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
ygaraty qwen4 run --gguf "$MODEL" --num-workers 1 \
  --prompt "Say hello in one short sentence." --max-tokens 8
```

`--max-tokens` accepts 1–64. `--report result.json` saves token IDs and timings;
an existing report is never overwritten. The prompt is encoded with reasoning
off. Output is printed when generation finishes, not streamed to the terminal.
GPU buffer measurements do not include filesystem cache, driver allocations or
all host RAM; they are not minimum system-memory requirements.

## Two workers on a LAN

Run the final 20 layers on the M5 and the first 20 on Linux. Use a reachable
LAN address; Thunderbolt requires working IP connectivity on both machines.
Inference uses direct authenticated HTTPS and binary float32 residual streams,
not an SSH data tunnel or WebRTC. The Linux client initiates the connection.
The final worker selects the greedy token and returns its four-byte ID by
default. `--response-format logits` on the client restores full-logit responses
for numerical inspection.

On the M5, set `M5_IP` to its reachable address and create private LAN credentials:

```bash
export M5_IP=192.0.2.20 # replace with the M5's actual LAN address
python - <<'PY'
import os, secrets
from pathlib import Path
from ygaraty.backends.webgpu.lan import lan_certificate
os.umask(0o077)
directory = Path.home() / ".local/share/ygaraty/qwen4-lan"
lan_certificate(directory, os.environ["M5_IP"])
key = directory / "auth.key"
if not key.exists():
    key.write_text(secrets.token_hex(32) + "\n")
PY
export TLS="$HOME/.local/share/ygaraty/qwen4-lan"
ygaraty qwen4 worker --gguf "$MODEL" --first-layer 20 \
  --bind "$M5_IP" --port 18874 \
  --cert "$TLS/cert.pem" --key "$TLS/key.pem" --auth-file "$TLS/auth.key"
```

Copy **only `cert.pem` and `auth.key`** to the Linux client through your existing
SSH connection. Keep the TLS private `key.pem` on the M5 and keep `auth.key`
private. On Linux, set `MODEL`, `TLS` and `M5_IP` to its local model, copied
credential directory and the same server address:

```bash
ygaraty qwen4 run --gguf "$MODEL" --num-workers 2 --split 20 \
  --worker-url "https://$M5_IP:18874/step" \
  --ca "$TLS/cert.pem" --auth-file "$TLS/auth.key" \
  --prompt "Say hello in one short sentence." --max-tokens 8 \
  --report qwen4-two-workers.json
```

Restart the worker before each new conversation, including after a failed or
cancelled run. There is no state reset, concurrency, recovery or scheduler in
this initial command. Stop the worker with Ctrl+C when finished. Worker startup
does not preload every weight; the first token includes lazy loading.

## GPU expert caching

Add `--expert-cache-mib 1024` to **both** the `worker` and `run` commands to
retain up to 1 GiB of packed expert weights on each GPU. Each setting applies
only to that process; different GPUs can use different budgets. The default
is `0`, which streams every selected expert as before. Weights enter the LRU
on first use; evicted experts are read and uploaded again when needed.

The budget covers retained expert buffers, not dense weights, recurrent/KV
state, current expert operands, upload staging or driver allocations. Choose a
budget that leaves room for those allocations. The n-gram table remains on
CPU/disk regardless of this setting. Restarting a worker clears its cache.

For a reproducible two-worker comparison:

```bash
# Start the M5 worker with --expert-cache-mib 1024 as well.
ygaraty qwen4 run --gguf "$MODEL" --num-workers 2 --split 20 \
  --worker-url "https://$M5_IP:18874/step" \
  --ca "$TLS/cert.pem" --auth-file "$TLS/auth.key" \
  --expert-cache-mib 1024 --response-format token --verify-logits \
  --prompt "Say hello in one short sentence." --max-tokens 8 \
  --report qwen4-cached.json
```

`--verify-logits` records a SHA-256 hash of the full final-stage logits for
every step, even with token-only responses. It adds verification work and is
intended for comparisons. Reports include local and remote cache hits, misses,
uploaded bytes, GPU buffer peaks, response payload bytes and client completion
time. Exact hash equality is useful for same-hardware runs; it is not a
cross-device floating-point tolerance test.

See the [expert-cache and token-response benchmark](../research/qwen4-expert-cache.md)
for the measured Linux/M5 Thunderbolt comparison.

See the [Qwen4 validation report](../research/qwen4-q4-k-m.md) for numerical
results, measured timings and remaining gaps. This is not a general model-quality
evaluation or a claim that arbitrary Qwen4 quants work.

## Kernel experiments and profiling

`--kernels fast-q8` enables the existing vectorized Q8_0 matrix-vector kernel
for this experimental Qwen4 runtime. Set it on both `worker` and `run` to test
both partitions. `--kernels reference` is the default and retains the generic
Q8_0 kernel. This switch does not change the checkpoint's quantization or the
Q4_K expert kernels.

For GPU timestamps, add `--profile-token 30` to both commands to profile the
zero-based token position 30. Choose a position the request actually reaches.
The adapter must support timestamp queries. Reports include per-kernel GPU
milliseconds and dispatch counts for each worker. Profiling forces additional
synchronization: omit this flag when measuring completion time or tokens/s.

For Wi-Fi, set the worker's bind address and client URL to its Wi-Fi IP and
create a certificate for that address. No Thunderbolt-specific setting is
required. Verify the operating system's route uses the Wi-Fi interface.

See the [Q8 kernel experiment](../research/qwen4-kernel-profile.md) for
correctness checks, GPU profiles and the Wi-Fi comparison.

The [Wi-Fi placement comparison](../research/qwen4-wifi-placement.md) measures
16/24, 20/20, 24/16 and 28/12 splits, including two independent concurrent
worker pairs for the best placements. Those pairs duplicate model allocations;
they are not a shared-weight multi-chat worker.

[Qwen4 performance development, measured gains and current implementation](../research/qwen4-performance-development.md)
