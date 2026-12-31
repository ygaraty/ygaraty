# Private access over SSH

## Manage a worker from the CLI

Install Ygaraty on both hosts. Make sure a non-interactive SSH login can
find the remote installation and that you have verified its host key.
Use an SSH alias or replace `user@hostname` with your destination.

```sh
ygaraty remote add studio user@hostname
ygaraty remote list
ygaraty remote check studio
ygaraty run qwen3.5-0.8b --remote studio --dry-run
ygaraty run qwen3.5-0.8b --remote studio --open-chat
ygaraty ps
ygaraty status 8765
ygaraty stop 8765
```

To inspect what can be removed from an idle worker, run
`ygaraty cache clear --remote studio --dry-run`. Review the
[cache cleanup scope](commands.md#clear-model-caches) before confirming.

## Terminal chat over SSH

To chat here without starting a local model, use a configured worker.

```sh
ygaraty run qwen3.5-0.8b --remote studio --name coding --terminal-chat --generate 1024
```

The command waits for startup and warmup, then opens the
[terminal prompt](commands.md#startup-and-terminal-chat) through the authenticated
loopback endpoint. It also works with repeated `--remote` flags for a split.
The coordinator location follows the usual model defaults.

- Use `/quit` or Ctrl-C at the prompt to stop the session this command started.
  Ctrl-C during generation interrupts only the reply.
- Press Ctrl-D to detach and keep the API running. Stop it later with
  `ygaraty stop coding`. Restarting the session does not reopen the prompt.
- Use `--timeout` to change the startup wait. A timeout or Ctrl-C while
  waiting leaves the managed session running.
- Choose one of `--terminal-chat`, `--open-chat` and `--bg`.

## Startup and worker status

When run from an interactive terminal, `ygaraty run MODEL --remote NAME`
follows startup until ready. For a worker download, it shows the worker
name, bytes transferred, speed and, when the file size is known, percentage
per file. Cached weights skip the download. Press Ctrl-C to leave the
progress display while the session continues.

Use `--bg` for an immediate return, then `ygaraty ps --watch` or
`ygaraty status TARGET` for progress. Use `--wait` to follow startup in
a script. The default readiness timeout is 600 seconds. For a large
download, increase it with `--timeout 3600`.

`ygaraty remote list` checks up to eight profiles in parallel over SSH.
It shows the processor and estimated available RAM and VRAM in GiB.
Apple Silicon shares RAM with the GPU, so the VRAM column says `unified`.
On Linux the VRAM reading is for the largest detected AMD or NVIDIA GPU.
**GPU RECLAIM** shows the Linux kernel’s shrinkable GPU pool, when
reported. This is separate from free VRAM. A dash means the reading is
unavailable. Memory can change between checks.

An `offline` worker was unreachable or took longer than six seconds to
respond. For `error`, use `ygaraty remote check NAME` to diagnose SSH
authentication, host trust or probe failures. Listing does not start a model.

- `ygaraty remote list --json` includes live readings by profile name.
- `ygaraty remote list --watch` refreshes three seconds after each poll.
  Add `--json` for one JSON object per poll. Ctrl-C leaves the sessions running.
- `ygaraty remote list --offline` skips SSH. Add `--json` for the original
  saved profiles without live fields.

The live view includes SSH probe time, cache volume and free space,
and assignments from this machine's managed sessions. GPU figures show
peak allocation or allocation at load, when reported. Estimated RAM
pressure is high below 10% available and moderate below 25%. A possible
orphan means the host reports more worker processes than this coordinator
can account for. Another coordinator may own them. Monitoring never stops them.

Runtime and chat comparisons use fingerprints of installed files. A separate
runtime can provide vision for a running session even if the default
installation lacks it. On a new SSH launch with a remote coordinator, a
chat mismatch triggers a temporary copy of the local chat files for that
session. The worker installation stays unchanged. For runtime mismatches,
check `ygaraty remote update NAME --dry-run` before updating. An explicit
`--mode vision` requires image support and a compatible projector.

Add `--port 2222` to **remote add** for a custom SSH port. Replacing a
name requires `--replace`. Profiles store destinations and ports in
`$XDG_CONFIG_HOME/ygaraty/remotes.json` (default `~/.config/ygaraty`).
SSH handles authentication. The check reports runtime, backend, memory,
free space and cached models. A dry run shows roles without contacting SSH.

Ygaraty checks model aliases before contacting a worker. For example,
`qwen3.5-0.8B` resolves to `qwen3.5-0.8b`. Explicit Hugging Face repository
names and paths keep their original spelling.

If the worker’s Hugging Face cache points to a disconnected drive,
`remote check` reports it offline. In a terminal, `run` asks before fetching
missing weights and metadata for the selected model into the worker’s
`~/.cache/ygaraty/hf-internal`. Press Enter to cancel. To allow this in a script,
use `ygaraty run qwen3.5-0.8b --remote studio --download-to-internal`.
The original links stay intact. New runs use the configured cache again
when the drive is connected.

Managed SSH sessions use Python and Ygaraty on each worker, even when
inference uses a native binary. Inkling-2-Mini uses native workers for
both single-worker and experimental two-worker SSH runs. Update older
installations before launching.

```sh
ygaraty doctor --remote studio
ygaraty run inkling-2-mini --remote studio --open-chat
```

For most model names, `--remote studio` runs the coordinator and one worker
on studio. It uses studio’s cache and disk for downloads and preparation.
Only the session files, keys and logs stay here alongside the SSH tunnel.
Use `--coordinator local` to prepare weights here and connect the remote
worker over a reverse tunnel. A local model path, `--bundle`, `--checkpoint`
or `--workspace` also selects the local coordinator. Remote runs start in the background. Use the session ID
from `ps` or the local port to inspect logs, open chat or stop the session.
SSH transport failures trigger up to three reconnect attempts. A broken
connection can interrupt a reply. The worker exits when its lease expires.

If the remote already has a prepared model, keep both processes there and
forward the private chat port here. Replace the example path with a bundle
on that computer. A bare GGUF may need adjacent model metadata, especially
on older installations.

```sh
ygaraty run qwen3.5-0.8b --remote studio --coordinator remote --remote-model /models/chat/bundle.json --open-chat
ygaraty stop 8765
ygaraty remote remove studio
```

Removing a profile keeps cached models and does not stop running sessions.

### Reading the resource estimates

A single-worker launch checks the worker’s available disk and memory.
For a known model and quantization, the estimates account for cached weights,
prepared workspaces and whether the download and workspace share a disk.
An estimate can exceed the remaining download when there is a partial file.
The transfer checks the selected files before downloading. Custom paths and
uncached non-default quantizations may have no estimate.

For a named model hosted on the worker, `--quant auto` first considers
complete quantizations in that worker’s repository cache. It chooses the
largest one that fits the estimated budget before looking online. A worker
that cannot report individual shard sizes may still need an online lookup.
Use `--memory-gb` to cap the budget or `--quant Q4_K_M` to pin the format.

```sh
ygaraty run qwen3.5-0.8b --remote studio --quant auto
```

For lightweight Qwen4, check `ygaraty logs PORT` after the worker reads its
model. The estimate uses the tensor sizes and requested context and slots.
The n-gram table stays on disk. Allow extra room for GPU scratch buffers and
other applications. Check `ygaraty status PORT` for the worker’s measured
peak allocation or its budget once connected.

## Lightweight Qwen4 coordinator

With one SSH worker, the names `qwen4` and `qwen4-35b-a3b` start chat,
the API and tokenization on your computer. The worker downloads or reuses
the weights and runs inference. A local GGUF copy is unnecessary.

```sh
ygaraty run qwen4-35b-a3b --remote studio --dry-run
ygaraty run qwen4-35b-a3b --remote studio --open-chat
```

The local installation needs the `qwen4` extra for tokenization. The standard
installer includes it. Use `--remote-model /path/to/first.gguf` to select an
existing checkpoint on the worker. Use `--coordinator remote` to serve chat
from the worker instead. Explicit local checkpoints keep local preparation.

Choose a trusted worker. It provides the tokenizer, tensor metadata and
SHA-256 hashes of its shards over SSH. The coordinator derives the expected
model identity from that snapshot and checks the worker's independently
computed identity on join. This detects a changed model between those steps.
The SSH host is the source of trust for the initial snapshot. Reading large
shards twice takes time even with a warm cache.

## Inspect and update a worker

```sh
ygaraty doctor --remote studio
ygaraty remote update studio --dry-run
ygaraty remote update studio --ref main
```

Doctor checks the remote GPU toolchain, CLI options, memory and disk. Add
`--json` for the report and a list of issues. Stop jobs using the worker
before installing an update, including foreground jobs on the remote host.

The update dry run connects over SSH and checks the managed installation and
background sessions. It does not fetch or validate the Git ref. The actual
update uses the remote installer’s updater and checks the CLI afterward.
It defaults to the public `main` branch. To match a published revision,
pass its commit hash to `--ref`. Local checkout changes stay on this machine.

## Recover a session

```sh
ygaraty ps
ygaraty status 8765
ygaraty reconnect 8765
ygaraty ps --failed
ygaraty logs 8765
ygaraty restart 8765
ygaraty restart --all
```

A reconnect interrupts in-flight replies. The lightweight Qwen4 coordinator
restarts on the same port with the same keys and model snapshot to clear
stale worker state. Other local coordinators stay up while workers rejoin.
A remote coordinator runs under the SSH lease and
restarts with its worker. The private remote port can change while the local
URL and workspace stay the same. Check status before retrying a prompt.

For a split, `reconnect` rejoins workers in layer order. A full `restart`
rechecks memory and retries a failed placement once after five seconds.
It tries to reuse the previous automatic layer boundaries
so cached stages remain useful. If the ranges no longer fit, automatic
placement can choose new boundaries and transfer new stages. Explicit
`--splits` remain fixed and fail if the new budgets are too small.

After an unexpected exit, use the session ID or port to read the log and
restart. Reconnecting an exited SSH session also starts it again. The failed
list keeps the last failure per session ID until a successful relaunch.
An explicit stop removes the session. `restart --all` acts on running entries
only, so it leaves stopped and failed jobs alone.

Restart repeats the original launch command in its working directory. Keep
that directory, configuration and SSH profile available. A changed SSH
destination requires an explicit new launch. Sessions from older releases and
commands containing URLs or inline credentials may lack a replayable command.
Launch those again manually. Use `remote check` to check the remote CLI
options before upgrading a host.

For a single remote Metal Mac with up to 24 GiB of unified memory,
`ygaraty run qwen4-35b-a3b --remote studio` prefers a cached IQ2_S trunk
with a matching n-gram table. When the external cache is offline, the CLI
selects IQ2_S and asks before downloading missing files to internal storage.
During startup, `--wait` shows Hugging Face lookup, connection retries and
per-file transfer progress once bytes arrive. If the cache is online but
lacks the compact model, supply a compatible
`--remote-model` checkpoint or choose an explicit `--quant`. The larger
Q4_K_M can fail during the first Metal forward pass on this hardware.

## Split a model across SSH workers

Install Ygaraty on each machine. Use one profile per physical GPU host.
Choose two reachable SSH aliases in place of `linux-box` and `studio-mac`.
Check each host first. The order of the profiles determines layer order.

```sh
ygaraty remote add first linux-box
ygaraty remote add second studio-mac
ygaraty remote check first
ygaraty remote check second
ygaraty run qwen3.8-27b --remote first --remote second --dry-run
ygaraty run qwen3.8-27b --remote first --remote second --coordinator local --open-chat
```

With two or more profiles, this computer hosts an authenticated loopback
coordinator by default. It relays FP32 activations through SSH and stores
the tokenizer, self-tests, plan and session files. A full model copy is
unnecessary here. The run starts in the background. Chat opens when all
workers are ready.

```sh
ygaraty ps
ygaraty status 8765
ygaraty logs 8765
ygaraty stop 8765
```

Use the selected port or session ID. Status shows the layer range and
progress of each worker. One stop releases the coordinator, SSH tunnels
and their workers. If SSH disconnects, a worker releases its GPU when its
input closes or its heartbeat expires. Cached weights remain available.

### Placement and transfers

When changing models or context sizes, allow time after `ygaraty stop`
for both remote processes to release their allocations. If a placement
unexpectedly fails, check `ygaraty remote list` and repeat the live preview.

The experimental native Inkling-2-Mini split uses two workers and IQ4_NL
weights. Layers 0–17 stay together on the first worker, including all
three passes of the loop. The second runs layers 18–23 and the output head.
Both workers need native Inkling support. Check placement before launch.

```sh
ygaraty run inkling-2-mini --remote first --remote second --generate 1024 --dry-run --live
```

Qwen split runs support the single-file Q4_K_M weights for `qwen3.8-27b` and
`qwen3-coder-30b` with native Vulkan and Metal, one chat slot and a default
2,048-token context. The dry run is offline. At launch, Ygaraty probes the
workers, reads the GGUF tensor layout and chooses contiguous ranges using
the memory estimates. Small AMD GPUs can also use a fraction of shared
memory. On AMD Vulkan devices with up to 4 GiB of VRAM and a larger
host-visible heap, the native allocator prefers the larger heap. When
both readings are available the planner budgets up to 60% of free shared
GPU memory, capped at 35% of estimated available system RAM. On Linux,
the planner credits half of the GPU pool it estimates is outside
`MemAvailable`. It checks free and file-backed pages against zone reserves
to exclude possible overlap. Missing counters or zone data give no credit.
The planner counts the shared heap once and reserves scratch space and
headroom. Close competing GPU workloads if allocation fails.

Add `--live` to a split dry run to check the workers over SSH. At least one
worker needs the full model in its cache. This reads the GGUF header and
may hash cached ranges on both disks. It never downloads weights, transfers
stages or starts a session.

```sh
ygaraty run qwen3-coder-30b --remote first --remote second --context 512 --dry-run --live
```

The preview shows layer assignments, estimated memory use, headroom after
reserves, cache hits and remaining transfer sizes. Add `--json` for byte
counts and layer ranges with an exclusive upper bound. If a placement fails,
compare the required and usable memory on each worker. The planner checks
alternative boundaries and smaller contexts before suggesting a retry.
Available memory can change between preview and launch.

For Qwen3-Coder-30B, try a short context first. The planner includes all
resident experts even though each token uses only a subset.

```sh
ygaraty run qwen3-coder-30b --remote first --remote second --context 512 --port 8894
ygaraty status 8894
ygaraty open 8894
```

Use `--splits` to choose the layer boundaries yourself. This example assigns
layers 0–13 to the first worker and 14–63 to the second.

```sh
ygaraty run qwen3.8-27b --remote first --remote second --splits 0,14,64 --open-chat
```

Ygaraty prefers a worker with cached weights. If none has the model, it
downloads one copy on the worker with the most usable model-cache space,
reserving room for metadata on the workspace volume. Ygaraty checks the
free space for all missing stages before sending the first one. Follow
large transfers with `ygaraty status PORT` to see MiB and percent. Older worker
installations may need room for a second temporary copy during preparation.
Workers with a matching full model or exact cached stage use it directly.
For a smaller assignment, a worker can also reuse a larger sparse stage
when the SHA-256 digest of the required byte ranges matches the source.
This reads both disks and avoids retransmitting the weights. Otherwise only the
assigned tensors and GGUF header pass through the coordinator to a sparse
file in `~/.cache/ygaraty/stages` on the receiving worker. The file’s
logical size includes gaps. Use `ygaraty cache` on that machine to check
allocated space. Workers verify their tensors against the bundle before
inference. Use only trusted SSH hosts.

### Recovering a split

If SSH drops during a stage transfer, Ygaraty retries up to three times.
The receiving worker keeps a sparse `.part` file. On retry or a later launch
with the same assignment, both workers hash complete 8 MiB chunks in order.
Transfer resumes at the first missing or mismatched chunk. Check
`ygaraty status PORT` for the remaining MiB. The receiver verifies the entire
stage against the source before promoting it to the cache.

If a worker loses SSH during generation, the supervisor tries to rejoin
that worker when its layer range becomes available. Check `ygaraty status PORT`
and resend an interrupted prompt once the session is ready. The supervisor
does not replay the prompt.

## Manual forwarding

If the model is already on another computer, run the coordinator and one
worker there. Forward only its loopback port to your computer. This uses
standard SSH and requires an existing SSH login.

## Start the remote session

On the computer with the GPU, run the following from the directory where
you want to keep the workspace. Substitute a model that fits the machine.

```sh
ygaraty run qwen3.5-0.8b --workspace runs/ssh-chat --port 8765 --bg
ygaraty status 8765
```

Wait for **ready**. Leave authentication enabled. Keep the owner key in
`runs/ssh-chat/keys/owner.key` private.

## Open the chat locally

On your own computer, replace `user@hostname` with your SSH destination.

```sh
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 \
  -L 127.0.0.1:18765:127.0.0.1:8765 user@hostname
```

Keep this terminal open. Visit `http://127.0.0.1:18765/chat` locally.
Under **Settings → Connection and API key**, enter the remote owner key
using a secure transfer method. The API base URL on your computer is
`http://127.0.0.1:18765/v1`. No public tunnel or LAN listener is needed.

If the local port is taken, change 18765 in the command and browser URL.
If the connection drops, restart the SSH command. The remote process keeps
running independently.

## Stop both parts

Close the SSH forward with Ctrl+C. On the remote computer run
`ygaraty stop 8765` and check `ygaraty ps`. For a model split across
two GPUs, follow the [Distributed Inference](inference.md) guide instead.
