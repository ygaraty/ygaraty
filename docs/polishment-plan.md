# Ygaraty polish roadmap

Start with the path from installation to a successful reply. Check each release
with a cold cache, a warm cache and a disconnected worker. P0 through P8 are implemented. The checks below cover the main user workflows.

## P0 · Reliable first conversation

- CLI — Keep background startup separate from readiness. Open authenticated
  chat even after a slow start. Keep owner and contributor credentials out of
  routine terminal output, session listings and background logs.
- Models — Identify missing GGUF shards and reuse compatible cached Qwen4
  n-gram tables. Estimate peak disk demand for downloads, preparation and
  temporary files before transferring weights.
- Chat — Support loopback sessions without authentication. Show loading,
  warmup, disconnection and recovery. Preserve failed prompts for explicit
  retry. Serve fonts and math rendering offline.
- Documentation — Start with a small model and a test prompt. Give each
  machine a clear role and a distinct worker slot in the two-laptop guide.

## P1 · Everyday use

See [daily use](daily-use.md) and [SSH forwarding](ssh.md) for the workflows.

- CLI — Keep single-worker startup concise, with one progress display and
  an exit summary. Add a compact session table, local status discovery,
  session selectors, available memory in doctor and a cache inventory.
- Web chat — Simplify the header, make telemetry optional, separate generation
  and connection settings, preserve drafts and improve mobile and keyboard
  navigation. Add history search, rename and archive, code highlighting and
  downloads, reasoning duration and a jump-to-latest button.
- README — Show real chat and terminal screenshots, a hardware guide based
  on the model registry and links to measured performance.
- Docs — Group guides by first run, daily use, clients, multiple computers,
  reference and internals. Cover offline operation and SSH forwarding.

## P2 · Remote machines and advanced workflows

See [SSH profiles](ssh.md), [chat tools](daily-use.md) and the [hardware calculator](commands.md).

```sh
ygaraty remote add studio user@hostname
ygaraty remote list
ygaraty remote check studio
ygaraty run qwen4 --remote studio --open-chat
ygaraty ps
ygaraty stop SESSION_ID
ygaraty remote remove studio
```

- Accept SSH aliases and an optional port. Store names and destinations in
  per-user configuration outside the repo. Use existing SSH credentials and
  host verification. Reject duplicate names unless explicitly replaced.
- Check connectivity, runtime, disk, model cache and GPU memory before launch.
  Use remote coordination for most named models. Qwen4 uses P7 below.
  Keep local coordination available for local inputs. Show both
  roles before starting. Forward loopback traffic over SSH.
- Track ownership of processes and tunnels. Reconnect safely and stop only
  resources created for that session. Removing a profile keeps cached models.
- Select a fitting cached quantization on the worker before querying the
  registry. Support resumable downloads and cache cleanup previews.
- Add model switching, comparisons, conversation branches, supported local
  attachments, Markdown and JSON export, and installable web chat.
- Build a hardware calculator, test documented commands in CI and publish
  a short first-run recording.

## P3 · Managed split inference

See [split inference over SSH](ssh.md#split-a-model-across-ssh-workers).

- Repeat `--remote` to assign native workers in layer order. Plan boundaries
  from GPU budgets and the actual GGUF layout, or accept explicit splits.
- Keep the coordinator lightweight. Reuse an existing full model and send
  only missing stage weights to workers. Use FP32 between native stages.
- Check cache and stage volumes separately. Report preparation, transfer
  progress in MiB and readiness for each worker. Stop the
  coordinator, owned workers and SSH forwards with one session selector.

## P4 · Reliability and recovery

- Preserve worker errors and failed session logs, filter credentials and
  check remote CLI capabilities before starting.
- On 24 GiB Metal hosts, prefer a compatible cached IQ2_S Qwen4 model.
  Wait for successful warmup before reporting readiness.
- Recover from SSH loss with fresh remote ports and bounded retries.
  Support manual reconnect and restart with the original session settings.
  Reuse automatic layer ranges on restart when they still fit. Check
  matching byte ranges before reusing a larger cached stage.
- Verify a real chat request before and after reconnect and restart.
  See [recovery procedures](ssh.md#recover-a-session).

## P5 · CLI finishing touches

- Monitor session state with `ps --watch` and follow redacted worker logs
  through process exit. Show failures and recovery commands.
- Inspect SSH workers with `doctor --remote`. Check or update a managed
  installation with `remote update` and an optional public Git ref.
- Complete cached models, remote names and session targets in supported shells.

## P6 · Multiple sessions in web chat

- Discover ready local sessions and authorize a trusted pair with
  `ygaraty open 8765 --with 8767`. Switch from the chat header.
- Inspect workers, memory and speed. Reconnect and resume saved threads
  after a restart on the same origin.
- Stream both answers, compare performance and export both replies.
  Only the selected answer continues in the conversation.

## P7 · Lightweight Qwen4 coordinator

- Run the local chat and API with one SSH worker holding the Qwen4 weights.
- Read model metadata, tokenizer and shard hashes over authenticated SSH.
  Verify model identity on join and retain it across tunnel reconnects.
- Keep explicit remote coordination and local checkpoints available.
  See [SSH setup](ssh.md#lightweight-qwen4-coordinator).

## P8 · Release checks and worker resources

- Report native Qwen4 GPU allocations separately from worker budgets.
  Estimate remote disk and memory using the worker’s cache and model layout.
- Verify a live reply after reconnect, restart and SSH loss. Compare two
  streaming sessions in the browser and verify both export formats.
- Exercise a clean installation, a cold download and a cached relaunch.
  Refresh the [chat screenshots](daily-use.md) and first-run recording.

### Review of P0–P8

| Scope | Checks and remaining limits |
| --- | --- |
| P0–P1 | Installed the runtime wheel in a new environment. Downloaded Qwen3.5-0.8B into an empty cache, opened web chat and recorded a terminal reply on a warm relaunch. Tested loopback authentication boundaries. |
| P2–P3 | Checked worker cache sizes, disk placement, transfers and shutdown. Live splits covered Qwen3.8-27B and Qwen3-Coder-30B. The 30B run used a 512-token context. Automatic placement reused a verified subset of the cached 17-layer Vulkan stage, first for 15 layers and then for 14 on restart. Metal ran the remaining layers. |
| P4–P5 | Verified Qwen4 streaming after manual reconnect, a full restart and loss of the SSH tunnel. The 30B split also streamed the expected reply before and after reconnect and restart. Checked status, worker diagnostics, logs and completion tests. |
| P6–P7 | Compared local Qwen3.5-0.8B and remote Qwen4 in Chrome. Verified both streams, performance, exports, mobile layout and continuing with B. Single-worker Qwen4 kept its weights on the worker. |
| P8 | Verified allocation reporting on a native Metal worker. The Vulkan counter passed a compile check. A hardware run on Vulkan remains unverified. |

These checks cover the development branch. They do not establish throughput
guarantees or support for other model layouts.

## P9 · Split planning and recovery (proposed)

- Add an optional live preview that shows per-worker layer ranges, memory
  headroom, cache hits and transfer sizes. Keep the default dry run offline.
- Explain failed placements with required and available memory per worker
  and suggest a smaller context or a feasible split when one exists.
- Resume interrupted stage transfers from verified chunks and show the
  remaining bytes. Test SSH loss during transfer and during generation.

## P10 · Web chat and hardware validation (proposed)

- Show worker readiness, layer ranges and recovery progress in chat. Keep
  interrupted prompts available for an explicit retry.
- Verify Qwen4 allocation reporting on a physical Vulkan worker.
- Test the 30B split at 2,048 and 8,192 tokens where memory permits.
  Compare replies with a reference and record latency, throughput and peak
  memory separately for cold and warm runs.
