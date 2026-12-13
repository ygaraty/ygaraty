# Ygaraty polish roadmap

Start with the path from installation to a successful reply. Check each release
with a cold cache, a warm cache and a disconnected worker. P0 through P7 are implemented. The checks below cover the main user workflows.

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
- Add automatic quantization selection, resumable transfer management and
  cache cleanup previews.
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
- Report preparation, transfer and readiness for each worker. Stop the
  coordinator, owned workers and SSH forwards with one session selector.

## P4 · Reliability and recovery

- Preserve worker errors and failed session logs, filter credentials and
  check remote CLI capabilities before starting.
- On 24 GiB Metal hosts, prefer a compatible cached IQ2_S Qwen4 model.
  Wait for successful warmup before reporting readiness.
- Recover from SSH loss with fresh remote ports and bounded retries.
  Support manual reconnect and restart with the original session settings.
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
