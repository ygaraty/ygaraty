# Ygaraty polish roadmap

Start with the path from installation to a successful reply. Check each release
with a cold cache, a warm cache and a disconnected worker. P0 through P18 are implemented. The checks below cover the main user workflows.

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
| P8 | Verified allocation reporting on a native Metal worker. P10 adds a physical Vulkan check. |

These checks cover the development branch. They do not establish throughput
guarantees or support for other model layouts.

## P9 · Split planning and recovery

- Split runs accept `--dry-run --live` for a read-only SSH preview of layer
  ranges, memory headroom, cache hits and remaining transfer sizes. Plain
  `--dry-run` stays offline.
- Failed placements report required and usable memory per worker and suggest
  a feasible split or smaller context when the planner finds one.
- Interrupted transfers resume from verified 8 MiB chunks. Status shows
  remaining MiB. Tests simulate SSH loss during transfer and generation.
  A live SSH check interrupted a 20 MiB synthetic transfer after 10 MiB.
  It verified the first 8 MiB, sent the remaining 12 MiB and matched the
  full SHA-256 digest.

## P10 · Web chat and hardware validation

### Web chat

Chat shows split readiness, planned layer ranges through disconnects,
late heartbeats and download progress. After a stream fails, Retry waits
for a fresh readiness check. The browser test simulates disconnection,
recovery and one explicit retry. The coordinator test covers unoccupied
layer ranges. In Chrome, interrupting a native Inkling-2-Mini stream
left the prompt intact. Both workers were ready again after 94 seconds.
Only an explicit Retry sent the prompt again. Restarting with cached
stages took 46.7 seconds.

### Physical validation

- Verified Qwen4 IQ2_S on physical AMD Radeon 680M Vulkan at revision
  `29aa84fd`, 2,048 context tokens. After a successful completion,
  `/v1/status` and the chat endpoint `/v1/session` both reported
  13,453,848,416 bytes of peak allocation. The worker budget was
  22,672,576,512 bytes. The temporary session was stopped.
- Qwen3-Coder-30B Q4_K_M ran with 2,048 and 8,192 context tokens at
  `d96fa2e`. Vulkan held layers 0–16 and Metal held 17–47. Both
  launches reused cached weights. At each capacity the first request
  and three warm requests matched the short NumPy reference response.
  See `research/qwen3-coder-ssh-recovery.md` for the timings, memory
  headroom, startup allocations and initial placement failure. Split
  workers lack peak counters during generation. These checks cover
  short prompts only.

## P11 · Sessions and API access

- [x] Add `ygaraty api [TARGET]` with the base URL, API model ID, session
  state and masked key. Support `--copy-key`, `--copy-url` and explicit
  `--show-key`. Handle sessions without authentication.
- [x] Allocate the next free port from 8765 and isolate workspaces, logs
  and keys for concurrent managed runs. Keep explicit ports fixed.
- [x] Support `run --name coding`. Select by name, ID, port, PID or
  unique model. Show the model, worker, port and state in the picker.
  Reject ambiguous names in scripts and before stopping a session.
- [x] Compare estimated model memory against free memory alongside
  existing sessions. Use the SSH worker’s resource report for remote
  runs and the per-stage placement planner for splits.
- [x] Add `run MODEL --wait` and a configurable timeout. Report failure
  and timeout with a nonzero exit. A timeout leaves the session running.
- [x] Add `switch [TARGET] MODEL`. Check the replacement, reuse the
  port, wait for memory on shared workers and retain a recovery command
  when replacement startup fails.

## P12 · Terminal presentation

- [x] Reject invalid aliases before startup and ask before downloading missing
  model files to an SSH worker’s internal disk when its cache is offline.

- [x] Distinguish supervisor startup from inference readiness. Show the
  target for chat, status, API details, logs and stop.
- [x] Summarize placement, quantization, memory estimates, context and
  output limits when known. Show elapsed time at readiness.
- [x] Show a Ygaraty spinner during preparation and worker joins. Include
  transfer progress where available. Respect terminal width, `NO_COLOR`,
  redirected output and machine-readable previews.
- [x] Include actionable guidance for session conflicts, startup failures,
  recovery and timeouts.

### Validation of P11–P12

Two concurrent local Qwen3.5-0.8B sessions served completions on separate
ports. Each accepted its own key and rejected the other with HTTP 401.
An ambiguous stop left both running. A failed replacement recovered with
the saved command. After isolating incompatible workspaces, a context
change retained the selected port and left the other process untouched.
A narrow terminal with `NO_COLOR` showed the spinner through readiness.
SSH checks for these changes use simulated workers.

## P13 · Model selection

- [x] Add `models --available`, `models --fits NAME` and remote `models info`.
  Show cached quantizations, missing shards and remaining download size.
- [x] Compare single-worker and split placement, context and memory headroom.
  Label measured performance separately from estimates. Explain recommendations.

- [x] Report vision projector availability separately from installed runtime support.

## P14 · Remote dashboard

- [x] Add `remote list --watch` with active models, worker assignments, latency,
  GPU allocations, memory pressure and external storage availability.
- [x] Flag runtime mismatches and possible orphaned workers. Keep the existing
  offline view available and avoid interrupting active sessions.

- [x] Check vision flags before launch and sync mismatched chat assets for the
  lifetime of a remote coordinator.

### Validation of P13–P14

Checked live cache and vision status, GPU allocation and external storage
on a Metal worker. Compared an online worker with an offline peer and
verified temporary chat file synchronization and cleanup. Automated tests
cover two-worker placement with a synthetic GGUF header, partial shards,
offline mode, watch output and session isolation.

## P15 · Saved profiles

- [x] Save, list and reuse named configurations with `profile save NAME`,
  `profile list` and `run @NAME`. Include model, quantization, SSH profiles,
  context, generation limit and backend. Keep credentials separate.
- [x] Validate profiles before launch and document how flags override defaults.
- [x] Capture settings from a managed session or define a profile without
  launching. Include vision settings and slots. Support `switch TARGET @NAME`
  and preserve expanded launch options for restart.

Automated tests cover session capture, SSH worker order and replacement,
credential exclusion, invalid settings, completions and restarts after edits.

## P16 · Diagnostics and recovery

- [x] Extend `doctor --remote NAME` with storage and version checks. Add
  `doctor --all`, `doctor --session TARGET` and `logs --errors`.
- [x] Explain stale SSH connections, missing drives, memory pressure, port
  conflicts, loading failures and outdated CLI or chat installations.
- [x] Add `diagnose --export` with credentials and private details redacted.

## P17 · Terminal chat

- [x] Open a terminal prompt directly on single and split SSH runs with
  `--terminal-chat`. Support detaching and stopping the original session.

- [x] Add streaming Markdown, highlighted code, multiline input and a branded
  thinking indicator. Keep terminal output readable without color.
- [x] Add opt-in persistent history and resume. Review `/model`, `/switch`,
  `/stats`, `/copy`, `/save` and `/clear` alongside existing commands.
- [x] Show token usage and remaining context as a conversation grows.

### Validation of P16–P17

Live doctor checks compared runtime and chat files on Metal and Vulkan
workers. Redaction tests injected private log and session data. Local and SSH
terminal runs generated replies with a 1,024-token output limit. Ctrl-D
detached the prompt, restart preserved the port, and a second authenticated
request succeeded. Tests cover terminal attachment after split readiness.
The live two-worker preview rejected placement because available memory
was below the required budget. End-to-end split terminal chat remains
unverified.

## P18 · Run history and analytics

- [x] Record separate attempts in a local SQLite database. Preserve worker
  order, model settings, duration and termination reason.
- [x] Show token use, timing, throughput and GPU memory when reported.
- [x] Filter by model or worker, inspect JSON, repeat supported runs and
  clear finished records. Exclude credentials and conversation content.

### Validation of P18

A local foreground run and a remote Qwen3.5-0.8B run recorded separate
token counts and timings. A detached session and its restart retained
distinct records. Replaying a saved run opened a new remote terminal
session that answered a request. Tests cover opt-out, failed launches,
credential exclusion, settings validation and clearing only finished runs.
