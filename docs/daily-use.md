# Daily use and offline chat

## Chat in a terminal

Run `ygaraty run qwen3.5-0.8b`. When the model is ready, type a question.
Use `/help` for commands, `/new` to clear the conversation and `/last` to
inspect a reply. After a failed request, `/retry` sends the failed message
again. Type `/exit` to see the reply count, generated tokens and elapsed
time and stop the server. Ctrl+D leaves the server running.

For longer prompts, enter `/multi`, paste the text, then type `/send` on
a separate line. Use `/copy` for the latest answer or `/save notes.md` for the
conversation. Use `/switch` to see which running sessions you can chat with.

Terminal history starts **off** each time. Use `/history on` to store completed
exchanges in owner-only plaintext files under `~/.local/state/ygaraty/chats`
or `$XDG_STATE_HOME/ygaraty/chats`. Messages can contain sensitive data.
`/history off` stops autosaving and leaves existing files intact.

In a later terminal chat, use `/history` to list IDs and `/resume` to load the
latest chat. Check `/model` before sending another prompt. Resuming leaves the
original file intact. With history enabled, the next exchange starts a new file.

![A complete terminal conversation](assets/terminal.png)

## Review and repeat runs

Use `ygaraty history` to find the ID of an earlier launch. Each attempt gets
a separate ID, even when you reuse a session name, switch models or restart.
Replace `RUN_ID` with the first column in the list.

```sh
ygaraty history
ygaraty history --model qwen3.5-0.8b
ygaraty history --remote studio
ygaraty history show RUN_ID
ygaraty history rerun RUN_ID
```

For a remote run, add `--terminal-chat` to the rerun command for a prompt.
Rerunning uses the stored model settings and the current SSH profiles.
Normal resource checks, configuration defaults and port selection apply.
Supply an explicit command for custom checkpoints, bundles or `launch`
sessions. Use `ygaraty restart TARGET` to restart a managed session on its
own port.

The CLI records foreground and managed `run` and `launch` attempts on this
computer. Dry runs, preparation alone and errors before launch are excluded.
Earlier runs are not imported. Duration includes startup. If a process
disappears unexpectedly, the recorded end time is when the CLI detects it.
Status samples provide token totals, average time to first token and decode
speed when available. Worker allocation at load and the highest reported
single-worker GPU peak are separate measurements. Some backends omit these
fields. A crash can lose the latest sample.

The owner-only database is `$XDG_STATE_HOME/ygaraty/runs.sqlite3`, defaulting
to `~/.local/state/ygaraty/runs.sqlite3`. It includes model and SSH profile
names. Review those names before sharing output. The database excludes raw
commands, credentials, private URLs, prompts and answers. Set
`YGARATY_NO_HISTORY=1` before launch to skip recording new runs.
`ygaraty history clear` removes finished records. Active sessions, chat files,
launch profiles, logs, weights and keys remain intact.

## Run several models

```sh
ygaraty run qwen3.5-0.8b --name quick --wait
ygaraty run qwen3.5-0.8b --name coding --wait --timeout 300
ygaraty ps
ygaraty api coding
ygaraty open quick --with coding
```

`--name` and `--wait` each imply a background session. Use a name of
up to 63 letters, digits, hyphens or underscores, starting with a letter.
With no explicit port, `run` looks for a free port starting at 8765.
Concurrent managed sessions have separate workspaces, keys and logs.
Choose distinct paths if you set `--workspace` yourself.

Check the memory available for both models. Ygaraty compares estimates
with live memory when another managed session shares the worker. Some
checkpoints and devices lack estimates. Use `--slots` to set the number
of simultaneous chats within a single session.

`--wait` waits for readiness including worker warmup. It exits with an
error on failure or after the readiness timeout (600 seconds by default).
A timeout leaves the session running. Check `ygaraty status coding` or stop
it with `ygaraty stop coding`. For an immediate return use `--bg` alone.

## Save run profiles

A profile is a reusable set of model settings. A session is a running process
with its own port, keys and workspace. Saving or editing a profile leaves
running sessions alone.

```sh
# Capture the managed session named coding, or copy it under another name
ygaraty profile save coding
ygaraty profile save work --from coding --generate 1024
ygaraty profile list

# Define a profile directly, without starting inference
ygaraty profile save photos qwen3.5-0.8b --remote studio --mode vision --backend metal --context 8192 --generate 1024 --slots 2
ygaraty run @photos --dry-run
ygaraty run @photos --name review --wait
ygaraty switch review @work
```

With no model or `--from`, `profile save NAME` first looks for a session
with that name. Otherwise it uses the usual session picker. Use `--from`
with a session name, port, PID or unique model to select explicitly.
To replace an existing profile, repeat the save command with `--replace`.

Explicit command-line flags override profile settings. A profile overrides
matching defaults in `ygaraty.toml`. For example, `run @photos --generate 512`
changes one launch only. Repeating `--remote` replaces the entire saved
worker list in the supplied order. A background launch records the expanded
settings so editing a profile later leaves its restart command intact.

Profiles store model names or local paths, quantization, SSH profile names,
coordinator, split boundaries, backend, vision mode and placement, context,
reply limit and slots. SSH destinations and credentials stay separate.
Each launch chooses a free port by default. Supply `--name`, `--wait`,
`--open-chat` and download permissions at launch as needed.

Profiles are private JSON files in `$XDG_CONFIG_HOME/ygaraty/profiles`
(default `~/.config/ygaraty/profiles`). `ygaraty profile list --json`
reads them offline. The CLI checks saved worker names and model settings
before launch. Worker availability and runtime support are checked on
connection.

## Replace one model

```sh
ygaraty switch coding bienenelfe-mini --remote studio --generate 1024
ygaraty api coding
```

This checks the replacement before stopping `coding`, keeps its port and
name, and waits for the replacement. Specify the new worker and settings
each time. Omitting `--remote` selects this computer. The API key can
change, so refresh the client credentials. Other sessions keep running.

With one active session you can omit the target. With several, use
`ygaraty ps` to identify the target or select it interactively. Worker
memory may take time to return. If a replacement fails after shutdown,
follow the printed `ygaraty restart` command to restore the previous
launch. Stop any replacement still occupying the port first.

## Connect an API client

For a background session, run `ygaraty api` to see the OpenAI-compatible
base URL, model ID and state. Wait for `ready` before sending requests.
The key is hidden by default. To paste these values into a client, copy
one at a time.

```sh
ygaraty api 8765 --copy-url
ygaraty api 8765 --copy-key
```

`ygaraty api 8765 --show-key` prints only the private owner key. Keep it
out of shared logs. For client examples use `ygaraty connect 8765`.
An unauthenticated session needs no key.

You can also select a running session by its unique model name, for
example `ygaraty api qwen4` or `ygaraty stop qwen4`. When several
sessions use that model, choose a port or session ID from `ygaraty ps`.

## Chat in a browser

Add `--open-chat` to open an authenticated tab. If a reload asks for a key,
use the private link from `/links` or run `ygaraty open` for a background
session. The browser removes the key from the address bar after opening
the link. To copy it again without opening a new tab, use the session ID,
port or PID shown by `ygaraty ps`.

```sh
ygaraty ps
ygaraty open 8765 --copy
```

With a single background session, `ygaraty open --copy` is enough.
On Linux, use `wl-copy` on Wayland or `xclip` or `xsel` on X11.
Treat the clipboard contents like a password. Never paste the link into
a conversation.

![An answer with downloadable Python code](assets/web-chat.png)

- **History** searches titles and messages. Open a chat’s menu to rename,
  archive, restore or delete it. Archived chats are searchable in the archive.
- **Settings** separates generation options from connection details. Turn on
  **Performance details** to inspect context usage and generation speed.
- **Code blocks** include copy and download controls. Review generated code
  before running it.

| Shortcut | Action |
| --- | --- |
| Enter / Shift+Enter | Send / insert a line break |
| Ctrl+K or Command+K | Open conversation search |
| Ctrl+End or Command+End | Jump to the latest message |
| Escape | Close the active panel, stop a reply or focus the composer |

Chats stay in this browser’s local storage for this origin, including its
port. The most recent 30 conversations share that limit with archived chats.
Drafts use tab storage and survive a reload. Anyone using the same browser
profile can see saved conversations. Clearing site data removes them.

## Manage a background session

```sh
ygaraty run qwen3.5-0.8b --bg
ygaraty ps
ygaraty status
ygaraty open
```

A session can appear in the table before the model is ready. Check
`ygaraty logs -f` for startup progress. If several sessions are running,
select one at the prompt or pass a session ID, port or PID. For scripts,
use an explicit target and `ygaraty ps --json`. Use `ygaraty stop 8765`
to stop the session on the default port.

Use `ygaraty ps --watch` to monitor sessions every two seconds. Press Ctrl-C
to leave the monitor. A session that fails while you watch stays visible.
Use `ygaraty logs 8765 --follow` to follow one session, or add `-n 0` to
skip existing lines. In Bash, Zsh and Fish, [shell completion](commands.md)
suggests models, configured SSH profiles, live session IDs and ports.

## Prepare for offline use

1. While online, run `ygaraty doctor` and install the required native
   toolchain. Check available disk space with `ygaraty run MODEL --dry-run`.
2. Run the exact model and context you plan to use. Send a message to
   complete the first native build and check inference. Downloading weights
   alone can leave tokenizer files or compiler dependencies missing.
3. Run `ygaraty cache` to find incomplete transfers, native cache usage
   and prepared bundles. It reads the configured model caches, shared
   Hugging Face hub and workspace root. Sizes are logical file sizes.
4. Type `/exit`, disconnect and repeat the same command from the same
   directory. Use the same workspace and model cache. The web chat serves
   fonts, syntax coloring and math rendering locally.

Public tunnels and fetching new models still require a network connection.

## Manage local workspaces

Each local run workspace has its own credentials, settings and state.
When you prepare another GGUF workspace for the same model, Ygaraty looks
in completed sibling workspaces for matching weight pieces. It verifies
their size and SHA-256 digest and uses hard links when possible. A piece
that cannot be reused is copied from the checkpoint. Preparation still
checks for enough free space for a full copy.

New workspaces can reuse older ones. Existing duplicate copies remain in
place. Treat prepared weights as immutable because editing a shared file
in place would affect every linked workspace.

```sh
ygaraty workspace list
ygaraty workspace clear qwen3.5-0.8b --dry-run
```

Each row shows the logical size and how much has multiple links. The total
estimates what removing the selection would reclaim. For example, if two
workspaces share 500 MiB of weights, removing one frees only its private
files. Removing both frees the 500 MiB once if no other links remain.

Use the [workspace cleanup options](commands.md#clear-local-workspaces)
to remove a single variant or all local workspaces. Save any keys or logs
you need first. To keep your workspaces and remove downloads instead, use
`ygaraty cache clear`.

## Free disk space

Run `ygaraty cache clear --dry-run` to preview local cleanup. If you only
want to remove one model, use `ygaraty ls` and `ygaraty rm TARGET --dry-run`
instead. Clearing partial downloads means starting those transfers over.

To clean one SSH worker, replace `studio` with its name from `ygaraty remote list`.
The interactive command shows the plan before asking for confirmation.
Press Enter to cancel or type `y` to proceed, as in this example.

```console
$ ygaraty cache clear --remote studio
Cache cleanup · preview
Remote studio · 1.25 GiB · 2 files
      1.00 GiB  hf/org--demo · 1 file
    256.00 MiB  hf/org--demo (partial) · 1 file
Estimated space · 1.25 GiB across 2 files
Kept · workspaces, keys, profiles, history and shared Hugging Face cache
Remove 2 files from the listed caches? [y/N] y
Remote studio · removed 2 files · 1.25 GiB
Removed 2 files · 1.25 GiB estimated space reclaimed
```

**`--all` includes this computer and every configured SSH worker.**
Preview with `ygaraty cache clear --all --dry-run` and check for skipped
hosts. See [Clear model caches](commands.md#clear-model-caches) for the
files covered, exit codes and scripting options.

## Switch models and reconnect

Click the model name in the header to switch between connected sessions.
Switching keeps the thread. Your next message sends its history to the
selected model. Click the status next to **Compare** for worker connectivity,
layer ranges, memory and session speed. The split header shows how many
workers are ready. When a worker disconnects, its planned layers stay in
the panel while it rejoins. Progress bars show reported download progress.
A late heartbeat means the coordinator has not heard from a worker recently.
A recommendation is a planning estimate. For native split workers,
**allocated at load** shows how much memory the worker allocated when it
loaded its layers. Usage can increase during generation.
For native Qwen4, **peak GPU allocation** is the highest allocation sampled
between tasks. Metal reports device allocations for the worker process.
Vulkan includes host-visible stage buffers. These figures can include shared
memory. A **worker budget** is a planning limit reported by the contributor
when measured allocations are unavailable. Older workers may need an update
to report measured allocations.

Chat checks the connection automatically. Click **Reconnect** to check now.
If the server stopped, restart it first. Reopen the same host and port in
the same browser profile and choose **Resume last chat** or a saved thread
in the sidebar. Drafts stay in the current tab. An interrupted request is
never sent again automatically. Chat restores the prompt in the composer
unless you have started a new draft. **Retry** sends the original prompt
once the session is ready again. Sending the edited text instead starts a
new request. Neither path adds the partial reply to the conversation.

## Compare two sessions

Start two authenticated loopback sessions on separate ports, with distinct
workspaces. Check the combined memory budget first. Only connect sessions you trust.

For two ready background sessions, use their ports from `ygaraty ps`.

```console
ygaraty open 8765 --with 8767
```

This opens a tab with access to both sessions. Click the model name and
choose **Compare** next to the second model. Check the selection in Settings,
then close Settings. The model menu can also list other ready sessions by
model and port when the coordinator runs locally in the background. Copy
the suggested command to authorize a pair. Discovery never returns keys.

For foreground sessions or a tab you already have open, use private links.

1. In the second tab, open **Settings → Connection and API key** and
   click the copy icon beside **Private chat link**. You can also use
   `ygaraty open PORT --copy` for a background session or `/links` in its terminal.
2. In the first tab, click **Compare**, paste the link, then click **Add model**.
3. Select the second session under **Compare with** and close Settings.
   Each send includes the conversation and system instructions for both models.

![Qwen4 and Qwen3.5 answering the same prompt with timing details](assets/compare.png)

Both replies stream together and stay in local history. **Highlight differences** compares shorter
answers. Click **Performance** to compare time to first token, output
tokens and speed. Values marked ≈ use streaming chunks as an estimate. By default, the
next turn uses answer A. **Continue with A** or **Continue with B** selects
that reply and model for single-model chat. **Branch** creates a new thread
with that answer on the active model. **Stop comparing** keeps earlier pairs.
Keys for added sessions stay in this tab until reload.

Use **+** to insert a UTF-8 text file (.txt, .md, .csv, .json, .py or .js,
up to 32 KiB). Review the draft before sending. The text becomes part of
history and any Markdown or JSON export. Exports include both comparison answers, model labels,
timings and the selected answer. They omit API keys and private links
unless you included them in a message. Treat downloaded conversations as private.

On a supported browser use **Install app** from the browser menu on
localhost or HTTPS. Reopen on the same origin and enter your key. The
cached chat interface can display history offline. Generating replies
requires the running coordinator.
