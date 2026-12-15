# Daily use and offline chat

## Chat in a terminal

Run `ygaraty run qwen3.5-0.8b`. When the model is ready, type a question.
Use `/help` for commands, `/new` to clear the conversation and `/last` to
inspect a reply. After a failed request, `/retry` sends the failed message
again. Type `/exit` to see the reply count, generated tokens and elapsed
time and stop the server. Ctrl+D leaves the server running.

![A complete terminal conversation](assets/terminal.png)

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
