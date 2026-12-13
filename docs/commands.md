# Command line

Run `ygaraty` for a short guide, `ygaraty --help` for the full command list
or `ygaraty --version` for the installed version. Use `ygaraty COMMAND --help`
for options and examples.

## Start locally

```sh
ygaraty doctor
ygaraty models
ygaraty run s5-nano --open-chat
```

`run` requests a one-worker session. Qwen4 starts a local worker automatically.
For browser sessions, open the contributor link and accept the invitation
on the computer providing the GPU. The command accepts a
model name, a Hugging Face GGUF repository (`org/repo:QUANT`), a local
directory or a GGUF file. Omit `--open-chat` to stay in the terminal.
Use `launch` to coordinate workers and `serve` for a server without a chat prompt.

## Choose interactively

Run `ygaraty run` in a terminal to compare available models, estimated
single-worker RAM fit and cached weights. Type a number or a registered
name. Type `q` or press Ctrl-D to cancel. A low disk warning means the
default GGUF download exceeds available cache space.

An explicit model or a model in your saved configuration skips the picker.
Scripts, redirected input or output, and JSON mode require a model. Use
`ygaraty run --dry-run` to choose a model and stop after the preview.

## Preview resources

```sh
ygaraty run s5-nano --dry-run
ygaraty launch s5-nano --workers 2 --splits 0,8,32 --dry-run
ygaraty serve --model s5-nano --workers 1 --dry-run --json
```

The preview reads local settings, model metadata and cache entries. It
does not contact Hugging Face, write a workspace, generate keys, compile
kernels or start processes, even with `--bg` or `--save-config`.

A complete local cache hit needs zero additional GGUF bytes. Otherwise
the download estimate uses the full registered weight size. **Extra disk**
also includes a new prepared bundle where needed, plus an allowance of
10% of its weight size or 128 MiB, whichever is larger, for temporary
files and metadata. Disk use can vary. When the source reports sizes,
startup checks remaining downloads and preparation on each filesystem.
Unknown sizes appear as `unknown` or JSON `null`. Free space refers to
the weights cache for downloads and to the workspace for local weights.

Per-worker RAM for registered models uses the layer split plus a runtime
allowance on each worker. Embeddings and experts can make actual placement
uneven. For a prepared local bundle, the preview uses the bundle’s stage
metadata. The backend describes this computer. Remote worker capabilities
are unknown until they connect.

## Shell completion

The following commands enable completion in the current shell. Use only
the block for your shell. For future sessions, add it to the indicated
startup file after Ygaraty is on your PATH.

**Bash** (`~/.bashrc`)

```bash
source <(ygaraty completion bash)
```

**Zsh** (`~/.zshrc`). Skip the first line if your setup runs `compinit`.

```zsh
autoload -Uz compinit && compinit
source <(ygaraty completion zsh)
```

**Fish** (`~/.config/fish/config.fish`)

```fish
ygaraty completion fish | source
```

Try Tab after `ygaraty run s5`, `ygaraty launch --wo` or `ygaraty logs `.
Try `ygaraty doctor --remote ` for saved profiles. Completion suggests live
session IDs and ports. Logs, restart and reconnect can also suggest failed
session IDs. Completion reads local state without pruning sessions or
printing chat links and credentials.

## Commands

| Command | What it does |
| --- | --- |
| `ygaraty doctor [--remote NAME]` | Check local or remote hardware and recommended settings. |
| `ygaraty completion SHELL` | Generate a Bash, Zsh or Fish completion script. |
| `ygaraty run [MODEL]` | Start local chat and the API. Add `--bg` for a background session. |
| `ygaraty pull MODEL` | Download GGUF weights to the cache. |
| `ygaraty run qwen4-35b-a3b --remote NAME` | [Serve chat locally with Qwen4 weights on the worker](ssh.md#lightweight-qwen4-coordinator). |
| `ygaraty run MODEL --remote FIRST --remote SECOND` | [Split a model across SSH workers](ssh.md#split-a-model-across-ssh-workers) with a local coordinator. |
| `ygaraty remote update NAME [--ref REF] [--dry-run]` | Update an installer-managed SSH worker from the public repository. |
| `ygaraty remote add/list/check/remove` | [Manage SSH profiles](ssh.md) for one or more remote workers. |
| `ygaraty models fit` | Estimate RAM and cold-cache disk requirements. |
| `ygaraty cache [--resume PART] [--json]` | Inspect cache and workspace sizes, partial transfers and prepared bundles. |
| `ygaraty ls` | List cached models. |
| `ygaraty rm TARGET [--dry-run]` | Remove a model from Ygaraty’s cache. |
| `ygaraty ps` | List background sessions, state and IDs. A starting session may still be downloading weights. |
| `ygaraty ps --watch` | Refresh every two seconds. With `--json`, print one JSON array per line. |
| `ygaraty ps --failed` | List unexpected exits and log paths. Use `ygaraty logs TARGET` after a crash. |
| `ygaraty restart TARGET` | Repeat a managed launch by ID or port. Use `--all` for running sessions only. |
| `ygaraty reconnect TARGET` | Ask a managed SSH session to rebuild its connections. A failed session relaunches. |
| `ygaraty open [TARGET] [--copy \| --with TARGET]` | Open web chat, copy its private link or authorize a second trusted loopback session in the same tab. Authenticated links include the owner key. |
| `ygaraty logs [TARGET]` | Read background logs. Add `--follow` to stream them. |
| `ygaraty stop [TARGET]` | Stop a background session by ID, port or PID. |
| `ygaraty connect [TARGET]` | Print API client examples for a session. |
| `ygaraty bench MODEL` | Benchmark local decoding. |
| `ygaraty join [URL]` | Alias for `ygaraty contribute`. |
| `ygaraty update` | Update the installation and keep workspaces. |
| `ygaraty compile` | Export a saved Tape plan. |
| `ygaraty train` | Run DiLoCo training. |
| `ygaraty models` or `ygaraty models list` | Model names and their default GGUF quantization. |
| `ygaraty models info NAME` | Hugging Face repository, default quantization and validation evidence. |
| `ygaraty launch` | Everything for a session in one command: model, keys, server, sharing, a live console and a chat prompt. |
| `ygaraty serve` | Only the server: no console, sharing or chat prompt. For services and scripts. |
| `ygaraty status [URL]` | A running server's state, workers and statistics. |
| `ygaraty toba` | Open the macOS Tobá desktop client attached to the latest or selected session (supports `--no-auth` on loopback). |
| `ygaraty contribute --runtime c [URL]` | Launch the standalone `ygaraty-agent` on PATH with the image set by `YGARATY_AGENT_IMAGE`. For direct Metal, use the [Metal build and image for your model](contributing-gpu.md#standalone-c-contributor-on-apple-metal). |
| `ygaraty contribute --runtime native [URL]` | On Apple Silicon, resolve the assigned Metal stage and verify or build its cached image and C agent. On Linux, use the existing Deno-hosted worker. Omit the link to paste it privately. [GPU contributor options](contributing-gpu.md#native-contributor) |
| `ygaraty contribute --runtime deno-native [URL]` | Start the Deno-hosted native helper or compiled-plan worker explicitly. `--runtime deno` runs the Deno WebGPU contributor. |
| `ygaraty model …` | Inspect a checkpoint, prepare and validate bundles ([model bundles](model-bundles.md)). |
| `ygaraty init --directory DIR` | Create an owner and a contributor key in a directory. |

## Launch or serve?

Both start the same server for the same model and answer the same chat page,
session page and API. They differ in what they do around it.

`launch` is for a person at a terminal. It prepares the model (from a supported
model name, a public bundle, a local bundle or a checkpoint), creates keys,
can share the links on your network (`--lan`) or the internet (`--public`,
through a Cloudflare tunnel), shows the invitation file and one live row per
worker while they load, and then opens a chat prompt with a status line pinned
to the top of the terminal. Press Ctrl-C at the prompt to stop the server.

`serve` is for running the server under a service manager (systemd, a
container) or a script. It downloads a supported model or reads a prepared
bundle, prints its links once, then logs HTTP requests. It never opens a
tunnel, a browser or a prompt. Model aliases download and prepare their Hugging Face checkpoint. Put it behind your
own HTTPS proxy and pass that address as `--public-url`.

| | `launch` | `serve` |
| --- | --- | --- |
| Model | `--model NAME`, `--bundle`, `--bundle-url` or `--checkpoint` | `--model NAME`, `--bundle` or `--bundle-url` |
| Workers | `--num-workers N` (required) | `--num-workers N`; with `--bundle`, the bundle's stage count |
| Workspace | `--workspace`, default `runs/MODEL/N-workers` | the same |
| Keys | created in the workspace | the same; `--keys DIR` to use your own |
| Sharing | `--lan`, `--public`, `--public-url` | `--public-url` (your own proxy) |
| Output | links, live worker rows, then a chat prompt | links once, then request logs |
| Preparing a checkpoint | yes (`--checkpoint`, `--prepare-only`) | no |

Options with the same name mean the same thing in both: `--model`,
`--num-workers`, `--workspace`, `--context`, `--memory-gb`, `--slots`,
`--host`, `--port`, `--route`, `--turn-host`, `--turn-secret-file`,
`--public-url`, `--show-invite`, `--open-status`, `--config` and `--save-config`.

```sh
# A person trying a model with two GPUs on the same network:
ygaraty launch --model s5-nano --num-workers 2 --lan --show-invite

# The same model as a service, behind your own HTTPS proxy:
ygaraty serve --model s5-nano --num-workers 2 --host 127.0.0.1 --port 8765 \
  --public-url https://ai.example.com
```

## Choose a model

```sh
ygaraty models list            # supported models
ygaraty models list --all      # also experimental ones (local checkpoints)
ygaraty models info s5-nano    # HF source, quantization and validation
ygaraty models info qwen3.5-9b --context 8192 --slots 2
ygaraty models info qwen3.5-9b --json
```

The catalog works offline. Download size is the full default GGUF shard
total in decimal GB, excluding metadata and optional draft models. The
single-worker RAM estimate uses GiB. It takes the larger of the registry
memory floor and the weights plus a runtime allowance (10% or 512 MiB,
whichever is larger), then adds per-slot state scaled from a 16K reference.
The default context is 4,096 tokens, or 32,768 for Qwen4. Recurrent state,
backend scratch space and other applications can change actual usage.

`fits` means the estimate uses at most 75% of physical RAM, `tight` uses
more than 75% up to 100%, and `over` exceeds physical RAM. `unknown`
means a measurement or profile is missing. Both `models` and `doctor`
suggest the largest default download that fits with this headroom.
Check GPU memory separately, especially with a discrete GPU.

The list comes from one committed file,
[`models.toml`](../ygaraty/backends/webgpu/models.toml): each model's profile, Hugging Face source and default quantization. To
add a model, change that file in a pull request. It is
Ygaraty's own list; hosted services such as Kaa keep separate registries.

For the verified single-worker 32K Metal configuration, see [32K chat on Apple Metal](advanced.md#32k-chat-on-apple-metal). Launch reports memory requirements after preparing the selected checkpoint.

Pass the model to `launch` positionally or with `--model`. For `serve`,
use `--model`. A saved configuration can also supply the name. With `--bundle`, `--bundle-url` or `--checkpoint`, `--model` is the
name apps use in API requests.

## Startup and terminal chat

A local `ygaraty run` shows the model name, readiness time and context
size before the chat prompt. Use `/links` for connection details or
`--request-log` for detailed startup and request logs. With terminal chat
disabled, the server prints the links automatically. Shared sessions,
multiple workers and `launch` keep the detailed worker display.

In a terminal, downloads show speed and, when size
is known, percentage and estimated time remaining. Redirected logs use
plain lines. The first ready time includes preparation and worker startup.

| Input | Effect |
| --- | --- |
| `/help` | List commands. |
| `/links` | Show the private web chat link and API connection details. |
| `/new` or `/reset` | Start a new conversation. |
| `/undo` | Remove the last exchange from the history sent with the next message. |
| `/retry` | Resend a failed or interrupted message. |
| `/metrics` | Toggle the summary after each reply. |
| `/last` | Show the last reply’s timing and token counts. |
| `/stats` or `/net` | Inspect session statistics or worker connections. |
| Ctrl-C during a reply | Stop displaying the reply and keep the prompt open. The client also requests cancellation when the server supplies a request ID. |
| Ctrl-D at the prompt | Leave terminal chat and keep the server running. |
| `/exit`, `/quit` or Ctrl-C at the prompt | Stop the server. |

## Session page and status

Every server has a session page at `/`. It shows:

- the model and whether the session is ready;
- each worker: waiting, downloading (with %), checking the GPU or ready, and
  whether it is still connected;
- how workers are linked: the relay, or WebRTC direct or through TURN;
- statistics: tokens, speed, time to first token, chats and answers.

It needs a key by default. The coordinator saves the private contributor
invitation in `keys/contributor.url` inside the workspace. Add `--show-invite`
to print it in the foreground. Use `--open-chat` for authenticated browser
access or `ygaraty open` for a background session. Start with `--open-status` to show the
status to anyone, without a key. It never shows keys or addresses.

Enable **Performance details** in web chat settings for a one-line summary. To check a
running server from a terminal:

```sh
ygaraty status                                   # discover a background session
ygaraty status 8765                              # choose a registered port
ygaraty status --workspace runs/s5-nano/2-workers
ygaraty status https://ai.example.com --key-file owner.key --json
ygaraty status https://192.168.1.20:8765 --workspace W --insecure   # --lan
```

`status` takes the key from `--key`, `--key-file`, `--workspace` or
`YGARATY_KEY`. With no arguments it discovers a registered background
session and reads its workspace key when needed. With no registered
sessions it tries `http://127.0.0.1:8765`. For multiple sessions, specify
a port, PID or ID in scripts. Interactive terminals offer a numbered menu.

## Save settings and restart

If the default workspace contains a legacy remote bundle, Ygaraty keeps
that session and its keys intact. Local GGUF preparation uses a sibling
directory such as `runs/qwen3.5-0.8b/1-workers-gguf` with its own keys.
Use `--dry-run` to see the selected path. An explicit `--workspace` always
selects the directory you specify.


`--save-config` writes the command's settings to `WORKSPACE/ygaraty.toml`.
Afterwards the same session starts with:

```sh
ygaraty launch --workspace runs/s5-nano/2-workers
# or, in that directory:
ygaraty launch
```

`launch` and `serve` read `--config FILE`, else `WORKSPACE/ygaraty.toml` when
`--workspace` is given, else `./ygaraty.toml`. Flags override the file. Keys are
option names without the leading dashes:

```toml
model = "s5-nano"
num-workers = 2
slots = 1
route = "relay"
lan = true
open-status = false
```

Unknown keys and invalid values are errors. Relative paths are relative to the
file's directory.

## Output limit

Token limits depend on the model and preparation path. When preparing a
checkpoint with `launch`, use `--context` for the combined prompt and reply
budget and `--max-tokens` for the reply limit. For example, to prepare a
local checkpoint with an 8,192-token context and up to 512 reply tokens, run

```sh
ygaraty launch --checkpoint ./checkpoint --model my-model --num-workers 1 \
  --context 8192 --max-tokens 512 --prepare-only
```

For `ygaraty model prepare`, the equivalent reply option is `--generate`.

## Exit codes and JSON

| Code | Meaning |
| --- | --- |
| 0 | Success; for `status`, the session is ready |
| 1 | The command failed (invalid setting, missing file, server unreachable, key refused) |
| 2 | Invalid command line (unknown option, missing value) |
| 3 | `status` only: the server answers but the session is not ready |

`models`, `models list`, `models info`, `status`, `doctor`, `bench`, `cache`, `ls`,
`ps`, `launch --prepare-only` and previews with `--dry-run` accept `--json`. The `model` subcommands
always print JSON results. With `--json`, runtime errors are printed as `{"error": "..."}` on standard output
as well as on standard error, and progress lines go to standard error.
`contribute` exits with its contributor process's code.

`ygaraty bootstrap` is deprecated: use `ygaraty launch --checkpoint DIR
--model NAME --num-workers N`, with `--prepare-only` to prepare without
starting.

## Plan hardware and manage transfers

```sh
ygaraty models fit --ram 16 --disk 20 --context 8192 --slots 1
ygaraty run qwen3.5-0.8b --quant auto --dry-run
ygaraty cache
ygaraty rm qwen3.5-0.8b --dry-run
```

Enter RAM and free disk in GiB. The calculator estimates a single worker
with a cold cache. Context and simultaneous slots affect state memory.
Treat tight fits cautiously, especially on shared-memory GPUs.

`--quant auto` prefers complete local GGUF sets, then considers repository
file sizes. Specify `--memory-gb` to override the memory budget. Offline
previews can fall back to registry defaults, so the final selection may
differ. An explicit remote model path already selects its weights.

Retry a pull to resume transfers or use `ygaraty cache --resume PATH` for
a .gguf.part file in the Ygaraty Hugging Face cache on the main revision.
Use the exact path from the cache listing. Preview removal with the name
or path from `ygaraty ls`. Omitting `--dry-run` deletes matching entries.
