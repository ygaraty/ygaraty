# Troubleshooting

## Check a session

Find a session ID with `ygaraty ps` or `ygaraty ps --failed`. For a session named
`coding`, try these commands.

```bash
ygaraty doctor --session coding
ygaraty logs coding --errors -n 20
```

The session check reads up to 64 KiB from the end of the current attempt’s
log and checks configured workers over SSH. Older sessions may have logs from
several launches. Log matches are clues and can include resolved errors.
Use unfiltered logs for the full traceback. For a broken SSH link, restore
connectivity and run `ygaraty reconnect coding`.

Use `ygaraty doctor --remote studio` for one configured worker or
`ygaraty doctor --all` for all workers. The checks compare CLI versions and
runtime and chat files against this installation. A mismatch can occur even
when package versions match. Check both installations before updating.
The storage check flags missing cache drives or less than 128 MiB free.
The memory warning flags less than 1 GiB available. Use a model-specific
dry run to check whether a particular launch fits.

Add `--json` to doctor for local automation. A worker or session finding
returns exit code 1. Doctor output can include private details.

## Share a diagnostic report

`ygaraty diagnose --export` writes a new owner-only `ygaraty-diagnostics.json`
in the current directory. Supply a different filename after `--export` to
choose a destination. Existing files are preserved. Add `--all` to include
anonymous findings from SSH workers. By default the export stays local.

The report contains platform and software versions, session activity and
remote flags, and diagnostic codes. It excludes names, hosts, paths, URLs,
credentials, model identifiers and log text. Review it before sharing.
The command never uploads the file.

## Common problems

| Problem | What to do |
| --- | --- |
| `Python 3.12+ required` | Install Python 3.12 or newer with venv/pip, or set `PYTHON` to that executable. |
| Installation interrupted | Inspect the incomplete install directory. Choose a new absolute `YGARATY_INSTALL_DIR` to retry; the installer refuses to overwrite it. |
| `ygaraty` not found | Use `~/.local/share/ygaraty/venv/bin/ygaraty`, or add that bin directory to PATH. |
| Workspace is incomplete or belongs to another recipe | Keep it for inspection and select a new `--workspace`. Changing model preparation settings does not overwrite existing data. |
| Checkpoint does not match the profile | Check that GGUF, config and tokenizer belong to the intended model. Set the correct `--model`; custom names use inspected geometry. |
| Chat waits for contributors | For `launch`, use the invitation in `keys/contributor.url` or add `--show-invite`. Join once per requested worker. With Qwen4, assign a different `--slot` to each worker. |
| Background chat is still starting | Check `ygaraty ps` and `ygaraty logs -f`. Run `ygaraty open` when ready to open the authenticated chat. |
| Missing GGUF shard | Put all numbered parts together. For a two-part Qwen4 model, Ygaraty checks the local folder and known caches for a compatible n-gram table. Set `YGARATY_QWEN4_NGRAM_GGUF` to select one explicitly. |
| Insufficient disk space | Check `ygaraty run MODEL --dry-run`. Set `YGARATY_HF_CACHE_DIR` for downloads or `--workspace` for the prepared bundle on a drive with enough free space. |
| Shared link only works on the server | Links are local by default. Add `--lan` for your network or `--public` for the internet. |
| Public link cannot be created | Install [`cloudflared`](https://github.com/cloudflare/cloudflared#installing-cloudflared) (or set `YGARATY_CLOUDFLARED`) and allow outbound HTTPS. Retry launch, or use `--lan` on a local network. |
| Public link expired or tunnel disconnected | Rerun launch and share the new link. Prepared models and keys are reused. |
| Chat through the public link is slow | Quick-tunnel traffic uses the relay. For sustained use, supply your own stable endpoint with `--public-url`, or share with `--lan`. |
| WebGPU is unavailable | Use a WebGPU-capable browser/device and a secure context: localhost or HTTPS. |
| API gives 401 | Use the contents of `keys/owner.key`, not a filename, contributor key, or full private chat URL. |
| API gives 400 | Use text Chat Completions, temperature 0 and only the supported fields. See [API](api.md). |
| API gives 503 | Check contributor readiness and keep their tabs open. Also inspect server output for worker or execution failures. |
| Browser does not open on the server | Open the printed private chat link manually on your computer. `--open-chat` acts on the server's desktop. |
| GPU runs out of memory | Use smaller stages, a smaller context or fewer slots in a new workspace. Weight budget is not a total peak-memory estimate. |

The self-hosted coordinator is experimental. Offline tests cover orchestration
and fake engines/devices; real-model startup, generated text, browser behavior,
latency and memory of the extracted product still need end-to-end validation.
