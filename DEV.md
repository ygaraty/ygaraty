# Developing Ygaraty

How to run and test the latest code from a checkout. User installation is in
the [README](README.md); maintainer packaging checks are in
[tools/README.md](tools/README.md).

## Run the latest code from a checkout

Run commands from the repository root using Python 3.12 or newer. If you already
used the standard installer, its Python has the coordinator dependencies. Use
it to run this checkout, including uncommitted changes:

```sh
~/.local/share/ygaraty/venv/bin/python -m ygaraty launch --model qwen3.5-0.8b --num-workers 1
```

For an isolated development environment, install just the declared dependencies
with [uv](https://docs.astral.sh/uv/). Ygaraty itself runs from the working tree:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r pyproject.toml --extra server --extra prepare --extra test
.venv/bin/python -m ygaraty launch --model qwen3.5-0.8b --num-workers 1
```

After an edit or branch update, restart the affected coordinator or contributor
with the same command. Repeat the dependency install when requirements change.
For generated browser modules, follow the rebuild instructions below. To check
which copy Python imports, run `.venv/bin/python -c 'import ygaraty; print(ygaraty.__file__)'`.

If you prefer the `ygaraty` console command, create a venv with
`python3 -m venv .venv`, run `.venv/bin/python -m pip install -e '.[server,prepare,test]'`
and use `.venv/bin/ygaraty`. Refresh the editable install after changes to entry
points or dependency declarations.

### Test a managed installation

The release installer installs a snapshot. To exercise it from this checkout,
choose a fresh installation directory:

```sh
YGARATY_SOURCE_DIR="$PWD" YGARATY_INSTALL_DIR="$HOME/.local/share/ygaraty-test" \
  bash ./install.sh --install-only
```

Use `ygaraty update` for installer-managed releases. For development, update
the checkout with Git and restart the process. A managed update fetches a Git
revision and does not include local edits.

## Launch for local testing

Links are local by default (`http://127.0.0.1:8765/…`); no tunnel is used.
Contributors on this machine or network connect over WebRTC without TURN and
fall back to the coordinator relay.

```sh
.venv/bin/python -m ygaraty launch --model qwen3.5-0.8b --num-workers 2
```

- `qwen3.5-0.8b` is the fastest model to test with: about 0.37 GB per worker,
  loaded in about a minute from Spaces.
- `--lan` shares the links on your network as `https://192.168.x.y:8765/…`
  with a self-signed certificate (each device accepts the warning once;
  `tools/headless-contributor.sh` accepts it automatically for private
  addresses). Plain `http://` LAN links would load without WebGPU.
- `--public` shares the links through a Cloudflare quick tunnel (needs
  `cloudflared` on PATH, or `YGARATY_CLOUDFLARED=/path/to/cloudflared`). Links
  go through Cloudflare, so workers use the relay, not WebRTC.
- `--request-log` prints HTTP requests and session events. By default the
  terminal shows the contributor link and one live row per worker.
- `--serve-weights` downloads all weights to this machine and serves them,
  instead of contributors fetching them from Spaces.
- `--port` and `--workspace` keep a second launch apart from the first.

When the model is ready, launch opens a `>` chat prompt. Each answer is
followed by a line with time to first token, tokens and tokens/s, and the route
with WebRTC link state. `/net` shows link details, `/reset` starts a new
conversation, `/quit` stops the server, and Ctrl-D closes only the prompt.

### Headless contributors

`tools/headless-contributor.sh` runs contributors as headless Chromium on this
machine's GPU and accepts automatically:

```sh
tools/headless-contributor.sh 'http://127.0.0.1:8765/#key=…' 2
```

Each contributor gets its own profile under `~/.cache/ygaraty/contributors/`,
which keeps its verified weight cache, so restarting is quick. Several runs can
share the machine. Progress is printed every 10 seconds; Ctrl-C stops every
browser the script started. Set `CHROMIUM` to choose another browser.

## Tests

From the repository root, with the development environment above:

```sh
.venv/bin/python -m pytest tests/core tests/inference_support tests/webgpu
node --test tests/webgpu/browser/*.test.mjs
.venv/bin/python tools/test_installer.py
.venv/bin/ruff check ygaraty/backends/webgpu
```

## Browser modules

The `.mjs` files in `ygaraty/backends/webgpu/browser/` are generated
from the `.mts` sources next to them. Edit the `.mts` file, then rebuild and
check that the committed output matches:

```sh
npm install --no-save --no-package-lock   # once; versions are pinned in package.json
npm run build                             # tsc
npm run check                             # generated files match their sources
```

Commit both the `.mts` source and the generated `.mjs`.

## Documentation website

The standalone MyST project lives in `docs/`. See [its maintainer guide](docs/README.md)
for local preview and strict builds. GitHub Actions checks pull requests and
publishes main to https://ygaraty.github.io/ygaraty/.
