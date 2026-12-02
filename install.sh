#!/usr/bin/env bash
# Public self-host installer. Works from a checkout or via curl | bash.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: install.sh --num-workers N [launch options]
       install.sh --install-only
       install.sh --update

Install the public server and prepare/launch a WebGPU chat coordinator.
Requires Python 3.12+ with venv/pip and Git. Public sharing needs cloudflared.
Choose a model and 1–4 workers; launch prints estimated GPU RAM per worker.
Prepared artifacts are downloaded and verified; no local checkpoint is needed.
Use --bundle-url for another public bundle or --checkpoint for local preparation.
Links work on this machine by default; add --public for a temporary public link.
Launch options include --workspace, --model, --open-chat, --host and --port.

Environment:
  YGARATY_INSTALL_DIR  Installation directory (default: ~/.local/share/ygaraty)
  YGARATY_REF          Public Git branch/tag/commit (default: v0.1.0a1)
  YGARATY_WORKSPACE_ROOT  Model cache parent (default: INSTALL_DIR/workspaces)
  YGARATY_SOURCE_DIR   Install an existing public checkout instead of downloading
  PYTHON              Python executable (default: python3)

Reruns reuse the installed environment. Use --update to install latest main
(or YGARATY_REF) while preserving workspaces. Stop running servers first. No sudo, shell profile edits, or background service setup.
HELP
}
fail() { printf 'ygaraty: %s\n' "$*" >&2; exit 1; }

main() {
    case "${1:-}" in
        -h|--help) usage; return ;;
    esac
    if [[ "${1:-}" == --update ]]; then
        [[ $# == 1 ]] || fail '--update takes no other arguments; select a version with YGARATY_REF'
        local update_root=${YGARATY_INSTALL_DIR:-"$HOME/.local/share/ygaraty"}
        [[ "$update_root" == /* ]] || fail 'YGARATY_INSTALL_DIR must be an absolute path'
        [[ -f "$update_root/.installed" && -x "$update_root/venv/bin/python" ]] || fail 'No complete installation to update'
        local update_ref=${YGARATY_REF:-main}
        [[ "$update_ref" != -* && -n "$update_ref" ]] || fail 'Invalid update ref'
        local update_tmp
        update_tmp=$(mktemp -d)
        trap 'rm -rf -- "$update_tmp"' EXIT
        git init -q "$update_tmp/source"
        git -C "$update_tmp/source" remote add origin https://github.com/ygaraty/ygaraty.git
        git -C "$update_tmp/source" fetch --depth 1 origin "$update_ref"
        git -C "$update_tmp/source" checkout -q --detach FETCH_HEAD
        "$update_root/venv/bin/python" "$update_tmp/source/ygaraty/update.py" \
            --install-dir "$update_root" --ref "$update_ref"
        rm -rf -- "$update_tmp"
        trap - EXIT
        return
    fi
    local install_only=false
    if [[ "${1:-}" == --install-only ]]; then
        [[ $# == 1 ]] || fail '--install-only takes no other arguments'
        install_only=true
    fi
    if [[ "$install_only" == false ]]; then
        local has_workers=false argument
        for argument in "$@"; do
            case "$argument" in
                --num-workers|--num-workers=*|--workers|--workers=*|--contributors|--contributors=*) has_workers=true ;;
            esac
        done
        [[ "$has_workers" == true ]] || fail '--num-workers is required (for example --num-workers 2)'
    fi
    local root=${YGARATY_INSTALL_DIR:-"$HOME/.local/share/ygaraty"}
    local python=${PYTHON:-python3}
    local ref=${YGARATY_REF:-v0.1.0a1}
    [[ "$root" == /* ]] || fail 'YGARATY_INSTALL_DIR must be an absolute path'
    local executable="$root/venv/bin/ygaraty"
    if [[ ! -f "$root/.installed" ]]; then
        command -v "$python" >/dev/null || fail 'Install Python 3.12+ or set PYTHON'
        "$python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else "Python 3.12+ required")'
        local source=${YGARATY_SOURCE_DIR:-}
        if [[ -z "$source" ]]; then
            command -v git >/dev/null || fail 'Git is required to download the public source'
        else
            source=$(cd -- "$source" && pwd)
            [[ -f "$source/ygaraty/backends/webgpu/cli.py" && -f "$source/pyproject.toml" ]] || fail 'YGARATY_SOURCE_DIR must be the public repository root'
        fi
        mkdir -p -- "$(dirname -- "$root")"
        mkdir -- "$root" || fail 'Installation directory already exists without a completion marker; inspect it and choose another YGARATY_INSTALL_DIR'
        if [[ -z "$source" ]]; then
            source="$root/source"
            git init -q "$source"
            git -C "$source" remote add origin https://github.com/ygaraty/ygaraty.git
            git -C "$source" fetch --depth 1 origin "$ref"
            git -C "$source" checkout -q --detach FETCH_HEAD
        fi
        "$python" -m venv "$root/venv"
        "$root/venv/bin/python" -m pip install --upgrade --only-binary=:all: 'pip>=26.2'
        "$root/venv/bin/python" -m pip install \
            "$source[server,prepare]"
        "$root/venv/bin/python" -I -c 'import uvicorn; from ygaraty.backends.webgpu.server import create_app'
        "$executable" --help >/dev/null
        printf '%s\n' "$ref" > "$root/.installed"
    fi
    local installed_ref
    installed_ref=$(cat "$root/.installed")
    [[ -z "${YGARATY_REF:-}" || "$installed_ref" == "$ref" ]] || fail "Installed version is $installed_ref, requested $ref. Choose another YGARATY_INSTALL_DIR to install a different version."
    [[ -x "$executable" ]] || fail 'Installation is incomplete: missing venv/bin/ygaraty'
    printf 'Ygaraty installed: %s\n' "$executable"
    printf '\nFor this terminal, run:\n  export PATH=%q:"$PATH"\n' "$root/venv/bin"
    printf 'To keep ygaraty available in new terminals, add that export line to\n'
    printf '  ~/.zshrc for Zsh, or ~/.bashrc for Bash, then open a new terminal.\n'
    printf 'For Bash login shells, ensure ~/.bash_profile sources ~/.bashrc.\n\n'
    if [[ "$install_only" == true ]]; then
        printf 'Run: %q launch --model qwen3.5-9b --num-workers 2 --workspace %q\n' "$executable" "$root/workspaces/qwen3.5-9b"
        return
    fi
    export YGARATY_WORKSPACE_ROOT=${YGARATY_WORKSPACE_ROOT:-"$root/workspaces"}
    exec "$executable" launch "$@"
}

# Keep execution last so a truncated download cannot run a partial installer.
main "$@"
