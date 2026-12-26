#!/bin/sh
# te-model-recommender installer (POSIX sh, idempotent, no root required).
#
# What it does
#   1. checks that python3 >= 3.9 is available
#   2. makes sure the repository is present (clones it if you are not already
#      inside a checkout; when piped via `curl ... | sh` it clones into
#      $TE_MODEL_RECOMMENDER_DIR, default ~/.local/share/te-model-recommender)
#   3. creates (or reuses) a .venv next to it and runs `pip install -e .`
#      (the project has no third-party runtime dependencies)
#   4. verifies the `.venv/bin/te-model-recommend` CLI: --help and catalog list
#   5. prints the next steps for configuring your LLM and running a prompt
#
# It never prints, asks for, or stores an API key; the key only stays in the
# environment variable you configure yourself.
#
# Environment overrides
#   TE_MODEL_RECOMMENDER_DIR   where to clone when not already in a checkout
#   TE_MODEL_RECOMMENDER_REPO  git URL to clone (default: the GitHub repo)
#   PYTHON                     python interpreter to use (default: python3)
#   TE_MODEL_RECOMMENDER_SKIP_VENV=1  only verify python3 -m te_model_recommender
#   TE_MODEL_RECOMMENDER_NO_CLONE=1   never clone (fail if no repo is found)
#
# Usage
#   sh install.sh
#   curl -fsSL https://raw.githubusercontent.com/KangHsi/te-model-recommender/main/install.sh | sh
#   TE_MODEL_RECOMMENDER_DIR=/opt/te-model-recommender sh install.sh

set -eu

REPO_URL="${TE_MODEL_RECOMMENDER_REPO:-https://github.com/KangHsi/te-model-recommender.git}"
DEFAULT_DIR="${HOME:-/tmp}/.local/share/te-model-recommender"
TARGET_DIR="${TE_MODEL_RECOMMENDER_DIR:-$DEFAULT_DIR}"
PYTHON_BIN="${PYTHON:-python3}"
VENV_DIR=".venv"
SKIP_VENV="${TE_MODEL_RECOMMENDER_SKIP_VENV:-0}"
NO_CLONE="${TE_MODEL_RECOMMENDER_NO_CLONE:-0}"

say() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# 1. python3 >= 3.9
# ---------------------------------------------------------------------------
command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "python3 was not found. Install Python 3.9 or newer first (https://www.python.org/downloads/), then re-run this script."

if ! "$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1; then
    found="$("$PYTHON_BIN" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null || printf 'unknown')"
    die "Python 3.9+ is required, but $PYTHON_BIN is $found. Install Python 3.9 or newer (or set PYTHON=/path/to/python3) and re-run."
fi
say "Using $("$PYTHON_BIN" -c 'import sys; print("Python %d.%d.%d" % sys.version_info[:3])')"

# ---------------------------------------------------------------------------
# 2. locate or clone the repository
# ---------------------------------------------------------------------------
is_repo() {
    [ -f "$1/pyproject.toml" ] && [ -f "$1/te_model_recommender/__init__.py" ]
}

is_git_checkout() {
    # .git may be a directory (normal clone) or a file (git worktree / submodule)
    [ -e "$1/.git" ]
}

find_repo_dir() {
    # a) the directory next to this script (works for `sh /path/to/install.sh`
    #    from anywhere).  When piped via `curl ... | sh` or `sh -s < file`,
    #    $0 is the shell itself and is skipped.
    if [ -n "${0:-}" ] && [ "$0" != "sh" ] && [ "$0" != "-sh" ] && [ "$0" != "bash" ] && [ -f "$0" ]; then
        script_dir="$(cd "$(dirname "$0")" 2>/dev/null && pwd || true)"
        if [ -n "$script_dir" ] && is_repo "$script_dir" && is_git_checkout "$script_dir"; then
            printf '%s\n' "$script_dir"; return 0
        fi
    fi
    # b) a git checkout in the current directory or one of its parents
    dir="$(pwd)"
    while :; do
        if is_repo "$dir" && is_git_checkout "$dir"; then
            printf '%s\n' "$dir"; return 0
        fi
        parent="$(dirname "$dir")"
        [ "$parent" = "$dir" ] && break
        dir="$parent"
    done
    return 1
}

REPO_DIR=""
if REPO_DIR="$(find_repo_dir)"; then
    say "Found repository at $REPO_DIR"
else
    if [ "$NO_CLONE" = "1" ]; then
        die "not inside a te-model-recommender checkout and TE_MODEL_RECOMMENDER_NO_CLONE=1 is set."
    fi
    command -v git >/dev/null 2>&1 || die "git is required to clone the repository. Install git, or clone $REPO_URL manually and run install.sh from inside the checkout."
    if is_repo "$TARGET_DIR" && is_git_checkout "$TARGET_DIR"; then
        say "Reusing existing checkout at $TARGET_DIR"
        REPO_DIR="$TARGET_DIR"
    else
        say "Cloning $REPO_URL into $TARGET_DIR ..."
        mkdir -p "$(dirname "$TARGET_DIR")" || die "cannot create the parent directory of $TARGET_DIR"
        if ! git clone --depth 1 "$REPO_URL" "$TARGET_DIR"; then
            die "git clone failed. Check your network connection, or clone the repository manually and run install.sh from inside it."
        fi
        REPO_DIR="$TARGET_DIR"
    fi
fi

# normalize to an absolute path
REPO_DIR="$(cd "$REPO_DIR" && pwd)"
say "Repository: $REPO_DIR"

# ---------------------------------------------------------------------------
# 3. virtualenv + editable install (no third-party dependencies)
# ---------------------------------------------------------------------------
if [ "$SKIP_VENV" = "1" ]; then
    warn "TE_MODEL_RECOMMENDER_SKIP_VENV=1: skipping .venv creation and pip install."
    say "Running directly with: cd \"$REPO_DIR\" && $PYTHON_BIN -m te_model_recommender ..."
    CLI_OK=0
else
    if [ -x "$REPO_DIR/$VENV_DIR/bin/python" ]; then
        say "Reusing existing virtualenv at $REPO_DIR/$VENV_DIR"
    else
        say "Creating virtualenv at $REPO_DIR/$VENV_DIR ..."
        "$PYTHON_BIN" -m venv "$REPO_DIR/$VENV_DIR" || die "could not create a virtualenv (on Debian/Ubuntu install python3-venv, then re-run)."
    fi
    VENV_PY="$REPO_DIR/$VENV_DIR/bin/python"
    [ -x "$VENV_PY" ] || die "virtualenv python not found at $VENV_PY"

    # Installed helpfully but never fatal: the tool has no third-party runtime
    # dependencies and can always be run as `python3 -m te_model_recommender`.
    if ! "$VENV_PY" -m pip --version >/dev/null 2>&1; then
        say "virtualenv has no pip; skipping pip install (python3 -m te_model_recommender works without it)."
    elif ! "$VENV_PY" -m pip install -e "$REPO_DIR" >/dev/null 2>&1; then
        # Older pip (e.g. 21.x from Python 3.9) cannot build pyproject-only
        # projects in editable mode, and build isolation may need network.
        say "Initial pip install failed; trying to upgrade pip and retry ..."
        "$VENV_PY" -m pip install --quiet --upgrade pip >/dev/null 2>&1 || true
        if ! "$VENV_PY" -m pip install --quiet -e "$REPO_DIR" >/dev/null 2>&1; then
            "$VENV_PY" -m pip install --quiet --no-build-isolation -e "$REPO_DIR" >/dev/null 2>&1 || true
        fi
    fi
    CLI="$REPO_DIR/$VENV_DIR/bin/te-model-recommend"
    CLI_OK=1
    if [ ! -x "$CLI" ]; then
        warn "could not install the console script into the virtualenv (offline or old pip)."
        say "No problem: the tool works without installation via python3 -m te_model_recommender."
        CLI_OK=0
    fi
fi

# ---------------------------------------------------------------------------
# 4. verify the CLI
# ---------------------------------------------------------------------------
verify_cli() {
    # runs in $REPO_DIR so the bundled catalog is found regardless of install method
    ( cd "$REPO_DIR" && "$@" --help >/dev/null 2>&1 ) || return 1
    ( cd "$REPO_DIR" && "$@" catalog list --json >/dev/null 2>&1 ) || return 1
    return 0
}

if [ "$CLI_OK" = "1" ] && [ -x "$CLI" ]; then
    if verify_cli "$CLI"; then
        say "Verified: $CLI --help and catalog list work."
        count="$( cd "$REPO_DIR" && "$CLI" catalog list --json 2>/dev/null | "$VENV_PY" -c 'import json,sys; print(json.load(sys.stdin)["catalog_size"])' 2>/dev/null || true)"
        [ -n "$count" ] && say "Bundled catalog: $count models (expect 47: text=19, image=7, video=14, audio=4, embedding=2, file=1)."
        RUN_CMD="cd \"$REPO_DIR\" && .venv/bin/te-model-recommend"
    else
        warn "the installed CLI did not respond correctly; falling back to python3 -m te_model_recommender"
        CLI_OK=0
    fi
fi

if [ "$CLI_OK" = "0" ]; then
    if verify_cli "$PYTHON_BIN" -m te_model_recommender; then
        say "Verified: $PYTHON_BIN -m te_model_recommender works (no install needed)."
        RUN_CMD="cd \"$REPO_DIR\" && $PYTHON_BIN -m te_model_recommender"
    else
        die "could not verify te_model_recommender from $REPO_DIR"
    fi
fi

# ---------------------------------------------------------------------------
# 5. next steps
# ---------------------------------------------------------------------------
cat <<EOF

Installation complete.

Next: point the recommender at your own OpenAI-compatible LLM (the tool does
not ship a key and never prints or stores one).

  export RECOMMENDER_LLM_API_KEY="sk-..."        # or OPENAI_API_KEY
  # optional: RECOMMENDER_LLM_BASE_URL=https://api.openai.com/v1
  # optional: RECOMMENDER_LLM_MODEL=gpt-4o-mini    # or OPENAI_MODEL
  # other OpenAI-compatible services: --llm-base-url / --llm-model / --llm-api-key

Try it:

  $RUN_CMD recommend "写一段 Python 代码，帮我 debug 这个报错"
  $RUN_CMD recommend "生成一个 9:16 竖屏口播视频，30 秒，带配音" --top-k 3 --json
  $RUN_CMD catalog list
  $RUN_CMD catalog refresh      # update the catalog snapshot with the free te CLI commands

Catalog updates:
  - The bundled snapshot has 47 models (text=19, image=7, video=14, audio=4, embedding=2, file=1).
  - Before each `recommend`, the tool checks TE for catalog updates with the free,
    read-only `te model list` command (no TE account, API key or repo access needed),
    refreshes the user cache (~/.cache/te-model-recommender/catalog.json) when the
    catalog changed, and falls back to the current snapshot if `te` is missing,
    offline or fails. Disable with --no-auto-update or RECOMMENDER_AUTO_UPDATE=0.
  - Optional: install the public `te` CLI with
      curl -fsSL https://dev.tokenease.ai/install.sh | sh
    (it installs to ~/.local/bin; use --te-bin or TE_BIN to point at another path).

Without installing anything you can also run it directly:

  cd "$REPO_DIR" && $PYTHON_BIN -m te_model_recommender catalog list

Docs: $REPO_DIR/README.md (Quickstart, LLM configuration, how it works)
      $REPO_DIR/AGENT_INSTALL.md (copy-paste prompt for AI coding agents)
EOF
