#!/usr/bin/env bash
# Runs a pre-commit hook's command with `cargo` and mise's tools on PATH,
# however git was started. A terminal has them because a login shell put
# ~/.cargo/bin and mise's shims on PATH; a git run by an editor launched from
# the desktop has whatever the desktop session had, and every hook then dies
# with `command not found` (Ripple Effect paid for this once: tool/hook.sh
# there). `bash tool/hook.sh` rather than a bare script so Git for Windows
# runs it too.

# mise's shims first: a shim runs the version mise.toml pins.
shims="${MISE_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/mise}/shims"
[ -d "$shims" ] && PATH="$shims:$PATH"
command -v cargo >/dev/null 2>&1 || PATH="$HOME/.cargo/bin:$PATH"
export PATH

# Git exports GIT_DIR to a hook run from a worktree, and any git a tool below
# runs would then target this repository instead of its own.
unset GIT_DIR
exec "$@"
