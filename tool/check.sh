#!/usr/bin/env bash
# Everything CI runs, in the order that fails fastest. The pre-push hook runs
# this; .github/workflows/ci.yml runs the same steps as separate jobs. If you
# add a step, add it in both places.
#
#   bash tool/check.sh          everything
#   bash tool/check.sh quick    fmt + clippy + tests (what a commit runs)
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

step "rustfmt"
cargo fmt --all --check

step "clippy (warnings denied)"
cargo clippy --workspace --all-targets --locked -- -D warnings

step "tests"
cargo test --workspace --locked

[ "${1:-}" = quick ] && exit 0

step "rustdoc (warnings denied)"
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked

step "wasm32-unknown-unknown builds the library crates"
cargo check --locked --target wasm32-unknown-unknown -p game-rag -p game-rag-eval

step "benches compile"
cargo bench --workspace --no-run --locked

step "cargo deny"
if command -v cargo-deny >/dev/null 2>&1; then
  cargo deny --locked check
else
  echo "cargo-deny is not installed (mise install); CI runs it." >&2
  exit 1
fi
