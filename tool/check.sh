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
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings

step "testbed scripts' tests"
python3 -I -m unittest discover -s testbed/suites -p 'test_*.py'

step "tests"
# All features: the bake turns `onnx` on anyway, and `templates` is on
# nowhere else in the workspace.
cargo test --workspace --all-features --locked

[ "${1:-}" = quick ] && exit 0

step "tests on the real embedding model"
# Ignored by default because they need a model download; CI always fetches
# it and runs them, so here they are a courtesy when the model is present.
if [ -f .cache/models/multilingual-e5-small-int8/model.onnx ]; then
  cargo test --locked -p game-rag --features game-rag/onnx -p game-rag-bake -p game-rag-testbed -- --ignored
else
  echo "skipped: the model is not fetched (bash tool/fetch_model.sh); CI runs them." >&2
fi

step "rustdoc (warnings denied)"
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --locked

step "wasm32-unknown-unknown builds the library crates"
cargo check --locked --target wasm32-unknown-unknown -p game-rag -p game-rag-eval
cargo check --locked --target wasm32-unknown-unknown -p game-rag --features templates

step "benches compile"
cargo bench --workspace --all-features --no-run --locked

step "cargo deny"
if command -v cargo-deny >/dev/null 2>&1; then
  cargo deny --locked check
else
  echo "cargo-deny is not installed (mise install); CI runs it." >&2
  exit 1
fi
