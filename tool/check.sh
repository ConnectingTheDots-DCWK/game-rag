#!/usr/bin/env bash
# The one definition of green, run by the hooks, by hand and by CI. Each CI
# job runs one group by name, so a step added here is added to CI too (a new
# group needs its job in .github/workflows/ci.yml).
#
#   bash tool/check.sh            everything, in the order that fails fastest
#   bash tool/check.sh quick      fmt + clippy + tests (what a commit runs)
#   bash tool/check.sh <group>... lint, scripts, test, model, wasm, benches, deny
#
# Rust is rustup's, from rust-toolchain.toml, both ways. cargo-deny is
# mise.toml's: locally through tool/hook.sh (mise's shims), in CI (`CI` set)
# the one the workflow installed from that same pin. The model tests are
# skipped locally when the model is not fetched; in CI that is an error.
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

if [ -n "${CI:-}" ]; then deny=(cargo deny); else deny=(bash tool/hook.sh cargo deny); fi

lint() {
  step "rustfmt"
  cargo fmt --all --check
  step "clippy (warnings denied)"
  cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
}

docs() {
  step "rustdoc (warnings denied)"
  RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --locked
}

scripts() {
  step "testbed scripts' tests"
  python3 -I -m unittest discover -s testbed/suites -p 'test_*.py'
}

tests() {
  step "tests"
  # All features: the bake turns `onnx` on anyway, and `templates` is on
  # nowhere else in the workspace.
  cargo test --workspace --all-features --locked
}

model() {
  step "tests on the real embedding model"
  # Ignored by default because they need a model download
  # (bash tool/fetch_model.sh); CI always fetches it and runs them.
  if [ ! -f .cache/models/multilingual-e5-small-int8/model.onnx ]; then
    if [ -n "${CI:-}" ]; then
      echo "the model is not fetched: run bash tool/fetch_model.sh first." >&2
      return 1
    fi
    echo "skipped: the model is not fetched (bash tool/fetch_model.sh); CI runs them." >&2
    return 0
  fi
  cargo test --locked -p game-rag --features game-rag/onnx -p game-rag-bake -p game-rag-testbed -- --ignored
}

wasm() {
  step "wasm32-unknown-unknown builds the library crates"
  cargo check --locked --target wasm32-unknown-unknown -p game-rag -p game-rag-eval
  cargo check --locked --target wasm32-unknown-unknown -p game-rag --features templates
}

benches() {
  step "benches compile"
  cargo bench --workspace --all-features --no-run --locked
}

licences() {
  step "cargo deny"
  "${deny[@]}" --locked check
}

run() {
  case "$1" in
    quick) lint; scripts; tests ;;
    lint) lint; docs ;;
    scripts) scripts ;;
    test) tests ;;
    model) model ;;
    wasm) wasm ;;
    benches) benches ;;
    deny) licences ;;
    *) echo "check.sh: unknown group '$1'" >&2; exit 2 ;;
  esac
}

if [ $# -eq 0 ]; then
  lint; scripts; tests; model; docs; wasm; benches; licences
else
  for group in "$@"; do run "$group"; done
fi
