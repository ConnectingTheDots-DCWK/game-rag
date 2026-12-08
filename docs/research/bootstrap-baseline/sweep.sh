#!/usr/bin/env bash
# The bootstrap's first numbers: every Elsenmar suite, with the f32 and the
# int8 model, under a handful of dense/lexical weightings. Prints one row
# per combination; README.md has the results and what we read in them.
#
#   bash tool/fetch_model.sh && bash tool/fetch_model.sh f32
#   bash docs/research/bootstrap-baseline/sweep.sh                   the Elsenmar suites
#   bash docs/research/bootstrap-baseline/sweep.sh srd.en scp.en     any suites
#
# With OUT set, each run's JSON report is also kept there, for per-query
# breakdowns.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cargo build --quiet --release -p game-rag-testbed
bin=target/release/game-rag-testbed
if [[ $# -gt 0 ]]; then suites=("$@"); else suites=(elsenmar.en elsenmar.it elsenmar.it-en); fi

printf "%-15s %-5s %-24s %6s %6s %6s %7s %5s %6s\n" suite model weights MRR R@1 R@5 nDCG@5 leak ms
for model in f32 int8; do
  dir=.cache/models/multilingual-e5-small
  [[ $model = int8 ]] && dir=$dir-int8
  for suite in "${suites[@]}"; do
    for w in "" "lexical=0" "dense=0" "dense=0.5,lexical=0.5" "dense=0.85,lexical=0.15" "dense=0.3,lexical=0.7"; do
      text=$("$bin" run "testbed/suites/$suite.json" --model "$dir" --weights "$w")
      if [[ -n ${OUT:-} ]]; then
        mkdir -p "$OUT"
        "$bin" run "testbed/suites/$suite.json" --model "$dir" --weights "$w" --json \
          >"$OUT/$suite.$model.${w:-default}.json"
      fi
      row() { awk -v k="$1" '$1 == k { print }' <<<"$text"; }
      at() { row "$1" | tr ' ' '\n' | grep -A1 "^@$2$" | tail -1; }
      printf "%-15s %-5s %-24s %6s %6s %6s %7s %5s %6s\n" "$suite" "$model" "${w:-default}" \
        "$(row MRR | awk '{print $2}')" "$(at Recall 1)" "$(at Recall 5)" "$(at nDCG 5)" \
        "$(row LeakRate | awk '{print $2}')" "$(row Latency | awk '{print $3}')"
    done
  done
done
