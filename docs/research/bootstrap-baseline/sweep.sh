#!/usr/bin/env bash
# The bootstrap's first numbers: every Elsenmar suite, with the f32 and the
# int8 model, under a handful of dense/lexical weightings. Prints one row
# per combination; README.md has the results and what we read in them.
#
#   bash tool/fetch_model.sh && bash tool/fetch_model.sh int8
#   bash docs/research/bootstrap-baseline/sweep.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
cargo build --quiet --release -p game-rag-testbed
bin=target/release/game-rag-testbed

printf "%-9s %-5s %-24s %6s %6s %6s %7s %5s %6s\n" suite model weights MRR R@1 R@5 nDCG@5 leak ms
for model in f32 int8; do
  dir=.cache/models/multilingual-e5-small
  [[ $model = int8 ]] && dir=$dir-int8
  for suite in en it it-en; do
    for w in "" "lexical=0" "dense=0" "dense=0.5,lexical=0.5" "dense=0.85,lexical=0.15" "dense=0.3,lexical=0.7"; do
      text=$("$bin" run "testbed/suites/elsenmar.$suite.json" --model "$dir" --weights "$w")
      row() { awk -v k="$1" '$1 == k { print }' <<<"$text"; }
      at() { row "$1" | tr ' ' '\n' | grep -A1 "^@$2$" | tail -1; }
      printf "%-9s %-5s %-24s %6s %6s %6s %7s %5s %6s\n" "$suite" "$model" "${w:-default}" \
        "$(row MRR | awk '{print $2}')" "$(at recall 1)" "$(at recall 5)" "$(at nDCG 5)" \
        "$(row leak | awk '{print $2}')" "$(row latency | awk '{print $3}')"
    done
  done
done
