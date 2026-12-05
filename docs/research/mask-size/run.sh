#!/usr/bin/env bash
# Accuracy against what the asker may know: every answerable question of a
# suite, asked with the whole corpus loaded, with the answer plus 10, 25, 50
# or 100 random documents, and with a role's documents. README.md has the
# results.
#
#   bash tool/fetch_model.sh; bash tool/fetch_model.sh large-int8
#   python3 -I testbed/corpora/scp/fetch.py
#   OUT=/tmp/masks bash docs/research/mask-size/run.sh [models] [suites]
#
# models defaults to "small large"; suites to "srd.en srd.it-en scp.en".
set -uo pipefail
cd "$(dirname "$0")/../../.."
out="${OUT:?set OUT to a directory for suites and run files}"
mkdir -p "$out"
cargo build --quiet --release -p game-rag-testbed
bin=target/release/game-rag-testbed
suites="${2:-srd.en srd.it-en scp.en}"
for s in $suites; do
  python3 -I docs/research/mask-size/masks.py "testbed/suites/$s.json" "$out"
done
printf "%-10s %-6s %-5s %7s %7s %7s %-15s %5s\n" suite model mask Hit@1 Hit@10 MRR "95% CI" leak
for m in ${1:-small large}; do
  dir=.cache/models/multilingual-e5-$m-int8
  for s in $suites; do
    for mask in all role r100 r50 r25 r10; do
      text=$("$bin" run "$out/$s.$mask.json" --model "$dir" --out "$out/$s.$mask.$m.run.json" 2>&1)
      at() { awk -v k="$1" '$1 == k { print }' <<<"$text" | tr ' ' '\n' | grep -A1 "^@$2$" | tail -1; }
      mrr=$(awk '$1 == "MRR" { print $2, $5 }' <<<"$text" | tr -d ')')
      printf "%-10s %-6s %-5s %7s %7s %7s %-15s %5s\n" "$s" "$m" "$mask" \
        "$(at HitRate 1)" "$(at HitRate 10)" "${mrr% *}" "${mrr#* }" \
        "$(awk '$1 == "LeakRate" { print $2 }' <<<"$text")"
    done
  done
done
