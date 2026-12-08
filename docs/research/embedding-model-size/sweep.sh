#!/usr/bin/env bash
# multilingual-e5-small, base and large, all int8: every
# suite, the default weights and dense alone, with peak memory (max RSS of a
# run whose pack is already baked) and the bake's wall time. README.md has
# the results.
#
#   bash tool/fetch_model.sh; bash tool/fetch_model.sh base-int8
#   bash tool/fetch_model.sh large-int8
#   python3 -I testbed/corpora/scp/fetch.py
#   OUT=/tmp/e5 bash docs/research/embedding-model-size/sweep.sh [models]
#
# models defaults to "small base large"; name a subset to rerun only those.
set -uo pipefail
cd "$(dirname "$0")/../../.."
out="${OUT:?set OUT to a directory for run files}"
mkdir -p "$out"
cargo build --quiet --release -p game-rag-testbed
bin=target/release/game-rag-testbed
printf "%-15s %-6s %-10s %6s %6s %5s %6s %7s %7s\n" suite model weights MRR R@10 leak ms peakMB first_s
for m in ${1:-small base large}; do
  dir=.cache/models/multilingual-e5-$m-int8
  for s in srd.en srd.it srd.it-en scp.en elsenmar.en elsenmar.it elsenmar.it-en; do
    # The first run bakes the corpus if no pack is cached; its time says so.
    /usr/bin/time -o "$out/$s.$m.first" -f "%e" "$bin" run "testbed/suites/$s.json" --model "$dir" >/dev/null 2>&1
    first=$(cat "$out/$s.$m.first")
    for w in default lexical=0; do
      ws=$w; [[ $w = default ]] && ws=""
      text=$( { /usr/bin/time -f "RSS %M" "$bin" run "testbed/suites/$s.json" --model "$dir" \
        --weights "$ws" --out "$out/$s.$m.$w.json"; } 2>&1 )
      row() { awk -v k="$1" '$1 == k { print }' <<<"$text"; }
      printf "%-15s %-6s %-10s %6s %6s %5s %6s %7s %7s\n" "$s" "$m" "$w" \
        "$(row MRR | awk '{print $2}')" "$(row Recall | awk '{print $7}')" \
        "$(row LeakRate | awk '{print $2}')" "$(row Latency | awk '{print $3}')" \
        "$(( $(row RSS | awk '{print $2}') / 1024 ))" "$first"
    done
  done
done
