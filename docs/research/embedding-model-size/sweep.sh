#!/usr/bin/env bash
# multilingual-e5-small against multilingual-e5-large, both int8: every
# suite, the default weights and dense alone, with peak memory (max RSS of a
# run whose pack is already baked) and the bake's wall time. README.md has
# the results.
#
#   bash tool/fetch_model.sh && bash tool/fetch_model.sh large-int8
#   python3 -I testbed/corpora/scp/fetch.py
#   OUT=/tmp/e5 bash docs/research/embedding-model-size/sweep.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
out="${OUT:?set OUT to a directory for run files}"
mkdir -p "$out"
cargo build --quiet --release -p game-rag-testbed
bin=target/release/game-rag-testbed
printf "%-15s %-6s %-10s %6s %6s %5s %6s %7s %7s\n" suite model weights MRR R@10 leak ms peakMB first_s
for m in small large; do
  dir=.cache/models/multilingual-e5-$m-int8
  for s in srd.en srd.it srd.it-en scp.en elsenmar.en elsenmar.it elsenmar.it-en; do
    # The first run bakes the corpus if no pack is cached; its time says so.
    first=$( { /usr/bin/time -f "%e" "$bin" run "testbed/suites/$s.json" --model "$dir" >/dev/null 2>/dev/null; } 2>&1 )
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
