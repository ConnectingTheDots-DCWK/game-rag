#!/usr/bin/env bash
# Every run behind README.md, into results/<date>-<host>.md. Needs the
# small and large int8 models (bash tool/fetch_model.sh, and large-int8).
# ORT-format conversions and vectors go to .cache/model-loading/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
(cd docs/research/model-loading && cargo build -q --release)
B=docs/research/model-loading/target/release/model-loading-spike
O=.cache/model-loading
Q=testbed/suites/uesp.en.json
mkdir -p "$O"
out="docs/research/model-loading/results/$(date +%F)-${1:-$(hostname)}.md"
{
  echo "# Raw runs, $(date +%F)"
  echo
  echo "1 thread; $Q's queries, 300 for e5-small and 100 for e5-large. Columns:"
  echo "resident, anonymous and file-backed MB, the Rust heap, peak resident."
  for m in small large; do
    D=.cache/models/multilingual-e5-$m-int8
    n=$([ $m = large ] && echo 100 || echo 300)
    for l in 1 2 3; do "$B" convert "$D/model.onnx" "$O/e5-$m.l$l.ort" $l; done
    echo; echo "## e5-$m"
    for run in "bytes|" "file|" "ort|1" "ort|2" "ort|3"; do
      mode=${run%|*}; level=${run#*|}
      for env in "" "DROP_MAPPED=1"; do
        [ "$mode" != ort ] && [[ $env == *DROP* ]] && continue
        [ "$mode" = ort ] && [ "$level" != 2 ] && [ -n "$env" ] && continue
        [ "$mode" = file ] && [ -n "$env" ] && continue
        tag="$m.$mode$level$(echo "$env" | tr -dc 'A-Z' | tr 'A-Z' 'a-z' | cut -c1-12)"
        echo; echo "### $mode${level:+ (level $level)}${env:+, $env}"; echo
        env $env "$B" run "$mode" "$D" "$Q" "$O/$tag.f32" "${level:+$O/e5-$m.l$level.ort}" $n | tail -n +2
        echo; echo -n "against bytes: "
        "$B" compare "$O/$m.bytes.f32" "$O/$tag.f32"
      done
    done
  done
} > "$out"
echo "$out"
