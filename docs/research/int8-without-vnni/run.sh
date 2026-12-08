#!/usr/bin/env bash
# Does the int8 model, quantised for AVX-512 VNNI, rank as well on a CPU
# without it? Runs a suite natively and under QEMU user mode emulating a
# Haswell (AVX2, no AVX-512), against the same pack, as a player with an
# older CPU would run it against a pack baked on the developer's machine.
#
#   bash tool/fetch_model.sh
#   bash docs/research/int8-without-vnni/run.sh                 srd.en
#   bash docs/research/int8-without-vnni/run.sh srd.en scp.en   any suites
#
# Needs qemu-x86_64 (or qemu-x86_64-static) on PATH, or QEMU set to it.
# Without root: `apt-get download qemu-user-static && dpkg -x qemu-user-static_*.deb q`
# gives q/usr/bin/qemu-x86_64-static. Emulation is about 50 times slower:
# srd.en takes a few minutes, and its latency figures mean nothing.
set -euo pipefail
cd "$(dirname "$0")/../../.."
qemu="${QEMU:-$(command -v qemu-x86_64 || command -v qemu-x86_64-static || true)}"
[[ -n $qemu ]] || { echo "no qemu-x86_64 found; set QEMU" >&2; exit 2; }
model=.cache/models/multilingual-e5-small-int8
[[ -f $model/model.onnx ]] || { echo "fetch the model first: bash tool/fetch_model.sh" >&2; exit 2; }
cargo build --quiet --release -p game-rag-testbed
bin=target/release/game-rag-testbed

# Prove the emulated CPU is the one we mean: AVX2 present, AVX-512 absent,
# as ONNX Runtime's own CPU detection will see it.
probe=.cache/cpu-probe
mkdir -p "$probe"
cat > "$probe/probe.rs" <<'RS'
fn main() {
    println!(
        "avx2={} avx512f={} avx512vnni={}",
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("avx512f"),
        is_x86_feature_detected!("avx512vnni")
    );
}
RS
rustc -O -o "$probe/probe" "$probe/probe.rs"
echo "native:   $("$probe/probe")"
echo "emulated: $("$qemu" -cpu Haswell "$probe/probe" 2>/dev/null)"
"$qemu" -cpu Haswell "$probe/probe" 2>/dev/null | grep -q "avx2=true avx512f=false avx512vnni=false" \
  || { echo "the emulated CPU is not AVX2-only" >&2; exit 1; }

[[ $# -gt 0 ]] || set -- srd.en
for suite in "$@"; do
  for where in native emulated; do
    run=()
    [[ $where = emulated ]] && run=("$qemu" -cpu Haswell)
    # QEMU warns once per thread about TSX features TCG lacks; that is noise.
    text=$("${run[@]}" "$bin" run "testbed/suites/$suite.json" --model "$model" 2>/dev/null)
    printf "%-15s %-9s %s\n" "$suite" "$where" \
      "$(awk '$1=="MRR"{printf "MRR %s  ",$2} $1=="Recall"{printf "R@10 %s  ",$7} $1=="LeakRate"{printf "leak %s",$2}' <<<"$text")"
  done
done
