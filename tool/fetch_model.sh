#!/usr/bin/env bash
# Downloads the embedding model into .cache/models/, checked against
# pinned digests: the bake and the tests embed with exactly these bytes, and
# the pack records their digest, so a changed upstream file must fail loudly
# here rather than silently produce different vectors.
#
# intfloat/multilingual-e5-small, MIT. Not committed: reproducible from
# this script.
#
#   bash tool/fetch_model.sh          the int8-quantised model, 118 MB (the default)
#   bash tool/fetch_model.sh f32      the f32 original, 470 MB, in its own
#                                     directory: a different digest, so packs
#                                     baked with one refuse the other
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
variant="${1:-int8}"
case "$variant" in
  f32) dest="$root/.cache/models/multilingual-e5-small"
       onnx=(onnx/model.onnx ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665) ;;
  # Quantised for AVX-512 VNNI, the only int8 export upstream; ONNX Runtime
  # runs it on any x86-64, faster where the instructions exist. On an
  # emulated AVX2-only CPU it ranked srd.en within noise of a VNNI one
  # (docs/research/bootstrap-baseline).
  int8) dest="$root/.cache/models/multilingual-e5-small-int8"
        onnx=(onnx/model_qint8_avx512_vnni.onnx dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88) ;;
  *) echo "usage: fetch_model.sh [f32|int8]" >&2; exit 2 ;;
esac
revision=614241f622f53c4eeff9890bdc4f31cfecc418b3
base="https://huggingface.co/intfloat/multilingual-e5-small/resolve/$revision"

fetch() { # <remote path> <local name> <sha256>
  local out="$dest/$2"
  if [[ -f "$out" ]] && echo "$3  $out" | sha256sum --check --status; then
    return
  fi
  echo "fetching $1" >&2
  curl --fail --location --silent --show-error --output "$out.part" "$base/$1"
  echo "$3  $out.part" | sha256sum --check --quiet
  mv "$out.part" "$out"
}

mkdir -p "$dest"
fetch "${onnx[0]}" model.onnx "${onnx[1]}"
fetch onnx/tokenizer.json tokenizer.json 0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39

# What the bake needs to know about the model that its files do not say:
# its name, the prefixes e5 was trained with, and its window.
cat > "$dest/model.json" <<JSON
{
  "id": "intfloat/multilingual-e5-small@$revision$([[ $variant = f32 ]] || echo "/$variant")",
  "dim": 384,
  "max_tokens": 512,
  "query_prefix": "query: ",
  "passage_prefix": "passage: "
}
JSON
echo "$dest"
