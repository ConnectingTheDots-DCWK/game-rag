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
# multilingual-e5-small unless the variant names base or large.
name=multilingual-e5-small
revision=614241f622f53c4eeff9890bdc4f31cfecc418b3
tokenizer=0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39
dim=384
case "$variant" in
  f32) dest="$root/.cache/models/multilingual-e5-small"
       onnx=(onnx/model.onnx ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665) ;;
  # Quantised for AVX-512 VNNI, the only int8 export upstream; ONNX Runtime
  # runs it on any x86-64, faster where the instructions exist. On an
  # emulated AVX2-only CPU it ranked srd.en within noise of a VNNI one
  # (docs/research/bootstrap-baseline).
  int8) dest="$root/.cache/models/multilingual-e5-small-int8"
        onnx=(onnx/model_qint8_avx512_vnni.onnx dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88) ;;
  # multilingual-e5-large's int8 export, 562 MB: the measured alternative
  # (docs/research/embedding-model-size), not the default.
  large-int8) name=multilingual-e5-large
              revision=3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3
              tokenizer=62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626
              dim=1024
              dest="$root/.cache/models/multilingual-e5-large-int8"
              onnx=(onnx/model_qint8_avx512_vnni.onnx 46f5d13dba7ade0160c67d346087d870162950882be17ff9319f873cf6fedff1) ;;
  # multilingual-e5-base's int8 export, 279 MB: the middle point, measured
  # in docs/research/embedding-model-size.
  base-int8) name=multilingual-e5-base
             revision=d128750597153bb5987e10b1c3493a34e5a4502a
             tokenizer=62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626
             dim=768
             dest="$root/.cache/models/multilingual-e5-base-int8"
             onnx=(onnx/model_qint8_avx512_vnni.onnx 2523551878658b305550d8759443822dbfda9ed9c8012ef2c354ba2c5b9de503) ;;
  *) echo "usage: fetch_model.sh [f32|int8|base-int8|large-int8]" >&2; exit 2 ;;
esac
base="https://huggingface.co/intfloat/$name/resolve/$revision"

fetch() { # <remote path> <local name> <sha256>
  local out="$dest/$2"
  if [[ -f "$out" ]] && echo "$3  $out" | sha256sum --check --status; then
    return
  fi
  echo "fetching $1" >&2
  curl --fail --location --silent --show-error --retry 5 --continue-at - --output "$out.part" "$base/$1"
  echo "$3  $out.part" | sha256sum --check --quiet
  mv "$out.part" "$out"
}

mkdir -p "$dest"
fetch "${onnx[0]}" model.onnx "${onnx[1]}"
fetch onnx/tokenizer.json tokenizer.json "$tokenizer"

# What the bake needs to know about the model that its files do not say:
# its name, the prefixes e5 was trained with, and its window.
cat > "$dest/model.json" <<JSON
{
  "id": "intfloat/$name@$revision$([[ $variant = f32 ]] || echo "/${variant##*-}")",
  "dim": $dim,
  "max_tokens": 512,
  "query_prefix": "query: ",
  "passage_prefix": "passage: "
}
JSON
echo "$dest"
