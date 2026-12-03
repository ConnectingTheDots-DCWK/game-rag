#!/usr/bin/env bash
# Prints the version mise.toml pins for a tool, so a workflow reads the pin
# instead of spelling it a second time: `bash tool/mise_pin.sh aqua:foo/bar`.
set -euo pipefail
tool=$1
line=$(grep -F "\"$tool\"" "$(dirname "$0")/../mise.toml") || { echo "no pin for $tool" >&2; exit 1; }
# Either `"tool" = "1.2.3"` or `"tool" = { version = "1.2.3", ... }`.
echo "$line" | sed -E 's/.*= *(\{ *version *= *)?"([^"]+)".*/\2/'
