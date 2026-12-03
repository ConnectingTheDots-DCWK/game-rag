#!/usr/bin/env bash
# The pre-commit hook's secret scan: TruffleHog over what is staged, failing
# on any finding. CI's half is .github/workflows/secrets.yml.
if ! command -v trufflehog >/dev/null 2>&1; then
  echo "trufflehog is not installed, so this commit cannot be scanned for secrets." >&2
  echo "Run \`mise install\` (mise.toml pins it), then commit again." >&2
  exit 1
fi
# --no-update: a scan otherwise replaces its own binary with the newest
# release in place, and the pin in mise.toml stops meaning anything.
TRUFFLEHOG_PRE_COMMIT=1 exec trufflehog git file://. --no-update \
  --exclude-paths=tool/trufflehog/exclude.txt
