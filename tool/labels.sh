#!/usr/bin/env bash
# Makes the repository's labels match .github/labels.json, the one place the
# taxonomy is written. Creates and updates; with --prune, also deletes any
# label not in the file (GitHub's defaults, on a fresh repository). Labels
# are referenced by name from dependabot.yml and the issue templates, so a
# rename here is a rename there.
#
#   bash tool/labels.sh [--prune] [owner/repo]
set -euo pipefail
cd "$(dirname "$0")/.."
prune=false
[ "${1:-}" = --prune ] && { prune=true; shift; }
repo_args=()
[ -n "${1:-}" ] && repo_args=(--repo "$1")

jq -c '.[]' .github/labels.json | while read -r label; do
  gh label create "$(jq -r .name <<<"$label")" "${repo_args[@]}" --force \
    --color "$(jq -r .color <<<"$label")" \
    --description "$(jq -r .description <<<"$label")"
done

if $prune; then
  wanted=$(jq -r '.[].name' .github/labels.json)
  gh label list "${repo_args[@]}" --limit 500 --json name -q '.[].name' | while read -r name; do
    grep -qxF "$name" <<<"$wanted" || gh label delete "$name" "${repo_args[@]}" --yes
  done
fi
