#!/bin/sh
# Purpose: Verifies every script in scripts/ has Purpose/Needs/Run headers matching the generated table in docs/reference/scripts.md.
# Needs: POSIX shell, awk, and sed.
# Run: sh scripts/check-script-registry.sh
set -eu

ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$ROOT"

# The generator validates every script's required headers before printing a row.
expected=$(sh scripts/generate-script-docs.sh)
actual=$(sed -n '/^<!-- generated-table:start -->$/,/^<!-- generated-table:end -->$/p' docs/reference/scripts.md | sed '1d;$d')
if [ "$expected" != "$actual" ]; then
  echo "Script table drift detected in docs/reference/scripts.md." >&2
  echo "Expected:" >&2
  printf '%s\n' "$expected" >&2
  echo "Actual:" >&2
  printf '%s\n' "$actual" >&2
  exit 1
fi
echo "Verified script registry headers and docs/reference/scripts.md table."
