#!/usr/bin/env bash
# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

# Fail if the repository mentions personal paths or, when a pattern file is
# given, any of its names. Maintainers keep their list of internal host,
# service and project names outside this repository and point
# CHECK_PUBLIC_PATTERNS_FILE at it (one extended regular expression per
# line); without it only the generic patterns run. tests/test_public.py runs
# this script.
set -euo pipefail
cd "$(dirname "$0")/.."

PATTERN='/Users/[A-Za-z]|/home/[A-Za-z]|~/[A-Za-z]+/[A-Za-z]'
if [ -n "${CHECK_PUBLIC_PATTERNS_FILE:-}" ]; then
  extra=$(grep -vE '^[[:space:]]*(#|$)' "$CHECK_PUBLIC_PATTERNS_FILE" | paste -sd '|' -)
  [ -n "$extra" ] && PATTERN="$PATTERN|$extra"
fi

# Every tracked or new file, except the license.
files=$(git ls-files --cached --others --exclude-standard | grep -vE '^LICENSE$' || true)
[ -z "$files" ] && exit 0
if hits=$(echo "$files" | xargs grep -nIE "$PATTERN" 2>/dev/null); then
  echo "Possibly private references found:" >&2
  echo "$hits" >&2
  exit 1
fi
echo "check_public: clean"
