#!/usr/bin/env bash
# The checks a pushed commit must pass, runnable on this machine.
#
# There is no CI here: every GitHub Actions run on this account ends as
# `startup_failure` with zero jobs, so "green upstream" is not a signal. This
# script is the signal, and it is ordered cheapest-first so a typo fails in
# two seconds rather than after the GPU tier.
#
#   ./scripts/ci_local.sh          # lint + unit + contracts (a few minutes)
#   ./scripts/ci_local.sh --full   # also every L0 differential (~15 min)
#
set -euo pipefail
cd "$(dirname "$0")/.."

say() { printf '\n=== %s\n' "$*"; }

say "dataset manifest"
# 只校验清单本身的形状，不要求本机有数据。放在 ruff 之前：它比 lint 还便宜。
python tools/data_check.py --lint

say "ruff"
if command -v uvx >/dev/null 2>&1; then
  uvx ruff@0.17.6 check src tests tools
else
  python -m ruff check src tests tools
fi

say "unit tests (no device)"
python -m tests.quick

say "skill page vs registry"
# The shipped skill is rendered from the registry; a stale page would teach an
# agent a contract the code no longer has. This is the same fact in two places
# by construction, so the check is what makes them unable to disagree.
python -m statools skill --check

say "contracts (device)"
# Every registered entry point has one; a hard-coded list of three let the
# other eleven drop out of the contract tier without anyone noticing. A file
# that is missing is now a failure, not a silent `continue`.
skipped=0
for f in tests/check_*_api.py; do
  [ -f "$f" ] || { echo "  no contract checks found" >&2; exit 1; }
  printf '  %s\n' "$f"
  rc=0
  python "$f" >/dev/null || rc=$?
  case "$rc" in
    0)  ;;
    77) skipped=$((skipped + 1))
        echo "    skipped -- a reference it needs is absent; not a pass" ;;
    *)  echo "    FAILED: $f (exit $rc)"; exit 1 ;;
  esac
done

if [ "${1:-}" = "--full" ]; then
  say "L0 differentials (device, slow)"
  # --strict is the release gate: a SKIP there is a hole in the evidence, and
  # without it the full run printed ok while checks had not compared anything.
  python -m tests.check_all --strict
fi

if [ "$skipped" -gt 0 ]; then
  say "ok -- $skipped contract check(s) skipped; this is not a release pass"
else
  say "ok"
fi
