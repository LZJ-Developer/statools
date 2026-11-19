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
# 只校验清单本身的形状，不要求本机有数据。放在 ruff 之前：它比 lint 还便宜，
# 而且 ruff 现在有既有告警，排在它后面就永远跑不到。
python tools/data_check.py --lint

say "ruff"
if command -v uvx >/dev/null 2>&1; then
  uvx ruff check src tests tools
else
  ruff check src tests tools
fi

say "unit tests (no device)"
python -m tests.quick

say "contracts (device)"
for f in tests/check_stagate_api.py tests/check_stalocator_api.py \
         tests/check_stacame_api.py; do
  [ -f "$f" ] || continue
  printf '  %s\n' "$f"
  rc=0
  python "$f" >/dev/null || rc=$?
  case "$rc" in
    0)  ;;
    77) echo "    skipped -- a reference it needs is absent; not a pass" ;;
    *)  echo "    FAILED: $f (exit $rc)"; exit 1 ;;
  esac
done

if [ "${1:-}" = "--full" ]; then
  say "L0 differentials (device, slow)"
  python -m tests.check_all
fi

say "ok"
