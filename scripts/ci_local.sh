#!/usr/bin/env bash
# The checks a pushed commit must pass, runnable on this machine.
#
# There is no CI here: every GitHub Actions run on this account ends as
# `startup_failure` with zero jobs, so "green upstream" is not a signal. This
# script is the signal, and it is ordered cheapest-first so a typo fails in
# two seconds rather than after the GPU tier.
#
#   ./scripts/ci_local.sh          # lint + unit + contracts + artifact (~2 min)
#   ./scripts/ci_local.sh --full   # also every L0 differential (~15 min)
#
set -euo pipefail
cd "$(dirname "$0")/.."

# Which interpreter. `python` on PATH is 3.9 on the dev box and this package
# needs 3.11, so the gate ran under an interpreter the code does not support
# and reported failures the code does not have -- the first was a bare
# `python -m tests.quick` dying on a `traceback` call the test runner made
# with a signature 3.9 does not have. Preferring the checkout's own
# environment removes the guess; `$PYTHON` still overrides it, and the version
# is stated here rather than discovered halfway through the GPU tier.
PY=${PYTHON:-}
if [ -z "$PY" ]; then
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
fi
"$PY" - <<'PYCHECK'
import sys
if sys.version_info < (3, 11):
    raise SystemExit(
        f"this gate needs Python >= 3.11; {sys.executable} is "
        f"{sys.version.split()[0]}. Set PYTHON to the checkout's "
        f".venv/bin/python")
PYCHECK

say() { printf '\n=== %s\n' "$*"; }

say "dataset manifest"
# 只校验清单本身的形状，不要求本机有数据。放在 ruff 之前：它比 lint 还便宜。
"$PY" tools/data_check.py --lint

say "ruff"
if command -v uvx >/dev/null 2>&1; then
  uvx ruff@0.17.6 check src tests tools
else
  "$PY" -m ruff check src tests tools
fi

say "unit tests (no device)"
"$PY" -m tests.quick

say "skill page vs registry"
# The shipped skill is rendered from the registry; a stale page would teach an
# agent a contract the code no longer has. This is the same fact in two places
# by construction, so the check is what makes them unable to disagree.
"$PY" -m statools skill --check

say "contracts (device)"
# Every registered entry point has one; a hard-coded list of three let the
# other eleven drop out of the contract tier without anyone noticing. A file
# that is missing is now a failure, not a silent `continue`.
skipped=0
for f in tests/check_*_api.py; do
  [ -f "$f" ] || { echo "  no contract checks found" >&2; exit 1; }
  printf '  %s\n' "$f"
  rc=0
  "$PY" "$f" >/dev/null || rc=$?
  case "$rc" in
    0)  ;;
    77) skipped=$((skipped + 1))
        echo "    skipped -- a reference it needs is absent; not a pass" ;;
    *)  echo "    FAILED: $f (exit $rc)"; exit 1 ;;
  esac
done

say "artifact (installed outside the checkout)"
# See docs/release.md. A release is accepted on the installed artifact, not on the source
# tree. The stale wheel sat in dist/ from 2026-11-13 until 2026-12-12 because
# nothing ever installed one -- every stage above was green while the only
# publishable candidate was missing 179 modules. Nothing is written into the
# repository: the candidate goes to a temporary directory, which is also what
# keeps `twine upload dist/*` from ever being the command somebody types.
if ! command -v uv >/dev/null 2>&1; then
  echo "  uv is not on PATH; the artifact gate cannot run" >&2
  exit 1
fi
ART_DIR=$(mktemp -d /tmp/statools-release-XXXXXX)
SMOKE_DIR=$(mktemp -d /tmp/statools-smoke-XXXXXX)
trap 'rm -rf "$ART_DIR" "$SMOKE_DIR"' EXIT
uv build --no-sources --out-dir "$ART_DIR" >/dev/null
# Local Git excludes are not necessarily honored by the build backend.
if [ -e .git ]; then
  "$PY" - "$ART_DIR"/statools-*.tar.gz <<'SDIST'
import os
import subprocess
import sys
import tarfile

tracked = set(os.fsdecode(subprocess.check_output(["git", "ls-files", "-z"])).split("\0"))
with tarfile.open(sys.argv[1]) as archive:
    files = {m.name.partition("/")[2] for m in archive if not m.isdir()}
extra = files - tracked - {"PKG-INFO"}
if extra:
    raise SystemExit(f"untracked files in sdist: {sorted(extra)}")
SDIST
fi
uvx twine check "$ART_DIR"/* >/dev/null
for ART in "$ART_DIR"/statools-*.whl "$ART_DIR"/statools-*.tar.gz; do
  rm -rf "$SMOKE_DIR"
  uv venv "$SMOKE_DIR" --python "$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')" -q
  uv pip install -q --python "$SMOKE_DIR/bin/python" "$ART"
  # cd /tmp so a source checkout cannot stand in for the installed package.
  (
    cd /tmp
    "$SMOKE_DIR/bin/python" -c '
import sys, statools
assert "wgpu" not in sys.modules, "import statools pulled wgpu in"
assert "torch" not in sys.modules, "import statools pulled torch in"
'
    "$SMOKE_DIR/bin/python" -m statools schema >/dev/null
    "$SMOKE_DIR/bin/python" -m statools skill --check >/dev/null
    # Structured whether or not this box has an adapter; a traceback is the
    # failure, not the absence of a GPU.
    "$SMOKE_DIR/bin/python" -m statools doctor > "$SMOKE_DIR/doctor.json" || true
    "$SMOKE_DIR/bin/python" -c 'import json,sys; json.load(open(sys.argv[1]))' \
      "$SMOKE_DIR/doctor.json"
  )
  printf '  ok  %s\n' "$(basename "$ART")"
done

if [ "${1:-}" = "--full" ]; then
  say "L0 differentials (device, slow)"
  # --strict is the release gate: a SKIP there is a hole in the evidence, and
  # without it the full run printed ok while checks had not compared anything.
  "$PY" -m tests.check_all --strict
fi

if [ "$skipped" -gt 0 ]; then
  say "ok -- $skipped contract check(s) skipped; this is not a release pass"
else
  say "ok"
fi
