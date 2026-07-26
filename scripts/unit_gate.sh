#!/usr/bin/env bash
set -euo pipefail
VENV=.venv-train
PYBASE=""
for c in "py -3.12" "py -3.11" python3.12 python3.11 python; do
  if $c -c "import sys" >/dev/null 2>&1; then PYBASE="$c"; break; fi
done
[ -n "$PYBASE" ] || { echo "FLAG: no python interpreter found"; exit 1; }
[ -d "$VENV" ] || $PYBASE -m venv --system-site-packages "$VENV"
if [ -x "$VENV/bin/python" ]; then PY="$VENV/bin/python"; else PY="$VENV/Scripts/python.exe"; fi
"$PY" -m pip install -q --disable-pip-version-check -r sft/requirements-smoke.txt
"$PY" -m pytest tests/train/test_sft_smoke.py -q
