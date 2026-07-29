#!/usr/bin/env bash
# R2e-8 decisive gate: this is a consolidation/cold-resume unit, so the decisive check is
# BRAIN INTEGRITY — docs/STATE.md has the required headers, is compact (<=60 non-empty
# lines), all six brain files exist, and the orchestrator contract is present. If a cold
# resume from STATE.md alone would be ambiguous, this fails. Fast, host-only, no network.
set -euo pipefail
# report_back invokes this via a bash subprocess whose PATH has NEITHER uv nor python;
# use an explicit interpreter path (the proven R2e-6/7 pattern). test_context_files has
# only stdlib deps, so any pytest-equipped venv runs it instantly.
PY=".venv-train/Scripts/python.exe"   # Windows layout (this project's primary host)
[ -x "$PY" ] || PY=".venv-train/bin/python"   # POSIX fallback
"$PY" -m pytest -q tests/test_context_files.py
