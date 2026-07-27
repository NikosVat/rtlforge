#!/usr/bin/env bash
# R2e-2-pre decisive gate: grade a 2-problem fixture with the REAL R0 verifier,
# hermetically (no network), and assert per-split pass@1 == 0.5.
set -euo pipefail
# MSYS_NO_PATHCONV=1 stops git-bash on Windows from rewriting `-w /w` to `W:/`
# (exit 125). It's an unused no-op on Linux/macOS/WSL, so the command is identical everywhere.
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "$PWD":/w -w /w rtlforge-verifier:r0 pytest -q tests/test_grade_preds.py
