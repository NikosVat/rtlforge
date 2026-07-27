#!/usr/bin/env bash
# R2e-2-pre decisive gate: grade a 2-problem fixture with the REAL R0 verifier,
# hermetically (no network), and assert per-split pass@1 == 0.5.
set -euo pipefail
docker run --rm --network=none -v "$PWD":/w -w /w rtlforge-verifier:r0 pytest -q tests/test_grade_preds.py
