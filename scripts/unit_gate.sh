#!/usr/bin/env bash
# R2e-3 decisive gate: run the R2e-3 diagnosis on the public split inside the
# hermetic R0 verifier (no network) and require exit 0. This exercises the
# independent ladder recompute + the tests_passed<=simulates<=compiles assertion
# and the synthesizes>compiles definitional explanation against the real preds.
set -euo pipefail
# MSYS_NO_PATHCONV=1 stops git-bash on Windows from rewriting `-w /w` to `W:/`
# (exit 125). Unused no-op on Linux/macOS/WSL, so the command is identical everywhere.
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "$PWD":/w -w /w rtlforge-verifier:r0 \
  python sft/diagnose_preds.py --preds sft/runs/r2e_7b/preds.jsonl --split public
