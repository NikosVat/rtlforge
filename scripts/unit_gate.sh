#!/usr/bin/env bash
# R2e-4 decisive gate: run the corpus audit inside the hermetic R0 verifier
# (no network) and require exit 0. This re-grades all 501 training completions
# (label integrity) and rebuilds the category/comb-seq/baseline-delta report.
# Idempotent: grades are cached by sha256(rtl+testbench), so re-runs are cheap.
set -euo pipefail
# MSYS_NO_PATHCONV=1 stops git-bash on Windows from rewriting `-w /w` to `W:/`
# (exit 125). Unused no-op on Linux/macOS/WSL, so the command is identical everywhere.
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "$PWD":/w -w /w rtlforge-verifier:r0 \
  python sft/audit_corpus.py
