#!/usr/bin/env bash
# Decisive gate for RTLForge R2a: run the FULL SFT pipeline on fixtures through the
# real offline R0 verifier and diff train.jsonl + manifest.json against the goldens.
# Nonzero exit on any mismatch or nonzero contamination overlap. report_back.py runs
# this and verifies it exits 0.
set -euo pipefail
# Git-Bash on Windows mangles the container-side -w path without this.
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
docker run --rm --network none -v "$PWD":/work -w /work rtlforge-verifier:r0 \
  python -m sft.build_dataset --selfcheck \
    --heldout eval/tasks/held_out.jsonl --public eval/tasks/public.jsonl \
    --timeout 10
