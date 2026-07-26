#!/usr/bin/env bash
# Decisive gate for RTLForge R2d: independently RE-VERIFY every kept SFT corpus row
# (sft/data/train.jsonl) against its task testbench through the real offline R0
# verifier. Green == every kept row is verifier-positive (full ladder, no latch).
set -euo pipefail
# Git-Bash on Windows mangles the container-side -w path without this.
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
docker run --rm --network=none -v "$PWD":/w -w /w rtlforge-verifier:r0 \
  pytest -q tests/test_sft_corpus_references.py
