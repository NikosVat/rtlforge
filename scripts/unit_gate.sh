#!/usr/bin/env bash
# Decisive gate for RTLForge R2c: grade EVERY authored train reference against its
# own testbench through the real offline R0 verifier. Green == every reference is
# verifier-positive (compiles+simulates+tests_passed+synthesizes, no inferred latch).
# report_back.py runs this and checks exit 0.
set -euo pipefail
# Git-Bash on Windows mangles the container-side -w path without this.
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
docker run --rm --network none -v "$PWD":/work -w /work rtlforge-verifier:r0 \
  python -m pytest tests/test_train_corpus_references.py -q
