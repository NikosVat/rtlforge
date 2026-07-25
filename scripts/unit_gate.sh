#!/usr/bin/env bash
# Decisive gate for RTLForge R1b: hermetic offline eval + bake grading suite.
# report_back.py runs this and verifies it exits 0.
set -euo pipefail
# Git-Bash on Windows mangles the container-side -w path without this.
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
docker run --rm --network none -v "$PWD":/work -w /work \
  rtlforge-verifier:r0 pytest -q tests/eval/ tests/bake/
