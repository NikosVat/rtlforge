#!/usr/bin/env bash
# Decisive gate for RTLForge R1c: hermetic offline regrade + rank + select.
# report_back.py runs this and verifies it exits 0.
set -euo pipefail
# Git-Bash on Windows mangles the container-side -w path without this.
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
docker run --rm --network none -v "$PWD":/work -w /work rtlforge-verifier:r0 \
  bash -c "python -m bake.grade --all bake/runs && python -m bake.leaderboard bake/runs && python -m bake.select bake/runs"
