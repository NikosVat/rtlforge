#!/usr/bin/env bash
# Decisive gate for RTLForge R2b: pipe the fixture (fake) sampled completions through
# the FULL SFT build under the real offline R0 verifier, producing a clean train file.
# build_dataset keeps ONLY verifier-positive rows and raises on any contamination
# overlap != 0, so a zero exit + a non-empty train.smoke.jsonl IS the "overlap 0 +
# all rows verifier-positive" proof. report_back.py runs this and checks exit 0.
set -euo pipefail
# Git-Bash on Windows mangles the container-side -w path without this.
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
mkdir -p sft/data
docker run --rm --network none -v "$PWD":/work -w /work rtlforge-verifier:r0 \
  python -m sft.build_dataset \
    --in sft/fixtures/smoke_raw_completions.jsonl \
    --heldout eval/tasks/held_out.jsonl --public eval/tasks/public.jsonl \
    --out sft/data/train.smoke.jsonl \
    --manifest sft/data/train.smoke.manifest.json \
    --timeout 10
rows=$(grep -c . sft/data/train.smoke.jsonl || true)
test "${rows:-0}" -ge 1 || { echo "GATE FAIL: train.smoke.jsonl has no rows"; exit 1; }
echo "SMOKE OK — train.smoke.jsonl rows=$rows (verifier-positive, overlap 0)"
