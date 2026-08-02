#!/usr/bin/env bash
# R3-2m decisive gate: the leg-compare unit is sound OFFLINE.
#   1. tests/test_r3_leg_compare.py — wilson/mcnemar vs hand values, classify() all three labels,
#      staging refusals + idempotency, verify_ingest hard-fails, grader --leg default unchanged.
#   2. r3_leg_compare.py --check — re-derives verdict + ALL ingest-integrity asserts + the leg-A
#      control (46/155, 6/12, 8/30) from the existing artifacts, no re-grading. Fast + idempotent.
# Both run in the hermetic R0 verifier image (--network=none), which carries no scipy/numpy.
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w' (see prior gates).
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "${WD}":/w -w /w rtlforge-verifier:r0 python -m pytest tests/test_r3_leg_compare.py -q
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "${WD}":/w -w /w rtlforge-verifier:r0 python sft/eval/r3_leg_compare.py --check
