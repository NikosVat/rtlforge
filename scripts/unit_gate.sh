#!/usr/bin/env bash
# R3-2n decisive gate: the drift-forensics unit is sound OFFLINE.
#   1. tests/test_r3_drift_forensics.py — classify() all 5 labels + BRANCH F, identity/offset on
#      crafted pairs, flip cross-tab quadrants, P0 sha-immutability (stubbed), referents untouched.
#   2. r3_drift_forensics.py --check — re-derives P1/P2/verdict + asserts every immutable sha
#      (R1c preds, staged 352, grade_base_4bit) from existing artifacts, no re-grade. Idempotent.
# Both run in the hermetic R0 verifier image (--network=none), which carries no scipy/numpy.
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w' (see prior gates).
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "${WD}":/w -w /w rtlforge-verifier:r0 python -m pytest tests/test_r3_drift_forensics.py -q
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "${WD}":/w -w /w rtlforge-verifier:r0 python sft/eval/r3_drift_forensics.py --check
