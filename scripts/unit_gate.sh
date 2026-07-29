#!/usr/bin/env bash
# R2f-2 decisive gate: the R2f corpus mix + the PRE-REGISTERED verdict, run offline
# in the hermetic R0 verifier image (--network none). Committing the win/lose code
# before any R2f number exists is what makes the stop rule real.
#   test_r2f_mix.py      merged schema/counts, probe holdout never trained, zero exact
#                        eval duplicates, byte-exact idempotent rebuild
#   test_r2f_verdict.py  W1-W4 isolated on synthetic fixtures (clean win / no-localize
#                        FAIL / tie / regression / held-drop 1 pass & 3 fail)
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w'.
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network none -v "${WD}:/w" -w /w \
    rtlforge-verifier:r0 \
    pytest -q tests/test_r2f_mix.py tests/test_r2f_verdict.py
