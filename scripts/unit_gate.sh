#!/usr/bin/env bash
# R2-CLOSE decisive gate: the HARNESS is sound and the numbers are REPRODUCIBLE — offline in
# the hermetic R0 verifier image (--network none). It deliberately does NOT assert any
# particular scientific outcome: R2 closed as a confirmed NEGATIVE result (W4 catastrophic-
# forgetting fail), and a legitimate negative must not turn the brain red. What the gate proves:
#   test_r2f_stats.py             McNemar exact matches hand-computed b/c; bootstrap is seed-
#                                 reproducible; headline discordant counts (13/10, both_fail 10/0) locked
#   test_r2f_verdict.py           the frozen W1-W4 stop rule behaves as pre-registered
#   test_r2f_grade_reproducible.py re-grades a fixed 25-problem subset twice, byte-identical
#   test_r2f_masking.py           supervised span covers the completion, per corpus; no record
#                                 fully masked (the run is not void)
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w'.
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network none -v "${WD}:/w" -w /w \
    rtlforge-verifier:r0 \
    pytest -q tests/test_r2f_stats.py tests/test_r2f_verdict.py \
              tests/test_r2f_grade_reproducible.py tests/test_r2f_masking.py
