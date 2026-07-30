#!/usr/bin/env bash
# R2f-3 decisive gate: the HARNESS is sound and the grade is REPRODUCIBLE — offline in
# the hermetic R0 verifier image (--network none). It deliberately does NOT assert the
# verdict is PASS: R2f closed as a confirmed NEGATIVE result (W4 catastrophic-forgetting
# fail), and a legitimate negative must not turn the brain red. What the gate proves:
#   test_r2f_masking.py            supervised span covers the completion, per corpus;
#                                  no record fully masked (the run is not void)
#   test_r2f_preds_integrity.py    preds counts/probe-ids/decode-config are correct
#   test_r2f_verdict.py            the frozen W1-W4 stop rule behaves as pre-registered
#   test_r2f_grade_reproducible.py re-grades a fixed 25-problem subset twice, byte-identical
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w'.
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network none -v "${WD}:/w" -w /w \
    rtlforge-verifier:r0 \
    pytest -q tests/test_r2f_masking.py tests/test_r2f_preds_integrity.py \
              tests/test_r2f_verdict.py tests/test_r2f_grade_reproducible.py
