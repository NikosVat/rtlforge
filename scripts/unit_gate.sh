#!/usr/bin/env bash
# R2f-1b decisive gate: re-verify a fixed 40-item sample of the programmatic
# sequential pool FROM SCRATCH inside the hermetic R0 verifier (iverilog/vvp/
# yosys), --network none, hard timeout — AND prove that re-verify is FALSIFIABLE:
#   test_pool_reverifies_offline           goldens re-verify 100% (120 real subprocs)
#   test_reverify_ignores_recorded_fields  poisoned tests_passed/latches/synth ignored
#   test_reverify_rejects_negative_controls broken RTL (empty/frozen-FSM/reset-flip) MUST fail
#   test_reverify_enforces_timeout         a non-terminating TB is killed, not hung/passed
# A gate that cannot fail is not a gate; these four together prove it can.
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w'.
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network none -v "${WD}:/w" -w /w \
    rtlforge-verifier:r0 \
    pytest -q tests/test_r2f_seqgen.py::test_pool_reverifies_offline \
              tests/test_r2f_seqgen.py::test_reverify_ignores_recorded_fields \
              tests/test_r2f_seqgen.py::test_reverify_rejects_negative_controls \
              tests/test_r2f_seqgen.py::test_reverify_enforces_timeout
