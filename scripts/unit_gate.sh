#!/usr/bin/env bash
# R2f-1 decisive gate: re-verify a fixed 40-item sample of the programmatic
# sequential pool FROM SCRATCH inside the hermetic R0 verifier (iverilog/vvp/
# yosys), --network none, hard timeout. If any pooled golden fails to re-verify,
# the corpus is not verifier-clean and this fails. This is the one check that
# proves the admission invariant end-to-end.
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w'.
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network none -v "${WD}:/w" -w /w \
    rtlforge-verifier:r0 \
    pytest -q tests/test_r2f_seqgen.py::test_pool_reverifies_offline
