#!/usr/bin/env bash
# R2f-2b decisive gate: payload packaging + fail-fast preflight, the config-identity
# guarantee, and the frozen corpus-mix + verdict — all offline in the hermetic R0
# verifier image (--network none). Committing these before any R2f number exists is
# what makes the stop rule real AND makes a wrong-payload GPU run impossible.
#   test_r2f_payload.py                  manifest-pinned payload; preflight rejects
#                                        stale/missing/flipped/truncated/ambiguous
#   test_r2f_kernel_config_matches_r2e.py hyperparam block byte-identical to R2e
#   test_r2f_mix.py / test_r2f_verdict.py corpus mix + W1-W4 stop rule (frozen)
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w'.
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network none -v "${WD}:/w" -w /w \
    rtlforge-verifier:r0 \
    pytest -q tests/test_r2f_payload.py tests/test_r2f_kernel_config_matches_r2e.py \
              tests/test_r2f_mix.py tests/test_r2f_verdict.py
