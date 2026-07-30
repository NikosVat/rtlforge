#!/usr/bin/env bash
# R3-1 decisive gate: HARNESS SOUNDNESS ONLY — the preference-pair machinery, the frozen R3
# stop rule, the sampling/eval decode separation, and the R3 payload packaging all behave, run
# offline in the hermetic R0 verifier image (--network none). It asserts NO scientific outcome
# (no R3 number exists yet — R3 candidate generation is a future human-run Kaggle job). What it
# proves:
#   test_r3_pairs.py              composite score + pairing rules + <=35% templated_seq cap +
#                                 no-signal drop + idempotent rebuild + hermetic-verify wiring
#   test_r3_verdict.py            the PRE-REGISTERED P1-P4 stop rule behaves as frozen
#   test_r3_decode_separation.py  candidate SAMPLING is a distinct named config; the eval decode
#                                 stays byte-identical to R1c and never reads the sampling config
#   test_r3_payload.py            the R3 pool rides the shared hash-pinned manifest (reused, not
#                                 forked); preflight accepts a good payload and fails a byte-flip
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w'.
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network none -v "${WD}:/w" -w /w \
    rtlforge-verifier:r0 \
    pytest -q tests/test_r3_pairs.py tests/test_r3_verdict.py \
              tests/test_r3_decode_separation.py tests/test_r3_payload.py
