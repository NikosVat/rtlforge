#!/usr/bin/env bash
# R3-2p decisive gate: the determinism-screen INGEST is sound OFFLINE.
#   1. tests/test_r3_screen_ingest.py — verify_screen's hard fails (load config, split membership,
#      row count, decode), the identity computation, the byte-identical-but-different-grade
#      cross-check, the frozen selector wired to both branches, and the immutable shas.
#   2. r3_screen_ingest.py --check — re-derives identity + parity + selector from artifacts (no GPU,
#      no re-grade, no writes); reports PENDING while the screen has not been copied back.
# Both run in the hermetic R0 verifier image (--network=none), which carries no scipy/numpy.
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w' (see prior gates).
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "${WD}":/w -w /w rtlforge-verifier:r0 python -m pytest tests/test_r3_screen_ingest.py -q
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "${WD}":/w -w /w rtlforge-verifier:r0 python sft/eval/r3_screen_ingest.py --check
