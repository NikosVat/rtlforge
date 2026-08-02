#!/usr/bin/env bash
# R3-2o decisive gate: the P1 pre-registration amendment (D59) is sound OFFLINE, and it is still
# PRE-registration.
#   1. tests/test_r3_p1_protocol.py — the FROZEN selector on both labels + the protocol object it
#      returns, thresholds UNCHANGED in both branches, D59 text, Protocol (b) reduction rules,
#      the screen comparator on synthetic fixtures, and the immutable shas.
#   2. r3_p1_protocol.py --check — re-derives the selector table, asserts D59 consistency and every
#      immutable sha (R1c gens, staged 352, grade_base_4bit), and FAILS if any R3 arm output exists
#      (which would make the amendment post-hoc). No GPU, no re-grade, no writes.
# Both run in the hermetic R0 verifier image (--network=none), which carries no scipy/numpy.
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w' (see prior gates).
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "${WD}":/w -w /w rtlforge-verifier:r0 python -m pytest tests/test_r3_p1_protocol.py -q
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "${WD}":/w -w /w rtlforge-verifier:r0 python sft/eval/r3_p1_protocol.py --check
