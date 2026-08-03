#!/usr/bin/env bash
# R3-2q-b decisive gate: the screen INGEST, its AUDIT, and the PUSH WIRING are sound OFFLINE.
#   tests/test_r3_screen_ingest.py — the R3-2p 30: verify_screen's hard fails, identity, the
#     byte-identical-but-different-grade cross-check, the frozen selector.
#   tests/test_r3_screen_audit.py  — the R3-2q-a audit + the R3-2q-b kernel repairs: the copy /
#     subset / grade / provenance verdicts, the consumer boundary, the mode banner as first stdout
#     line, screen-path statement ORDER (provenance + _dump_pip_freeze before the return), and
#     _run_leg refusing to write the frozen baseline artifact on a screen run.
#   tests/test_push_guard.py       — the push guards: readback, sentinel, and R3-2q-b's marker
#     count + readback assertions (a lost or duplicated marker hard-fails with no upload).
# PATH NOTE: the unit spec names tests/test_push_guards.py; the file is tests/test_push_guard.py
# (singular). Corrected here — a gate that cannot find its tests is not a gate.
# Runs in the hermetic R0 verifier image (--network=none), which carries no torch/scipy/numpy.
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w' (see prior gates).
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "${WD}":/w -w /w rtlforge-verifier:r0 \
  python -m pytest tests/test_r3_screen_ingest.py tests/test_r3_screen_audit.py \
  tests/test_push_guard.py -q
