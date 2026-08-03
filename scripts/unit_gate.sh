#!/usr/bin/env bash
# R3-2q-a decisive gate: the determinism-screen INGEST and its AUDIT are sound OFFLINE.
#   tests/test_r3_screen_ingest.py  — the R3-2p 30: verify_screen's hard fails, the identity
#     computation, the byte-identical-but-different-grade cross-check, the frozen selector.
#   tests/test_r3_screen_audit.py   — the R3-2q-a audit: COPY_SUSPECTED / SCHEMA_INSUFFICIENT /
#     INDEPENDENT verdicts, the subset hard fail, MISSING_PROVENANCE with nothing auto-created,
#     the consumer boundary that refuses an uncertified protocol_selected.json, the hardened
#     kernel's 11 provenance keys + 3 row stamps, the dtype migration, byte-idempotence.
# PATH NOTE: the unit spec names sft/tests/; this repo's suite lives in tests/ (there is no
# sft/tests/ directory), so the gate points at the files that exist — a gate that cannot run is
# not a gate.
# Runs in the hermetic R0 verifier image (--network=none), which carries no torch/scipy/numpy.
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w' (see prior gates).
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "${WD}":/w -w /w rtlforge-verifier:r0 \
  python -m pytest tests/test_r3_screen_ingest.py tests/test_r3_screen_audit.py -q
