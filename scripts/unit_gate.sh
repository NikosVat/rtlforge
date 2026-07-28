#!/usr/bin/env bash
# R2e-8 decisive gate: this is a consolidation/cold-resume unit, so the decisive check is
# BRAIN INTEGRITY — docs/STATE.md has the required headers, is compact (<=60 non-empty
# lines), all six brain files exist, and the orchestrator contract is present. If a cold
# resume from STATE.md alone would be ambiguous, this fails. Fast, host-only, no network.
set -euo pipefail
uv run --frozen pytest -q tests/test_context_files.py
