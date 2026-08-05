#!/usr/bin/env bash
# R3-2s decisive gate: the WHOLE suite, offline, in the hermetic R0 verifier image.
#
# NO PATH-LEVEL SKIP LIST. R3-2r's gate carried --ignore/--deselect flags, so the set of things the
# gate did not run lived in THIS FILE and could be widened silently to turn a red gate green. It is
# now one MARKER. Five sites carry host_only (a module-level pytestmark where the module fails at
# COLLECTION and a per-test marker would never be read), each naming the import the minimal R0 image
# lacks — pydantic_settings, yaml via sft/train_qlora, ruff. All are GREEN on the host. What the gate
# skips is therefore enumerable from the repo, not from a chat message:
#     grep -rn "host_only" tests/
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w' (see prior gates).
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "${WD}":/w -w /w rtlforge-verifier:r0 \
  python -m pytest -q -m "not host_only"
