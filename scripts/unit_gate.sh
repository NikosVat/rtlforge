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
#
# R3-3d ADDITION — the two new files must be COLLECTED, not merely "not failing". A file that fails
# at import, gets deselected by the marker, or skips every test reports the same green as one that
# ran, and R3-2x's steps F and G stayed unexercised for three units on exactly that kind of silence.
# Each file is therefore run ALONE first and must report `passed` with NO skipped and NO deselected
# tests. Counts are deliberately not hardcoded: the claim is "fully collected", not "still 41".
set -euo pipefail
# Windows Git Bash: docker needs a native path and MSYS must not rewrite '/w' (see prior gates).
WD="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "${WD}":/w -w /w rtlforge-verifier:r0 sh -c '
set -eu
for f in tests/test_r3_shard_abort_paths.py tests/test_r3_pool_growth_selection.py; do
  out="$(python -m pytest -q -m "not host_only" "$f" 2>&1 | tail -1)"
  echo "[gate] $f -> $out"
  case "$out" in
    *skipped*|*deselected*|*"no tests ran"*|*error*)
      echo "[gate] $f is NOT fully collected in the image — a skipped or deselected guard is an" \
           "UNEXERCISED guard (R3-2x steps F and G)." >&2; exit 5 ;;
  esac
  case "$out" in *passed*) ;; *) echo "[gate] $f did not report passed" >&2; exit 5 ;; esac
done
python -m pytest -q -m "not host_only"
'
