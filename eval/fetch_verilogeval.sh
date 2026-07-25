#!/usr/bin/env bash
# One-time NETWORK step: vendor VerilogEval at a PINNED commit.
# After this runs once and public.jsonl is committed, all grading is offline.
#
#   bash eval/fetch_verilogeval.sh && python -m eval.normalize
set -euo pipefail

REPO="https://github.com/NVlabs/verilog-eval.git"
SHA="c498220d0a52248f8e3fdffe279075215bde2da6"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/data/verilog-eval"

mkdir -p "$ROOT/data"
if [ -d "$DEST/.git" ]; then
  git -C "$DEST" fetch --quiet origin
else
  git clone --quiet "$REPO" "$DEST"
fi
git -C "$DEST" -c advice.detachedHead=false checkout --quiet "$SHA"

# Preserve the upstream LICENSE next to our normalized set.
mkdir -p "$ROOT/eval/tasks"
cp "$DEST/LICENSE" "$ROOT/eval/tasks/UPSTREAM_LICENSE"

echo "Vendored $REPO @ $SHA -> $DEST"
echo "Now run: python -m eval.normalize"
