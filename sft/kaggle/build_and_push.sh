#!/usr/bin/env bash
# Assemble (and optionally push) the R2f Kaggle dataset dir. The payload is built
# STRICTLY from sft/kaggle/payload_manifest.json (the one declaration of what ships) —
# every file is hash-verified against the repo, so the R2e bug (train_r2f.jsonl left
# out of the payload) is now a hard build failure, not a 60s-into-pip surprise.
#
#   bash sft/kaggle/build_and_push.sh --dry-run --out /tmp/r2f_payload   # assemble only
#   bash sft/kaggle/build_and_push.sh                                    # -> sft/kaggle/dataset
#   SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh                     # smoke line + push
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
KDIR="$ROOT/sft/kaggle"
OUT="$KDIR/dataset"
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

# Manifest-driven assembly + hash verification (fails hard on missing/drifted file).
python "$KDIR/payload.py" build --out "$OUT"

if [ "$DRY" = "1" ]; then
  echo "dry-run: payload assembled at $OUT (no kernel edit, no push)"
  exit 0
fi

# --- STAGE the kernel that will actually be pushed (R3-2f) ----------------------------------
# The pushed kernel is kernel-metadata.json's code_file — NOT always kernel_r2f.py, which is what
# the old in-place `sed -i` rewrote (so the R3-2d SMOKE push silently shipped SMOKE=False and left
# kernel_r2f.py dirty in git). Editing the repo copy is now forbidden anyway: kernel_r2f.py and
# kernel_r3.py are PAYLOAD files with frozen sha256s, so mutating them makes the next build fail
# on hash drift. So: copy to $STAGE, rewrite THERE, push from THERE. Repo files stay pristine.
CODE_FILE="$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['code_file'])" "$KDIR/kernel-metadata.json")"
[ -f "$KDIR/$CODE_FILE" ] || { echo "kernel-metadata.json code_file=$CODE_FILE not found in $KDIR" >&2; exit 2; }
STAGE="$KDIR/.push"
rm -rf "$STAGE"; mkdir -p "$STAGE"
cp "$KDIR/kernel-metadata.json" "$STAGE/"
cp "$KDIR/$CODE_FILE" "$STAGE/$CODE_FILE"

SMOKE="${SMOKE:-0}"
[ "$SMOKE" = "1" ] && FLAG=True || FLAG=False
sed -i -E "s/^SMOKE = (True|False).*# SMOKE_FLAG_LINE/SMOKE = ${FLAG}   # SMOKE_FLAG_LINE/" "$STAGE/$CODE_FILE"
# Pin the payload this kernel was built against: _preflight aborts when a DIFFERENT dataset
# version is attached ("new dataset version, stale kernel" — the pairing that cost the R2f run).
MAN_SHA="$(python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$OUT/payload_manifest.json")"
sed -i -E "s|^PINNED_MANIFEST_SHA = \".*\".*# PINNED_MANIFEST_SHA_LINE|PINNED_MANIFEST_SHA = \"${MAN_SHA}\"   # PINNED_MANIFEST_SHA_LINE|" "$STAGE/$CODE_FILE"
echo "staged $CODE_FILE -> $STAGE"
grep -n "SMOKE_FLAG_LINE\|PINNED_MANIFEST_SHA_LINE" "$STAGE/$CODE_FILE"   # what will run — read this
grep -q "^PINNED_MANIFEST_SHA = \"${MAN_SHA}\"" "$STAGE/$CODE_FILE" \
  || { echo "FAILED to pin the manifest sha in $CODE_FILE (missing PINNED_MANIFEST_SHA_LINE?)" >&2; exit 3; }

if [ "${PUSH:-0}" = "1" ] && [ -f "${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}/kaggle.json" ]; then
  echo "PUSH=1 and kaggle creds found — pushing dataset version + kernel"
  ( cd "$OUT"   && kaggle datasets version -m "R2f payload (manifest-pinned)" -d --dir-mode tar )
  ( cd "$STAGE" && kaggle kernels push )
else
  echo "No push (set PUSH=1 with ~/.kaggle/kaggle.json to enable). Manual commands:"
  echo "  (cd $OUT   && kaggle datasets version -m 'R2f payload (manifest-pinned)' -d)   # first time: kaggle datasets create -p ."
  echo "  (cd $STAGE && kaggle kernels push)"
fi
