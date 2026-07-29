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

# Set the run mode in the kernel the operator will push (kernel also honors $SMOKE env).
SMOKE="${SMOKE:-0}"
[ "$SMOKE" = "1" ] && FLAG=True || FLAG=False
sed -i.bak -E "s/^SMOKE = (True|False).*# SMOKE_FLAG_LINE/SMOKE = ${FLAG}   # SMOKE_FLAG_LINE/" "$KDIR/kernel_r2f.py"
grep -n "SMOKE_FLAG_LINE" "$KDIR/kernel_r2f.py"   # prints exactly what will run — read this

if [ "${PUSH:-0}" = "1" ] && [ -f "${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}/kaggle.json" ]; then
  echo "PUSH=1 and kaggle creds found — pushing dataset version + kernel"
  ( cd "$OUT"  && kaggle datasets version -m "R2f payload (manifest-pinned)" -d --dir-mode tar )
  ( cd "$KDIR" && kaggle kernels push )
else
  echo "No push (set PUSH=1 with ~/.kaggle/kaggle.json to enable). Manual commands:"
  echo "  (cd $OUT  && kaggle datasets version -m 'R2f payload (manifest-pinned)' -d)   # first time: kaggle datasets create -p ."
  echo "  (cd $KDIR && kaggle kernels push)"
fi
