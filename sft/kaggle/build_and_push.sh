#!/usr/bin/env bash
# Assemble (and optionally push) the Kaggle dataset dir for the R2e SFT run.
# Default run does NO network side effects: it only assembles + validates and
# prints the manual push commands. Set PUSH=1 (with kaggle creds present) to push.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
KDIR="$ROOT/sft/kaggle"
DST="$KDIR/dataset"

rm -rf "$DST"
mkdir -p "$DST/bake" "$DST/sft/configs"

# Data the kernel reads at runtime (packaged as flat *.jsonl at the dataset root).
cp "$ROOT/sft/data/train.jsonl"      "$DST/train.jsonl"
cp "$ROOT/eval/tasks/held_out.jsonl" "$DST/held_out.jsonl"
cp "$ROOT/eval/tasks/public.jsonl"   "$DST/public.jsonl"

# Runtime code: the R1 prompt/parser (parity) + the SFT core + configs.
cp "$ROOT/bake/__init__.py"          "$DST/bake/__init__.py"
cp "$ROOT/bake/prompts.py"           "$DST/bake/prompts.py"
cp "$ROOT/sft/__init__.py"           "$DST/sft/__init__.py"
cp "$ROOT/sft/preds_schema.py"       "$DST/sft/preds_schema.py"
cp "$ROOT/sft/train_qlora.py"        "$DST/sft/train_qlora.py"
cp "$ROOT/sft/configs/"*.yaml        "$DST/sft/configs/"
cp "$ROOT/sft/requirements-train.txt" "$DST/requirements-train.txt"

# The exact resolved stack, if the smoke gate has produced it yet; otherwise the
# kernel falls back to the floors in requirements-train.txt.
if [ -f "$ROOT/sft/requirements-train.lock.txt" ]; then
  cp "$ROOT/sft/requirements-train.lock.txt" "$DST/requirements-train.lock.txt"
else
  echo "WARN: sft/requirements-train.lock.txt missing (run the smoke gate to produce it); kernel will use floors."
fi

# Kaggle needs the dataset metadata inside the dir it uploads.
cp "$KDIR/dataset-metadata.json" "$DST/dataset-metadata.json"

# Validate: metadata parses and every required artifact is present.
# Use relative paths (cd first) so Windows-native python isn't handed a /c/ path.
( cd "$KDIR" && python -c "import json; json.load(open('kernel-metadata.json'))" )
( cd "$DST"  && python -c "import json; json.load(open('dataset-metadata.json'))" )
for f in train.jsonl held_out.jsonl public.jsonl bake/prompts.py sft/preds_schema.py \
         sft/train_qlora.py sft/configs/qlora_t4.yaml requirements-train.txt dataset-metadata.json; do
  [ -e "$DST/$f" ] || { echo "MISSING: $DST/$f"; exit 1; }
done
echo "assembled + validated dataset dir -> $DST"

SMOKE="${SMOKE:-0}"
[ "$SMOKE" = "1" ] && FLAG=True || FLAG=False
sed -i.bak -E "s/^SMOKE = (True|False).*# SMOKE_FLAG_LINE/SMOKE = ${FLAG}   # SMOKE_FLAG_LINE/" "sft/kaggle/kernel.py"
grep -n "SMOKE_FLAG_LINE" "sft/kaggle/kernel.py"   # prints exactly what will run — read this

if [ "${PUSH:-0}" = "1" ] && [ -f "${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}/kaggle.json" ]; then
  echo "PUSH=1 and kaggle creds found — pushing dataset version + kernel"
  ( cd "$DST" && kaggle datasets version -m "R2e SFT corpus + runtime" -d --dir-mode tar )
  ( cd "$KDIR" && kaggle kernels push )
else
  echo "No push (set PUSH=1 with ~/.kaggle/kaggle.json to enable). Manual commands:"
  echo "  (cd $DST && kaggle datasets version -m 'R2e SFT corpus + runtime' -d)   # first time: kaggle datasets create -p ."
  echo "  (cd $KDIR && kaggle kernels push)"
fi
