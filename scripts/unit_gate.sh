#!/usr/bin/env bash
# R2e-6 decisive gate: run the CPU logic-smoke SFT suite (quant off, 0.5B, 2 steps) and
# require exit 0. Beyond the existing format/parity/masking/adapter checks it now gates
# the loss-logging: test_train_log_jsonl_captured asserts train_log.jsonl is written with
# a finite-loss row, so the R2e-5 observability blind spot can't silently return.
# Needs the .venv-train interpreter (torch/trl/peft/transformers); no docker, no network.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=".venv-train/Scripts/python.exe"   # Windows layout (this project's primary host)
[ -x "$PY" ] || PY=".venv-train/bin/python"   # POSIX fallback
"$PY" -m pytest -q tests/train/test_sft_smoke.py
