#!/usr/bin/env bash
# R2e-5 decisive gate: run the train-config audit (host, offline) and require exit 0.
# It re-runs the masking spot-check (prompt masked to -100, loss = completion-only) and
# rebuilds train_config_audit.txt. Needs the .venv-train interpreter (transformers +
# the offline-cached Qwen tokenizer); no docker, no network.
set -euo pipefail
PY=".venv-train/Scripts/python.exe"   # Windows layout (this project's primary host)
[ -x "$PY" ] || PY=".venv-train/bin/python"   # POSIX fallback
"$PY" sft/audit_train_config.py
