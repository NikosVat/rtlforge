#!/usr/bin/env bash
set -euo pipefail
[ -d .venv-train ] || python -m venv --system-site-packages .venv-train
.venv-train/bin/pip install -q -r sft/requirements-train.txt
.venv-train/bin/python -m pytest tests/test_sft_smoke.py -q
