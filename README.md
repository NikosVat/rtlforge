# grounded-hw-llm

Reproducible monorepo scaffold (Phase 0) for two subprojects added later: `rtlforge/` and
`specguard/`. Local env stays lightweight — no torch/transformers here; model training runs on
Kaggle. This phase is scaffolding + reproducibility plumbing only (no ML yet).

## Layout

- `common/` — config (`config.py`), path anchors (`paths.py`), seeding (`seed.py`),
  experiment logger (`experiment_logger.py`).
- `eval_harness/` — `run_eval` + `pass_at_k` skeleton.
- `configs/default.yaml` — `seed`, `project_name`, `log_dir`.
- `rtlforge/`, `specguard/` — placeholder packages.
- `experiments/` — per-run JSONL logs (gitignored).
- `docker/Dockerfile` — python:3.11-slim + uv dev image.

## Setup (Windows / PowerShell)

Install [uv](https://docs.astral.sh/uv/), then from the repo root:

```powershell
uv sync            # creates .venv and installs pinned deps from uv.lock
copy .env.example .env   # optional: add WANDB_API_KEY / HF_TOKEN
```

## Run

```powershell
uv run pytest -q   # tests (primary, cross-platform)
uv run ruff check .  # lint
```

W&B defaults to offline (`WANDB_MODE=offline`) when no `WANDB_API_KEY` is set; it is never
required for tests to pass. Secrets live only in `.env` (gitignored).

## Docker

```powershell
docker build -f docker/Dockerfile -t grounded-hw-llm-dev .
```

The image runs `uv run pytest -q` at build time as a smoke check.
