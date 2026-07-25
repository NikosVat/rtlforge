"""Append-only experiment logger with best-effort offline W&B."""

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from common.paths import EXPERIMENTS_DIR


def config_hash(config: dict) -> str:
    """Stable SHA-256 of a config dict (key-order independent)."""
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class ExperimentLogger:
    """Logs runs as one JSON line per call to experiments/<name>.jsonl."""

    def __init__(self, log_dir=EXPERIMENTS_DIR, project_name="grounded-hw-llm", use_wandb=True):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.project_name = project_name
        self.use_wandb = use_wandb

    def log_run(self, name: str, config: dict, metrics: dict) -> dict:
        record = {
            "run_id": uuid.uuid4().hex,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "name": name,
            "config_hash": config_hash(config),
            "config": config,
            "metrics": metrics,
        }
        path = self.log_dir / f"{name}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        self._log_wandb(name, config, metrics)
        return record

    def _log_wandb(self, name: str, config: dict, metrics: dict) -> None:
        if not self.use_wandb:
            return
        if not os.environ.get("WANDB_API_KEY"):
            os.environ.setdefault("WANDB_MODE", "offline")
        os.environ.setdefault("WANDB_SILENT", "true")
        try:
            import wandb

            run = wandb.init(
                project=self.project_name,
                name=name,
                config=config,
                mode=os.environ.get("WANDB_MODE", "offline"),
                reinit=True,
            )
            run.log(metrics)
            run.finish()
        except Exception:
            # W&B is best-effort; the JSONL file is the source of truth.
            pass
