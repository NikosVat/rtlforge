import json

from common.experiment_logger import ExperimentLogger, config_hash


def test_log_run_writes_jsonl(tmp_path, monkeypatch):
    # No W&B key: logger must run offline without crashing.
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    logger = ExperimentLogger(log_dir=tmp_path)

    config = {"lr": 0.1, "seed": 1337}
    metrics = {"acc": 0.9}
    record = logger.log_run("toy", config, metrics)

    path = tmp_path / "toy.jsonl"
    assert path.exists()
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1

    row = json.loads(lines[0])
    for key in ("run_id", "timestamp_utc", "name", "config_hash", "config", "metrics"):
        assert key in row
    assert row["name"] == "toy"
    assert row["config"] == config
    assert row["metrics"] == metrics
    assert row["config_hash"] == record["config_hash"]


def test_config_hash_stable():
    c1 = {"a": 1, "b": 2}
    c2 = {"b": 2, "a": 1}
    assert config_hash(c1) == config_hash(c2)
