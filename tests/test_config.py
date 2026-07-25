from common.config import load_settings


def test_defaults_loaded():
    s = load_settings()
    assert s.seed == 1337
    assert s.project_name == "grounded-hw-llm"
    assert s.log_dir == "experiments"


def test_env_override(monkeypatch):
    monkeypatch.setenv("GHW_SEED", "42")
    s = load_settings()
    assert s.seed == 42
