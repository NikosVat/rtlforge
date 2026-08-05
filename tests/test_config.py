"""common.config settings — HOST ONLY.

`from common.config import load_settings` pulls in pydantic_settings, which the minimal R0 verifier
image does not ship, and a module-level import fails at COLLECTION — before pytest can read any
per-test marker. So the mark goes on the MODULE and the import moves into the tests: the module then
imports cleanly everywhere and the gate's marker expression can actually deselect it. ONE marker
site covering both tests, and the gate still names nothing by path (R3-2s step 5a).
"""
import pytest

pytestmark = pytest.mark.host_only


def test_defaults_loaded():
    from common.config import load_settings
    s = load_settings()
    assert s.seed == 1337
    assert s.project_name == "grounded-hw-llm"
    assert s.log_dir == "experiments"


def test_env_override(monkeypatch):
    from common.config import load_settings
    monkeypatch.setenv("GHW_SEED", "42")
    s = load_settings()
    assert s.seed == 42
