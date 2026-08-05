"""Host checks for the pre-push preflight: count sanity, contamination re-check,
and the slug push-guard contract. Pure structural — no EDA tools, no network.
"""
import json
import subprocess
import sys

import pytest

from sft import grade_preds, preds_schema
from sft.kaggle import preflight


def _a_held_id() -> str:
    return next(iter(grade_preds._tasks_by_id(
        preflight.ROOT / grade_preds.SPLIT_FILES[preds_schema.HELD])))


def test_default_preflight_passes_and_reports():
    ok, lines = preflight.structural_checks()
    assert ok, "structural preflight failed:\n" + "\n".join(lines)
    assert any(ln.startswith("train_rows:") for ln in lines), lines
    assert any("not an eval-split size and >= 200" in ln for ln in lines), lines
    assert "contamination: none" in lines, lines
    assert preflight.run(strict=False) == 0


def test_contamination_collision_fails_and_names_id(tmp_path, monkeypatch):
    # Real corpus + one poisoned row whose task_id collides with a held-out id.
    real = [json.loads(ln) for ln in
            preflight.TRAIN.read_text(encoding="utf-8").splitlines() if ln.strip()]
    held_id = _a_held_id()
    poisoned = dict(real[0])
    poisoned["task_id"] = held_id  # keeps a real (fenceable) completion + prompt
    tmp = tmp_path / "train.jsonl"
    tmp.write_text("\n".join(json.dumps(r) for r in [*real, poisoned]) + "\n", encoding="utf-8")
    monkeypatch.setattr(preflight, "TRAIN", tmp)

    ok, lines = preflight.structural_checks()
    assert not ok, lines
    assert any("CONTAMINATION" in ln and held_id in ln for ln in lines), lines


def test_placeholder_slug_strict_fails_default_passes(monkeypatch):
    # Force the placeholder verdict; structural checks are untouched, so this
    # isolates the push-guard contract: WARN (exit 0) by default, hard FAIL under --strict.
    monkeypatch.setattr(preflight, "_is_placeholder", lambda s: True)
    assert preflight.run(strict=False) == 0
    assert preflight.run(strict=True) != 0


@pytest.mark.host_only   # shells out to `python -m ruff`; ruff is not in the R0 image
def test_kernel_ruff_clean():
    r = subprocess.run([sys.executable, "-m", "ruff", "check", "sft/kaggle/kernel.py"],
                       cwd=preflight.ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
