"""R3-2v STEP 2 — the contamination audit. If this ever goes red, preference training would be
trained on eval rows and every R3 number downstream is void, so it is BLOCKING, not advisory."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_overlap as OV  # noqa: E402

REPORT = ROOT / "sft/data/r3_cand_overlap.json"


def test_intersection_is_zero():
    rep = OV.audit()
    assert rep["intersection_n"] == 0, rep["intersection_examples"]
    assert rep["pool_ids_n"] == 350 and rep["eval_ids_n"] == OV.EVAL_N


def test_eval_ids_are_read_from_the_referent_rows_not_a_list():
    """The 197 ids come from the leg-A rows of the artifact P1-P4 reads. A hardcoded list would be a
    second declaration of the eval split that can drift away from it."""
    ids = OV.eval_ids()
    assert len(ids) == 197
    rows = OV._read_jsonl(OV.REFERENT_PREDS)
    assert set(ids) == {r["id"] for r in rows if r["leg"] == OV.LEG_A}
    # leg B is in the same file and must NOT be picked up
    assert any(r["leg"] != OV.LEG_A for r in rows)


def test_short_referent_is_refused_not_silently_clean(tmp_path, monkeypatch):
    """A truncated referent would make the intersection look clean for the wrong reason."""
    short = tmp_path / "short.jsonl"
    short.write_text(json.dumps({"id": "x", "leg": OV.LEG_A}) + "\n", encoding="utf-8")
    monkeypatch.setattr(OV, "REFERENT_PREDS", short)
    with pytest.raises(SystemExit, match="expected 197"):
        OV.eval_ids()


def test_committed_report_matches_a_recomputation():
    assert REPORT.exists(), "run: python scripts/r3_cand_overlap.py --write"
    assert json.loads(REPORT.read_text(encoding="utf-8")) == OV.audit()


def test_cli_exits_zero_and_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(OV, "OUT", tmp_path / "out.json")
    assert OV.main(["--write"]) == 0
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["intersection_n"] == 0
