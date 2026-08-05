"""R3-2v STEP 6 — the candidate ingest, one case per NAMED CHECK, both directions.

Both directions matter and only one of them is obvious. That a conforming artifact passes proves
nothing about whether the checks GATE: R3-2u's arm passed every check it had and still measured
nothing. So for each named check the suite (a) confirms the conforming artifact passes it, and
(b) breaks exactly that check and requires a non-zero exit whose message NAMES it.

Stdlib-only and hermetic — every fixture lives in tmp_path, so all of this runs in the minimal R0
image with no host_only marker.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_ingest as IN  # noqa: E402
from sft.kaggle import cand_rows as CR  # noqa: E402
from sft.r3_config import R3_ARM_LOAD_CONFIG  # noqa: E402


# --- direction A: the conforming artifact passes, and every check actually runs ----------------

def test_conforming_artifact_passes_and_runs_every_named_check(tmp_path):
    paths, ids, run_id = IN._write_conforming(tmp_path)
    rec = IN.ingest(paths)
    assert rec["checks_run"] == list(IN.CHECKS)
    assert set(rec["checks"]) == set(IN.CHECKS)
    assert rec["run_id"] == run_id
    assert rec["checks"]["row_count"]["rows"] == len(ids) * CR.K
    assert rec["checks"]["sample_idx"]["n_problems"] == len(ids)
    assert rec["checks"]["eval_disjoint"]["intersection_n"] == 0
    assert rec["checks"]["env"]["n_measured"] == 12
    assert rec["not_evaluated_by_p1p4"] is True


# --- direction B: one case per named check, each failing LOUD and naming itself ----------------

@pytest.mark.parametrize("check", IN.CHECKS)
def test_each_named_check_fails_loud_when_broken(check, tmp_path):
    paths, ids, run_id = IN._write_conforming(tmp_path)
    IN.BREAKERS[check](paths, ids, run_id)
    with pytest.raises(SystemExit) as e:
        IN.ingest(paths)
    msg = str(e.value)
    assert f"[{check}]" in msg, f"refused, but the message names a different check: {msg[:200]}"
    assert "no repair" in msg          # HARD-FAIL / NO-REPAIR (D60) is in every refusal


def test_engagement_is_the_r3_2u_failure_mode_by_name(tmp_path):
    """The one check that did not exist before this unit. Its failure must be nameable."""
    paths, ids, run_id = IN._write_conforming(tmp_path)
    IN.BREAKERS["engagement"](paths, ids, run_id)
    with pytest.raises(SystemExit, match=CR.SAMPLING_NOT_ENGAGED):
        IN.ingest(paths)


def test_engagement_passes_at_exactly_the_threshold(tmp_path):
    """10 problems, 9 engaged -> 0.90, which the pre-registered gate ACCEPTS (>=, not >)."""
    paths, ids, run_id = IN._write_conforming(tmp_path, n_problems=10)
    rows = IN._read_jsonl(paths.preds)
    for r in rows:
        if r["prompt_id"] == ids[0]:
            r["completion"] = "identical"
    paths.preds.write_text("".join(CR.serialize(r) + "\n" for r in rows), encoding="utf-8")
    rec = IN.ingest(paths)
    assert rec["checks"]["engagement"]["engaged_frac"] == 0.9
    # ... and one more flat problem tips it below
    for r in rows:
        if r["prompt_id"] == ids[1]:
            r["completion"] = "identical too"
    paths.preds.write_text("".join(CR.serialize(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"\[engagement\]"):
        IN.ingest(paths)


def test_distinct_ratio_is_reported_and_never_gates(tmp_path):
    """A LOW distinct-ratio with the engagement gate satisfied must still pass — reported numbers
    do not gate, which is the rule that keeps a post-hoc threshold from appearing later."""
    paths, ids, run_id = IN._write_conforming(tmp_path)
    rows = IN._read_jsonl(paths.preds)
    for r in rows:                        # 2 distinct per problem: engaged, but ratio only 0.25
        r["completion"] = f"c{r['candidate_idx'] % 2}"
    paths.preds.write_text("".join(CR.serialize(r) + "\n" for r in rows), encoding="utf-8")
    rec = IN.ingest(paths)
    assert rec["checks"]["engagement"]["ok"] is True
    assert rec["reported_not_gated"]["distinct_ratio"] == 0.25
    assert set(rec["reported_not_gated"]["per_problem_distinct"]) == set(ids)


# --- receipt + paths ---------------------------------------------------------------------------

def test_receipt_is_deterministic_and_idempotent(tmp_path):
    paths, ids, run_id = IN._write_conforming(tmp_path)
    a = json.dumps(IN.ingest(paths), indent=2, sort_keys=True)
    b = json.dumps(IN.ingest(paths), indent=2, sort_keys=True)
    assert a == b, "two ingests of the same artifact produced different receipts"


def test_missing_artifact_exits_2_before_any_check(tmp_path):
    paths, ids, run_id = IN._write_conforming(tmp_path)
    paths.pip_freeze.unlink()
    with pytest.raises(SystemExit) as e:
        IN.ingest(paths)
    assert e.value.code == 2          # precheck, not a named-check refusal


def test_default_paths_are_the_contract_paths():
    rel = {k: v.relative_to(IN.ROOT).as_posix() for k, v in IN.DEFAULT.artifacts().items()}
    assert rel == {"cand_preds": "sft/data/r3_cand_preds.jsonl",
                   "cand_env": "sft/runs/r3_cand/cand_env.json",
                   "cand_banner": "sft/runs/r3_cand/cand_banner.txt",
                   "cand_pip_freeze": "sft/runs/r3_cand/cand_pip_freeze.txt"}
    assert IN.DEFAULT.selected.relative_to(IN.ROOT).as_posix() == \
        "sft/data/r3_cand_selected_ids.json"
    assert IN.DEFAULT.receipt.relative_to(IN.ROOT).as_posix() == \
        "sft/runs/r3_cand/ingest_receipt.json"


def test_banner_requires_no_staging_log_token(tmp_path):
    """A CONFORMING banner carries no CAND_FLAG_LINE — that token lives in build_and_push.sh's
    output, which is never copied back. Requiring it would fail a correct artifact (the R3-2u
    correction), so this pins its ABSENCE as acceptable."""
    paths, ids, run_id = IN._write_conforming(tmp_path)
    assert "CAND_FLAG_LINE" not in paths.banner.read_text(encoding="utf-8")
    IN.ingest(paths)


def test_load_config_parity_is_read_from_the_rows(tmp_path):
    """D65: parity comes from the PREDS rows, never a grade file. A row that disagrees is refused."""
    paths, ids, run_id = IN._write_conforming(tmp_path)
    rows = IN._read_jsonl(paths.preds)
    rows[0]["load_config"] = dict(R3_ARM_LOAD_CONFIG, double_quant=True)
    paths.preds.write_text("".join(CR.serialize(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="double_quant"):
        IN.ingest(paths)


def test_selftest_entry_point_passes():
    assert IN.selftest() == 0
