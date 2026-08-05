"""R3-2t — the RELEASED screen verdict is frozen; only the note may ever be repaired.

screen_audit.as_released.json is the byte snapshot of the report that closed the blocker at R3-2s
(D64). This file pins the verdict it carries, and asserts the LIVE screen_audit.json still says the
same thing. A note repair needs a second `--audit` invocation; if that invocation moved any verdict
field, the release was falsified and these tests are the alarm.

Deliberately hardcoded: this is a PIN, so re-deriving the expected values from the module that
produced them (or from the live file) would assert nothing.
"""
import json
from pathlib import Path

import pytest

from sft.eval import r3_screen_audit as A

AS_RELEASED = A.AUDIT_OUT.parent / "screen_audit.as_released.json"
RUN_ID = "919b73d2-8ece-4ae5-ba00-7fe2fa7c79f1"


def _load(path):
    if not Path(path).exists():
        pytest.fail(f"{Path(path).name} is absent — the released verdict has no witness")
    return json.loads(Path(path).read_text(encoding="utf-8"))


@pytest.fixture(params=["as_released", "live"])
def rep(request):
    return _load(AS_RELEASED if request.param == "as_released" else A.AUDIT_OUT)


def test_overall_and_determinism(rep):
    assert rep["overall"] == "INDEPENDENT_PROVENANCED"
    assert rep["determinism_verdict"] == "DETERMINISTIC_4BIT"
    assert rep["failing_checks"] == []
    assert rep["copy_check_spec"] == "v2"


def test_a_copy_check(rep):
    a = rep["a_copy_check"]
    assert a["verdict"] == "DISTINGUISHABLE"
    assert a["copy_check_spec"] == "v2"
    assert a["run_id"] == RUN_ID
    assert a["screen_run_ids"] == [RUN_ID]
    assert (a["n_screen"], a["completion_identical"], a["raw_line_identical"]) == (30, 30, 0)


def test_b_subset_check(rep):
    b = rep["b_subset_check"]
    assert b["pass"] is True and b["same_set"] is True and b["same_order"] is True
    assert (b["n_got"], b["n_expected"]) == (30, 30)


def test_c_grade_check(rep):
    c = rep["c_grade_check"]
    assert c["pass"] is True
    assert (c["screen_pass_count"], c["leg_a_pass_count"], c["n_ids"]) == (19, 19, 30)
    assert c["disagreeing_ids"] == []


def test_d_provenance(rep):
    d = rep["d_provenance"]
    assert d["verdict"] == "PROVENANCED"
    assert d["pass"] is True and d["missing_keys"] == [] and d["problems"] == []


def test_live_report_differs_from_as_released_only_inside_the_allowlist():
    """The whole point of keeping the snapshot: a re-audit may move NOTHING else (R3-2t step 1e).

    The allowlist is docs/specs/reaudit_diff_allowlist_v1.md, derived from the report-writing code
    BEFORE the re-run. It has exactly one member."""
    allowed = {"note"}
    released, live = _load(AS_RELEASED), _load(A.AUDIT_OUT)
    assert released.keys() == live.keys()
    moved = {k for k in released if released[k] != live[k]}
    assert moved <= allowed, f"a re-audit moved non-allowlisted field(s): {sorted(moved - allowed)}"
