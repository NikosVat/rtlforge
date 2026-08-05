"""R3-2s step 4 — NEGATIVE CONTROL for copy-check spec v2 (D63), on a REAL archived artifact.

Screen run 1 (R3-2p) is the known-bad case: produced by the pre-hardening kernel, its rows carry no
run stamp at all, so it is — by the audit's own recorded verdict — a file that CANNOT be told apart
from a copy of the Leg-A rows. It is preserved byte-exact under sft/runs/r3_baseline/archive/.

A comparator that clears run 1 is broken, whatever it says about the current screen. This is the one
test in the R3-2s suite allowed to touch a real artifact, because that artifact is the CONTROL, not
the subject: read-only, not the file under audit, and its expected verdict was fixed by its schema
long before v2 existed.

The subject of the audit is NOT read here — see
tests/test_r3_screen_copycheck_v2.py::test_no_audit_test_reads_the_live_screen_artifact.
"""
import json
from pathlib import Path

from sft.eval import r3_p1_protocol as P
from sft.eval import r3_screen_audit as A

ROOT = Path(__file__).resolve().parent.parent
RUN1 = ROOT / "sft/runs/r3_baseline/archive/r3_screen_preds.r3-2p-run1.jsonl"


def test_run1_is_present_and_unstamped():
    """The control only controls anything if it is the file we think it is."""
    assert RUN1.exists(), f"{RUN1.name} is the negative control — it must stay archived"
    rows = [json.loads(ln) for ln in RUN1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == P.SCREEN_N
    assert all(not (set(A.RUN_FIELDS) & set(r)) for r in rows), \
        "run 1 predates the stamping kernel; if it carries stamps it is not the archived run 1"


def test_v2_refuses_run1_and_does_not_call_it_distinguishable():
    """THE control assertion. If this ever passes v2, v2 cannot separate a known-indistinguishable
    file from a good one and every verdict it has issued is void."""
    rep = A.copy_check(RUN1)
    assert rep["verdict"] != A.DISTINGUISHABLE
    assert rep["verdict"] == A.SCHEMA_INSUFFICIENT
    assert rep["missing_run_fields"] == sorted(A.RUN_FIELDS)
    assert rep["completion_identical"] is None, \
        "a determinism signal off a refused file is exactly the false signal D63 removed"
    assert rep["copy_check_spec"] == "v2"


def test_v2_refuses_run1_end_to_end_not_only_at_the_copy_check():
    """The whole audit, not just check a. — the consumer boundary is what actually protects us."""
    rep = A.audit(screen_path=RUN1)
    assert rep["overall"] == A.PENDING_RERUN
    assert f"a.copy_check={A.SCHEMA_INSUFFICIENT}" in rep["failing_checks"]
    assert rep["determinism_verdict"] == "UNDECIDED"
