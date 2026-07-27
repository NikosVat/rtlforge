"""Offline gate: prove per-split pass@1 is MEASURED by the real verifier, not asserted.

A 2-problem fixture with real testbenches (drawn from held-out): one preds row
carries the correct reference (fenced -> passes the whole ladder), the other a
verilog block that will not compile. A correct grader must report pass@1 == 0.5
EXACTLY, with compiles == 1 and tests_passed == 1.

Runs the hermetic R0 verifier (iverilog/yosys) — no network. Skips on a host
without the EDA tools; the decisive run is scripts/unit_gate.sh in the container.
"""
import json
import shutil
from pathlib import Path

import pytest

from bake.prompts import wrap_rtl
from sft import grade_preds, preds_schema

TASKS = Path(__file__).resolve().parents[1] / "eval" / "tasks"
_MISSING = [t for t in ("iverilog", "vvp", "yosys") if shutil.which(t) is None]

pytestmark = pytest.mark.skipif(
    bool(_MISSING),
    reason=f"EDA tools not on PATH: {_MISSING} (real run is scripts/unit_gate.sh in Docker)",
)


def _held(n):
    with (TASKS / "held_out.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:n]


def test_pass_at_1_is_exactly_half(tmp_path):
    passing, failing = _held(2)  # both references are clean by contract

    preds = [
        preds_schema.make_row(passing["id"], "held", wrap_rtl(passing["reference"])),
        # Same fence, but a body that cannot compile -> hard fail.
        preds_schema.make_row(failing["id"], "held",
                              "```verilog\nthis is not valid verilog $$$;\n```"),
    ]
    pp = tmp_path / "preds.jsonl"
    preds_schema.write(preds, pp)

    tasks_by_id = {passing["id"]: passing, failing["id"]: failing}
    results = grade_preds.grade(preds_schema.read(pp), tasks_by_id)
    m = grade_preds._summarize(results)

    assert m["pass_at_1"] == 0.5, m           # measured, exactly half
    assert m["ladder"]["compiles"] == 1, m    # only the correct one compiles
    assert m["ladder"]["tests_passed"] == 1, m
