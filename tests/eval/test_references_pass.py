"""Every reference must grade as we claim — this is the harness's own fixture matrix.

We control the held-out set: its references must be functional_pass AND synth_clean.
Public references (VerilogEval) must be functional_pass; we record synth/latch but
do NOT assert them (VerilogEval targets functional correctness, not our synth flow).

A failure here means a broken adapter/testbench, not a model — fix before R1b.
Skips on a host without the EDA tools (real run is in the Docker container).
"""
import json
import shutil
from pathlib import Path

import pytest

from eval.harness import grade_problem

TASKS = Path(__file__).resolve().parents[2] / "eval" / "tasks"
_TOOLS = ["iverilog", "vvp", "yosys"]
_MISSING = [t for t in _TOOLS if shutil.which(t) is None]

pytestmark = pytest.mark.skipif(
    bool(_MISSING),
    reason=f"EDA tools not on PATH: {_MISSING} (run inside the Docker container)",
)


def _load(name):
    with (TASKS / name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _ids(problems):
    return [p["id"] for p in problems]


HELD_OUT = _load("held_out.jsonl")
PUBLIC = _load("public.jsonl")


@pytest.mark.parametrize("problem", HELD_OUT, ids=_ids(HELD_OUT))
def test_held_out_reference_clean(problem):
    r = grade_problem(problem, problem["reference"])
    assert r["functional_pass"] and r["synth_clean"], (
        f"held-out reference not clean: {problem['id']} -> {r}"
    )


@pytest.mark.parametrize("problem", PUBLIC, ids=_ids(PUBLIC))
def test_public_reference_functional(problem):
    r = grade_problem(problem, problem["reference"])
    # Functional correctness is the contract for public refs; synth is recorded
    # (in r["signals"]) but not asserted.
    assert r["functional_pass"], f"public reference failed functionally: {problem['id']} -> {r}"
