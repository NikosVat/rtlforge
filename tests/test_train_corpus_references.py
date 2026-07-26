"""R2c verifier gate: every train reference must be verifier-positive (runs in docker).

Grades each task's golden `reference` against its own testbench through the SAME
offline entrypoint R1/R2b use (eval.harness.grade_problem -> rtlforge.verifier).
Requires the FULL 5-signal ladder true and no inferred latch. Must run inside
rtlforge-verifier:r0 under --network none; the per-task hard timeout is the
verifier's own SIGKILL path.
"""
from __future__ import annotations

import shutil

import pytest

from eval.harness import SIGNAL_NAMES, grade_problem
from sft.train_pool import resolve_train_pool

TIMEOUT_S = 10.0
TASKS = resolve_train_pool()

# Skip on a host without the EDA tools; the real run is inside rtlforge-verifier:r0.
_MISSING = [t for t in ("iverilog", "vvp", "yosys") if shutil.which(t) is None]
pytestmark = pytest.mark.skipif(
    bool(_MISSING),
    reason=f"EDA tools not on PATH: {_MISSING} (run inside the Docker container)",
)


@pytest.mark.parametrize("task", TASKS, ids=[t["id"] for t in TASKS])
def test_reference_is_verifier_positive(task):
    r = grade_problem(task, task["reference"], timeout_s=TIMEOUT_S)
    sig = r["signals"]
    assert not r["timed_out"], f"{task['id']} timed out"
    for name in ("compiles", "simulates", "tests_passed", "synthesizes"):
        assert sig[name], f"{task['id']}: {name} False (signals={sig})"
    assert sig["latches_inferred"] is False, f"{task['id']}: inferred a latch"
    # sanity: grade_problem emits the whole ladder
    assert set(sig) == set(SIGNAL_NAMES)
