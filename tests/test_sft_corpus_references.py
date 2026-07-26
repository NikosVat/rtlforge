"""R2d decisive offline gate: re-verify EVERY kept corpus row independently.

Does NOT trust build_corpus's own grade. For each row in the committed
sft/data/train.jsonl, grades the stored RTL against its task's testbench through
the SAME entrypoint R1/R2b/R2c use (eval.harness.grade_problem -> R0 verifier),
requiring the FULL ladder true and no inferred latch. Runs inside
rtlforge-verifier:r0 under --network none; the verifier's SIGKILL is the timeout.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from eval.harness import SIGNAL_NAMES, grade_problem
from sft.train_pool import resolve_train_pool

TIMEOUT_S = 10.0
OUT_PATH = Path(__file__).resolve().parent.parent / "sft" / "data" / "train.jsonl"

_TASKS = {t["id"]: t for t in resolve_train_pool()}
_ROWS = [json.loads(l) for l in OUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

# Skip on a host without the EDA tools; the real run is inside rtlforge-verifier:r0.
_MISSING = [t for t in ("iverilog", "vvp", "yosys") if shutil.which(t) is None]
pytestmark = pytest.mark.skipif(
    bool(_MISSING),
    reason=f"EDA tools not on PATH: {_MISSING} (run inside the Docker container)",
)


def test_corpus_nonempty():
    assert _ROWS, "sft/data/train.jsonl is empty — nothing to re-verify"


@pytest.mark.parametrize(
    "row", _ROWS,
    ids=[f"{r['task_id']}#{i}" for i, r in enumerate(_ROWS)],
)
def test_kept_row_is_verifier_positive(row):
    task = _TASKS[row["task_id"]]
    r = grade_problem(task, row["completion"], timeout_s=TIMEOUT_S)
    sig = r["signals"]
    assert not r["timed_out"], f"{row['task_id']} timed out"
    for name in ("compiles", "simulates", "tests_passed", "synthesizes"):
        assert sig[name], f"{row['task_id']}: {name} False (signals={sig})"
    assert sig["latches_inferred"] is False, f"{row['task_id']}: inferred a latch"
    assert set(sig) == set(SIGNAL_NAMES)
