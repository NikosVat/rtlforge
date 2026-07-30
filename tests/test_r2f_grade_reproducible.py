"""R2f grade reproducibility (STEP 7) — the harness is deterministic.

Re-grades a FIXED 25-problem subset of preds.jsonl twice and asserts the two grade
JSONs are byte-identical. This is what makes the grade (and therefore the verdict)
reproducible rather than a one-off number. Runs in the hermetic verifier container
(needs iverilog/vvp/yosys); imports grade_r2f but does NOT modify it.
"""
import json
import shutil
from pathlib import Path

import pytest

from sft.eval import grade_r2f

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "sft/runs/r2f_7b/preds.jsonl"
N = 25

# EDA-gated exactly like the rest of the verifier-backed suite: skips on a host without
# iverilog/vvp/yosys, runs in the hermetic R0 image (where the unit gate exercises it).
_MISSING = [t for t in ("iverilog", "vvp", "yosys") if shutil.which(t) is None]
pytestmark = pytest.mark.skipif(
    bool(_MISSING), reason=f"verifier tools missing: {_MISSING}")


def _fixed_subset():
    rows = [json.loads(ln) for ln in PREDS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Deterministic 25-problem subset: public split, sorted by id. Public is the split
    # the verdict turns on, so reproducibility there is the one that matters.
    public = sorted((r for r in rows if r["split"] == "public"), key=lambda r: r["id"])
    return public[:N]


def test_grade_is_byte_identical_across_two_runs(tmp_path):
    subset = _fixed_subset()
    assert len(subset) == N, len(subset)
    sub_path = tmp_path / "subset_preds.jsonl"
    sub_path.write_text("".join(json.dumps(r) + "\n" for r in subset), encoding="utf-8")

    out_a = tmp_path / "grade_a.json"
    out_b = tmp_path / "grade_b.json"
    grade_r2f.run(str(sub_path), str(out_a))
    grade_r2f.run(str(sub_path), str(out_b))

    assert out_a.read_bytes() == out_b.read_bytes(), "grade is not reproducible byte-for-byte"


def test_subset_is_stable():
    """The 25-id subset must be pinned so 'reproducible' means the same 25 every time."""
    ids = [r["id"] for r in _fixed_subset()]
    assert ids == sorted(ids)
    assert len(set(ids)) == N
