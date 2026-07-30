"""R2f preds integrity (STEP 4) — validate preds.jsonl BEFORE it is graded.

Stdlib-only (runs in the hermetic verifier container). Guards that the preds handed
to the grader are the right rows, complete, and decoded under R1c's config — a silent
mismatch here would make the 0.381 comparison meaningless.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "sft/runs/r2f_7b/preds.jsonl"
MANIFEST = ROOT / "sft/kaggle/payload_manifest.json"
PROBE = ROOT / "sft/data/r2f_probe.jsonl"
RUN_MANIFEST = ROOT / "sft/runs/r2f_7b/r2f_manifest.json"
R1C_DECODE = {"do_sample": False, "gen_max_new_tokens": 1024}  # R1c recorded config


def _jsonl(path):
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _preds_by_split():
    rows = _jsonl(PREDS)
    out = {}
    for r in rows:
        out.setdefault(r["split"], []).append(r)
    return rows, out


def test_split_counts_match_payload_manifest():
    scalars = json.loads(MANIFEST.read_text(encoding="utf-8"))["scalars"]
    _, by = _preds_by_split()
    assert len(by.get("public", [])) == scalars["public_rows"] == 155
    assert len(by.get("held", [])) == scalars["held_rows"] == 12
    assert len(by.get("probe", [])) == scalars["probe_rows"] == 30


def test_probe_rows_are_the_same_30_items_by_id():
    _, by = _preds_by_split()
    pred_ids = {r["id"] for r in by["probe"]}
    file_ids = {p["id"] for p in _jsonl(PROBE)}
    assert pred_ids == file_ids, pred_ids ^ file_ids  # match on id, not order


def test_no_empty_or_none_completions():
    rows, _ = _preds_by_split()
    bad = [r["id"] for r in rows if not r.get("completion")]
    assert not bad, f"empty/None completions: {bad[:10]}"


def test_decode_config_identical_to_r1c():
    """The run manifest's decode block must equal R1c's recorded config, or the
    0.381 comparison is invalid (grade_r2f also fails loudly on drift)."""
    decode = json.loads(RUN_MANIFEST.read_text(encoding="utf-8"))["decode"]
    assert decode == R1C_DECODE, (decode, R1C_DECODE)
