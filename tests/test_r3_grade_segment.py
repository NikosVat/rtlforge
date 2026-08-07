"""R3-3j — the grading driver's SEGMENT awareness, proved BEFORE a single row is graded.

Pure Python, no bash, no verifier (D62): every assertion here is about RESOLUTION — which preds go
in, which two files come out, and which pinned id list the rows are checked against. Grading itself
needs iverilog/vvp/yosys and lives in tests/test_r3_grade_candidates.py.

The failure this file exists to prevent: segment 2's 192 verdicts landing on
sft/runs/r3_pairs/verdicts.jsonl, the frozen 656-row artifact (48fac24096a9..) that pairs.jsonl,
the yield REJECT and every recorded sha256 describe.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_merge as MG  # noqa: E402
import r3_grade_candidates as G  # noqa: E402
from sft.kaggle.cand_rows import K  # noqa: E402  — the WRITER's k, never a second constant

SEGMENT = "pool_growth_01"
IDS_ARTIFACT = ROOT / "sft/data/r3_pool_growth_01_selected_ids.json"
SEG1_VERDICTS = ROOT / "sft/runs/r3_pairs/verdicts.jsonl"


def test_unset_segment_resolves_segment_1s_literals():
    """None MEANS segment 1 (the map's own key), and it must still be R3-3a's three paths."""
    preds, vpath, rpath, ids = G.resolve(None)
    assert preds == ROOT / "sft/data/r3_cand_preds.jsonl"
    assert vpath == SEG1_VERDICTS
    assert rpath == ROOT / "sft/runs/r3_pairs/grade_receipt.json"
    assert len(ids) == 82


def test_named_segment_resolves_the_namespaced_targets():
    preds, vpath, rpath, ids = G.resolve(SEGMENT)
    d = ROOT / MG.SEGMENT_DIR
    assert preds == d / f"r3_cand_preds.{SEGMENT}.jsonl"
    assert vpath == d / f"verdicts.{SEGMENT}.jsonl"
    assert rpath == d / f"grade_receipt.{SEGMENT}.json"
    assert vpath != SEG1_VERDICTS
    # the INPUT name is read off the writer, not re-spelled by the grader
    assert preds == MG.CandShardPaths(ROOT, segment=SEGMENT).merged["preds"]
    assert (vpath, rpath) == tuple(MG.CandShardPaths(ROOT, segment=SEGMENT).graded[k]
                                   for k in ("verdicts", "receipt"))


def test_a_segment_refuses_segment_1s_grading_namespace_and_names_both():
    with pytest.raises(SystemExit) as e:
        G.resolve(SEGMENT, out_dir=ROOT / "sft/runs/r3_pairs")
    msg = str(e.value)
    assert SEGMENT in msg and "segment=None" in msg, "the refusal must name BOTH segments"
    assert "sft/runs/r3_pairs/verdicts.jsonl" in msg
    assert f"sft/runs/r3_pool_growth/verdicts.{SEGMENT}.jsonl" in msg


def test_an_unknown_segment_is_refused_never_defaulted():
    with pytest.raises(SystemExit):
        G.resolve("pool_growth_99")


def test_resolved_ids_are_the_pinned_24_in_pinned_order():
    ids = G.resolve(SEGMENT)[3]
    pinned = json.loads(IDS_ARTIFACT.read_text(encoding="utf-8"))["ids"]
    assert ids == pinned, "the ids must come through in their PINNED order, never sorted"
    assert len(ids) == 24
    assert not set(ids) & set(G.resolve(None)[3]), "segment 2 must stay disjoint from segment 1"


def test_expected_row_count_is_24_problems_x_k8():
    preds, _, _, ids = G.resolve(SEGMENT)
    assert K == 8
    assert len(ids) * K == 192
    rows = [ln for ln in preds.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 192, "the merged segment-2 preds must hold exactly 24 x k=8 rows"
