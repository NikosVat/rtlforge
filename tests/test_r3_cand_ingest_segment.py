"""R3-3h — the SEGMENT-AWARE ingest, and the frozen segment-1 output that must not move.

The bug this closes is an ADVERTISED WRONG COMMAND. scripts/r3_cand_merge.py printed
`next: python scripts/r3_cand_ingest.py --strict` after merging segment 2, and that command
re-ingests segment 1's 656 rows and does nothing at all for pool_growth_01's 192. The ingest had no
segment vocabulary, so `--segment` had nowhere to land.

THE HARD INVARIANT IS THE FIRST TEST. scripts/r3_cand_ingest.py is a FROZEN candidate
pre-registration artifact (scripts/r3_cand_protocol.FROZEN_SHAS) and is re-pinned @R3-3h under D95.
A re-pin is admissible only under a proof, and here the proof is the OUTPUT: segment 1's receipt
must re-derive to the byte-identical sha256 it has carried since R3-2y. That sha is a LITERAL below.
If test_frozen_bytes goes red, the answer is STOP — never a rebaseline.

Everything else asserts that segment 2 is reached by NAME, through the SAME vocabulary merge()
settled on in R3-3g: one word names the artifact paths AND the pinned id list, and neither can be
inherited from the other segment by omission.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_ingest as IG  # noqa: E402
import r3_cand_merge as MG  # noqa: E402

SEGMENT = "pool_growth_01"

# --- the pinned facts, spelled out rather than derived -------------------------------------------
# A derived expectation moves with the bug. Every literal here was measured once, off the artifacts
# that are already on disk, and committed.

# sft/runs/r3_cand/ingest_receipt.json as recorded in docs/STATE.md and re-derived pre-edit.
FROZEN_RECEIPT_SHA = "0c30c780543af6af0d37f8cfd3b97453c99aeb9ce2d3cb6c5e49bc002692da03"

# Segment 1 (the 82) and segment 2 (the 24), and the union the rebuilt pair set will consume.
SEG1_ROWS, SEG1_PROBLEMS = 656, 82
SEG2_ROWS, SEG2_PROBLEMS = 192, 24
UNION_ROWS, UNION_PROBLEMS = 848, 106

# The two Kaggle sessions behind segment 2, and the merge that derives from exactly those two.
SHARD_RUN_IDS = ("a240f5f1-2ddc-4c6b-881d-8770254795eb", "7e861df0-d0cd-4740-84a0-57cb1a1a8b6b")
MERGED_RUN_ID = "merge:8bc3c559-0e51-520d-9598-3b4f3257bf18"

K = 8


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rows(segment):
    return IG._read_jsonl(IG.CandPaths.under(IG.ROOT, segment).preds)


def _ingested_ids(segment) -> list[str]:
    """The problem ids AS INGESTED, in first-appearance order — not the selection artifact's copy."""
    return list(dict.fromkeys(r["prompt_id"] for r in _rows(segment)))


# --- 1. frozen_bytes: the invariant ---------------------------------------------------------------

def test_frozen_bytes_segment_1_receipt_is_byte_identical(tmp_path):
    """SEGMENT 1'S INGEST OUTPUT IS FROZEN. Re-derive it into a temp dir with the segment unset and
    require the identical bytes. A failure here is a STOP, not a rebaseline: every downstream
    artifact was produced against this receipt, and D95's whole admissibility rests on it."""
    out = tmp_path / "ingest_receipt.json"
    assert IG.main(["--strict", "--out", str(out)]) == 0
    assert _sha(out) == FROZEN_RECEIPT_SHA, (
        "the segment-1 ingest no longer re-derives its frozen receipt — STOP, do NOT re-pin")
    on_disk = IG.CandPaths.under(IG.ROOT, None).receipt
    assert _sha(on_disk) == FROZEN_RECEIPT_SHA, f"{on_disk} itself has drifted"
    assert out.read_bytes() == on_disk.read_bytes()


# --- 2. sentinel: a segment cannot be inherited ----------------------------------------------------

def test_the_sentinel_is_the_merge_modules_own_object():
    """Not a look-alike. Two sentinels that compare unequal would mean two different notions of
    'unspecified', which is how the merge/ingest pair drifts apart in the first place."""
    assert IG._SEGMENT_REQUIRED is MG._IDS_REQUIRED
    assert IG._SEGMENT_REQUIRED is not None, "None is segment 1's MEANINGFUL key, never 'missing'"


def test_ingest_refuses_when_no_segment_is_named():
    with pytest.raises(IG.CandIngestError) as e:
        IG.ingest()
    msg = str(e.value)
    assert "segment_unspecified" in msg
    # BOTH segments are named, so the message says what to pass, not just what broke.
    assert "sft/data/r3_cand_selected_ids.json" in msg
    assert "sft/data/r3_pool_growth_01_selected_ids.json" in msg
    assert SEGMENT in msg


def test_the_segment_1_key_is_accepted_and_still_ingests_the_82():
    rec = IG.ingest(segment=None)
    assert rec["checks"]["row_count"]["rows"] == SEG1_ROWS
    assert rec["checks"]["sample_idx"]["n_problems"] == SEG1_PROBLEMS


def test_an_unknown_segment_is_refused_not_defaulted():
    with pytest.raises(IG.CandIngestError) as e:
        IG.ingest(segment="pool_growth_02")
    assert "not a known candidate segment" in str(e.value)


def test_paths_and_segment_cannot_disagree():
    """Passing both is allowed; passing two DIFFERENT segments is the confusion the sentinel exists
    to prevent, one call site later."""
    with pytest.raises(IG.CandIngestError) as e:
        IG.ingest(IG.CandPaths.under(IG.ROOT, SEGMENT), segment=None)
    assert "segment" in str(e.value)


# --- 3. shape: 192 rows, 24 problems, k=8, ids in PINNED ORDER ------------------------------------

def test_segment_2_ingests_192_rows_over_24_problems_at_k8():
    rec = IG.ingest(segment=SEGMENT)
    assert rec["checks"]["row_count"]["rows"] == SEG2_ROWS
    assert rec["checks"]["row_count"]["n_selected"] == SEG2_PROBLEMS
    assert rec["checks"]["row_count"]["k"] == K
    assert rec["checks"]["sample_idx"]["n_problems"] == SEG2_PROBLEMS
    assert rec["checks"]["sample_idx"]["per_problem_samples"] == K
    assert rec["checks"]["id_set"]["n_ids"] == SEG2_PROBLEMS
    per = {}
    for r in _rows(SEGMENT):
        per.setdefault(r["prompt_id"], []).append(r["candidate_idx"])
    assert len(per) == SEG2_PROBLEMS
    assert all(sorted(v) == list(range(K)) for v in per.values()), "k=8 is not exact per problem"


def test_the_ingested_ids_are_the_pinned_list_in_its_pinned_order():
    """ORDER, not just the set. The partition, the shard ranges and the merge's output ordering are
    all defined over the pinned order, so a set-only assertion would pass on a reshuffle."""
    pinned = MG.segment_ids(SEGMENT)          # the ONE reader: r3_shard_plan.selected_ids(path)
    assert len(pinned) == SEG2_PROBLEMS
    assert _ingested_ids(SEGMENT) == pinned, "the ingested order is not the pinned order"
    artifact = json.loads(
        IG.CandPaths.under(IG.ROOT, SEGMENT).selected.read_text(encoding="utf-8"))
    assert artifact["ids"] == pinned, "ingest is reading a different selection than the plan does"


def test_the_ingest_reads_the_segments_own_selection_artifact():
    assert IG.CandPaths.under(IG.ROOT, SEGMENT).selected == MG.SEGMENT_SELECTIONS[SEGMENT]
    assert IG.CandPaths.under(IG.ROOT, None).selected == MG.SEGMENT_SELECTIONS[None]


# --- 4. disjoint_union ----------------------------------------------------------------------------

def test_the_two_segments_are_disjoint_and_sum_to_106_problems_and_848_rows():
    seg1_ids, seg2_ids = set(_ingested_ids(None)), set(_ingested_ids(SEGMENT))
    assert len(seg1_ids) == SEG1_PROBLEMS
    assert len(seg2_ids) == SEG2_PROBLEMS
    assert seg2_ids & seg1_ids == set(), "segment 2 re-generated a segment-1 problem (D90)"
    assert len(seg1_ids | seg2_ids) == UNION_PROBLEMS
    assert len(_rows(None)) + len(_rows(SEGMENT)) == UNION_ROWS


# --- 5. provenance --------------------------------------------------------------------------------

def test_both_shard_run_ids_survive_ingest_and_the_merge_id_is_not_recomputed():
    rows = _rows(SEGMENT)
    assert {r["shard_run_id"] for r in rows} == set(SHARD_RUN_IDS), \
        "a generating session was dropped — the per-row provenance is the merge's only receipt"
    assert {r["run_id"] for r in rows} == {MERGED_RUN_ID}
    assert MG.merged_run_id(SHARD_RUN_IDS) == MERGED_RUN_ID, \
        "the derivation no longer reproduces the recorded merge id"

    rec = IG.ingest(segment=SEGMENT)
    assert rec["run_id"] == MERGED_RUN_ID, "ingest carried a DIFFERENT merge id than the artifact"
    assert rec["checks"]["run_id"]["ties_env"] is True
    assert MERGED_RUN_ID in rec["checks"]["banner"]["line"]


# --- 6. namespacing: the frozen receipt is unreachable from a segment -----------------------------

def test_every_segment_2_path_differs_from_segment_1s():
    seg1, seg2 = IG.CandPaths.under(IG.ROOT, None), IG.CandPaths.under(IG.ROOT, SEGMENT)
    for kind in ("preds", "env", "banner", "pip_freeze", "selected", "receipt"):
        assert getattr(seg1, kind) != getattr(seg2, kind), kind
    assert seg2.receipt.relative_to(IG.ROOT).as_posix() == \
        f"{MG.SEGMENT_DIR}/ingest_receipt.{SEGMENT}.json"
    assert seg1.receipt.relative_to(IG.ROOT).as_posix() == "sft/runs/r3_cand/ingest_receipt.json"


def test_a_segment_refuses_to_write_over_the_frozen_receipt():
    """--out is a path argument, so it can be aimed anywhere. Aiming a SEGMENT at segment 1's
    receipt is the one destination that must refuse: those bytes are the frozen artifact
    test_frozen_bytes pins."""
    frozen = IG.CandPaths.under(IG.ROOT, None).receipt
    before = frozen.read_bytes()
    with pytest.raises(SystemExit) as e:
        IG.main(["--strict", "--segment", SEGMENT, "--out", str(frozen)])
    assert e.value.code not in (0, None), "the collision exited zero"
    assert "receipt_collision" in str(e.value)
    assert frozen.read_bytes() == before, "the guard overwrote what it guards"


# --- 7. idempotent --------------------------------------------------------------------------------

def test_two_runs_into_two_temp_dirs_produce_identical_bytes(tmp_path):
    a, b = tmp_path / "a" / "r.json", tmp_path / "b" / "r.json"
    assert IG.main(["--strict", "--segment", SEGMENT, "--out", str(a)]) == 0
    assert IG.main(["--strict", "--segment", SEGMENT, "--out", str(b)]) == 0
    assert a.read_bytes() == b.read_bytes(), "the segment-2 receipt is not deterministic"


# --- and the wrong command that started this -----------------------------------------------------

def test_the_merge_script_echoes_the_segment_in_its_next_line(capsys, monkeypatch):
    """merge()'s `next:` line told the operator to run the command that ingests the OTHER segment."""
    fake = {"merged": {"n_rows": 0, "n_problems": 0, "k": K, "run_id": "merge:fake"},
            "shards": [], "parity": {"env_keys": [], "row_keys": [], "pip_freeze_packages": 0}}
    monkeypatch.setattr(MG, "merge", lambda paths, *, ids, eval_ids=None: fake)

    MG.main(["--segment", SEGMENT])
    assert f"r3_cand_ingest.py --strict --segment {SEGMENT}" in capsys.readouterr().out
    MG.main([])
    out = capsys.readouterr().out
    assert "r3_cand_ingest.py --strict" in out
    assert "--segment" not in out, "segment 1's next line must stay the bare command"
