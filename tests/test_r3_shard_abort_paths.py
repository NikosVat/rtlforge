"""R3-3d PART A — the DEFERRED R3-2x steps F and G, exercised at last.

R3-2x ran the real candidate generation and recorded (docs/RESULTS.md STEP 6) that its two abort
steps were NEVER EXERCISED: "a run that never aborted and was never truncated cannot demonstrate
that the abort and the rejection fire." Those two steps guard the NEXT generation session, which is
exactly the session R3-3d stages. This file runs them.

RESOLVED BY GREP, NOT BY GUESS (R3-3d A1). The three discovery greps over scripts/ and sft/ with
--include=*.py resolved these modules and functions, and nothing else:

  STEP F — the SHARD and CAND staging abort paths
    sft/kaggle/kernel_r3.py           _parse_shard      'i/N' -> (i, N); ValueError otherwise
                                      _shard_pool       the OLD strided k%N partition (R3-1)
                                      _budget_or_abort  SystemExit + _abort_remediation
    scripts/r3_shard_plan.py          shard_bounds      contiguous [lo, hi) over the PINNED order
                                      build_plan        the per-shard record
                                      prove             the partition PROOF; ShardPlanError(SystemExit)
    scripts/r3_cand_merge.py          _check_shard_shape  row count / planned id set / k-completeness
                                      merge             every precondition BEFORE any write

  STEP G — the merge's rejection of a truncated shard
    scripts/r3_cand_merge.py          _read_jsonl       mid-row truncation -> _refuse("read", ..)
                                      _check_shard_shape  clean-boundary short -> [shard_row_count]
                                      merge             D77: a refusal writes NOTHING

NOT sft/pref/merge_candidates.py. The A1 grep surfaced it (its docstring names truncation), but it
is the R3-2c concatenator over the OLD 350-problem contract and it says in writing that it does not
check coverage — the candidate path is scripts/r3_cand_merge.py (that module's own docstring, lines
11-13). tests/test_r3_shard_merge.py already covers the R3-2c one.

NOT sft/kaggle/kernel_r3_cand.py. Its _resolve_work / _shard_work are the CAND staging functions,
but importing that module pulls kernel_r2f and torch, so it cannot be imported in the R0 image. Its
staging is asserted here through the artifacts it produces (the merge's shard-shape checks, which
read exactly what that kernel writes) and, at the shell level, by the build_and_push.sh tests in
tests/test_r3_cand_kernel.py. Those skip when bash is unresolvable (D62); NOTHING HERE EVER SKIPS.

Fixtures only: tmp_path trees, stdlib + repo. No network, no GPU, no docker, no Kaggle artifact.
The conforming 2-shard tree is built by tests/test_r3_shard_and_merge.build_shards — reused, never
re-implemented, so writer-shape drift fails in one place.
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
import r3_shard_plan as SP  # noqa: E402
from sft.kaggle import cand_rows as CR  # noqa: E402
from sft.kaggle.kernel_r3 import _parse_shard  # noqa: E402

from tests.test_r3_shard_and_merge import build_shards  # noqa: E402

IDS = [f"synthetic_problem_{i}" for i in range(6)]
CLEAN_EVAL = ["eval_task_a", "eval_task_b"]


def _files(root: Path) -> set[Path]:
    return {p for p in root.rglob("*") if p.is_file()}


def _refused_and_staging_untouched(paths, root: Path, needle: str, *, names_shard: str):
    """The whole claim of D77 in one helper: the merge HARD-FAILS, the message names the violated
    precondition AND the offending shard, NO merged artifact exists, and the staging tree is
    byte-for-byte what it was — a refusal leaves nothing partial behind to be mistaken for a
    mergeable pool."""
    before = {p: p.read_bytes() for p in _files(root)}
    with pytest.raises(SystemExit) as e:
        MG.merge(paths, ids=IDS, eval_ids=CLEAN_EVAL)
    msg = str(e.value)
    assert needle in msg, msg
    assert "REFUSING" in msg and "NO merged file was written" in msg, msg
    assert names_shard in msg, f"the failure does not name the offending shard: {msg}"
    for name, p in paths.merged.items():
        assert not p.exists(), f"a refused merge wrote {name} ({p})"
    assert {p: p.read_bytes() for p in _files(root)} == before, \
        "a refused merge added, removed or rewrote a file in the staging tree"


# =================================================================================================
# STEP F — the SHARD and CAND staging abort paths
# =================================================================================================

# --- F.1 a shard index outside the declared partition --------------------------------------------

@pytest.mark.parametrize("spec", ["2/2", "3/2", "-1/2", "0/0", "1/0", "banana", "0/", "/2", "0/2/3"])
def test_parse_shard_rejects_an_index_outside_the_declared_partition(spec):
    """kernel_r3._parse_shard is the ONE place 'i/N' becomes a partition. i must satisfy
    0 <= i < N and N >= 1; everything else is a ValueError, never a silent clamp to shard 0."""
    with pytest.raises(ValueError) as e:
        _parse_shard(spec)
    assert "SHARD" in str(e.value) and spec in str(e.value)


def test_parse_shard_accepts_only_the_declared_forms():
    """The negative control: the guard must not be 'raise always'. The two forms an operator can
    legitimately stage are the empty one (unsharded) and a well-formed in-range 'i/N'."""
    assert _parse_shard("") is None and _parse_shard(None) is None
    assert _parse_shard("0/2") == (0, 2) and _parse_shard("1/2") == (1, 2)


def test_a_shard_index_outside_the_partition_is_an_empty_shard_and_prove_hard_fails():
    """shard_bounds is pure arithmetic and is NOT clamped — shard 2 of 2 over 6 problems is [6, 9),
    which slices to NOTHING. So an out-of-range index does not raise here; it stages a Kaggle
    session that would generate nothing and still write a conforming-looking quadruple. The
    partition proof is what refuses it, rather than letting the merge discover it a session later."""
    lo, hi = SP.shard_bounds(len(IDS), 2, 2)
    assert lo >= len(IDS) and IDS[lo:hi] == []
    plan = SP.build_plan(IDS, 2)
    plan.append({"id": 2, "pool_index_range": [lo, hi], "n_problems": 0,
                 "n_completions": 0, "prompt_ids": [], "prompt_ids_sha256": ""})
    with pytest.raises(SystemExit) as e:
        SP.prove(plan, IDS, CLEAN_EVAL)
    assert "[count]" in str(e.value) and "shard 2 is empty" in str(e.value)


# --- F.2 a shard whose problem set overlaps another shard ----------------------------------------

def test_partition_proof_rejects_two_shards_that_share_a_problem():
    """A problem generated twice is not a partition: its k=8 would exist in two sessions, so a pair
    built from it could compare two environments."""
    plan = SP.build_plan(IDS, 2)
    stolen = plan[0]["prompt_ids"][0]
    plan[1]["prompt_ids"] = [stolen] + plan[1]["prompt_ids"][1:]
    with pytest.raises(SystemExit) as e:
        SP.prove(plan, IDS, CLEAN_EVAL)
    msg = str(e.value)
    assert "[disjoint]" in msg or "[order]" in msg, msg
    assert "R3 SHARD PLAN FAILED" in msg


def test_prove_writes_nothing_when_it_refuses(tmp_path):
    """The partition proof is read-only by construction — a refusal cannot leave a shard_plan.json
    behind for the operator to run against."""
    plan = SP.build_plan(IDS, 2)
    plan[1]["prompt_ids"] = plan[0]["prompt_ids"][:1] + plan[1]["prompt_ids"][1:]
    before = _files(tmp_path)
    with pytest.raises(SystemExit):
        SP.prove(plan, IDS, CLEAN_EVAL)
    assert _files(tmp_path) == before


def test_overlapping_staged_shards_hard_fail_at_the_merge_and_write_nothing(tmp_path):
    """The same violation as staged ARTIFACTS: shard 1 carries one of shard 0's problems. The merge
    refuses before a byte is written, and names the shard that is out of its declared range."""
    paths = build_shards(tmp_path, IDS)
    plan = SP.build_plan(IDS, 2)
    intruder, evicted = plan[0]["prompt_ids"][0], plan[1]["prompt_ids"][0]
    p1 = paths.shard(1)["preds"]
    rows = [json.loads(ln) for ln in p1.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        if r["prompt_id"] == evicted:
            r["prompt_id"] = intruder
    p1.write_text("".join(CR.serialize(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    _refused_and_staging_untouched(paths, tmp_path, "[shard_id_set]", names_shard="shard 1")


# --- F.3 a CAND stage invoked with a problem not in the declared segment --------------------------

def test_cand_stage_carrying_a_problem_outside_its_segment_hard_fails(tmp_path):
    """The CAND staging failure this guards: SHARD=0/2 staged but the session generated a problem
    from the OTHER half (a stale selection, a hand-edited work list, a re-used artifact). Row counts
    still match, so only the planned-id-set check can catch it."""
    paths = build_shards(tmp_path, IDS)
    plan = SP.build_plan(IDS, 2)
    foreign, victim = plan[1]["prompt_ids"][-1], plan[0]["prompt_ids"][0]
    p0 = paths.shard(0)["preds"]
    rows = [json.loads(ln) for ln in p0.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        if r["prompt_id"] == victim:
            r["prompt_id"] = foreign
    p0.write_text("".join(CR.serialize(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    _refused_and_staging_untouched(paths, tmp_path, "[shard_id_set]", names_shard="shard 0")
    # and the message says WHICH ids were unplanned / planned-but-absent, not just that a set differs
    with pytest.raises(SystemExit) as e:
        MG.merge(paths, ids=IDS, eval_ids=CLEAN_EVAL)
    assert foreign in str(e.value) and victim in str(e.value)


def test_a_problem_absent_from_the_pinned_selection_hard_fails(tmp_path):
    """A problem in NEITHER shard's segment — the id is not in the 6-problem selection at all."""
    paths = build_shards(tmp_path, IDS)
    victim = SP.build_plan(IDS, 2)[0]["prompt_ids"][0]
    p0 = paths.shard(0)["preds"]
    rows = [json.loads(ln) for ln in p0.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        if r["prompt_id"] == victim:
            r["prompt_id"] = "problem_that_was_never_selected"
    p0.write_text("".join(CR.serialize(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    _refused_and_staging_untouched(paths, tmp_path, "[shard_id_set]", names_shard="shard 0")


def test_a_straddled_problem_hard_fails_because_the_boundary_is_problem_aligned(tmp_path):
    """D76 restated as a staging abort: 7 samples here, 1 there. Counts stay correct on both sides,
    so this is the check that stands between a straddled problem and a cross-environment pair."""
    paths = build_shards(tmp_path, IDS)
    p0, p1 = paths.shard(0)["preds"], paths.shard(1)["preds"]
    r0 = [json.loads(ln) for ln in p0.read_text(encoding="utf-8").splitlines()]
    r1 = [json.loads(ln) for ln in p1.read_text(encoding="utf-8").splitlines()]
    r0.append(r1.pop())
    r1.append(r0.pop(-2))
    for path, rows in ((p0, r0), (p1, r1)):
        path.write_text("".join(CR.serialize(r) + "\n" for r in rows),
                        encoding="utf-8", newline="\n")
    _refused_and_staging_untouched(paths, tmp_path, "[shard_id_set]", names_shard="shard 0")


# =================================================================================================
# STEP G — the merge's rejection of a TRUNCATED shard
# =================================================================================================

def _truncate_mid_row(path: Path) -> None:
    """Cut inside the final JSON object — a session killed while the row was being flushed."""
    raw = path.read_bytes().rstrip(b"\n")
    path.write_bytes(raw[:-20])


def test_merge_rejects_a_shard_truncated_MID_ROW_and_writes_nothing(tmp_path):
    """A killed session leaves a half-written final line. That is not a smaller pool — it is a
    truncated run, and the merge says so naming the shard FILE it could not read."""
    paths = build_shards(tmp_path, IDS)
    _truncate_mid_row(paths.shard(1)["preds"])
    _refused_and_staging_untouched(paths, tmp_path, "[read]",
                                   names_shard="r3_cand_preds.shard1.jsonl")


def test_merge_rejects_a_shard_truncated_at_a_CLEAN_ROW_BOUNDARY_and_writes_nothing(tmp_path):
    """The nastier one: the file is perfectly valid JSONL, just SHORT of its declared row count. No
    parser will complain, so only the declared-count check catches it (D77)."""
    paths = build_shards(tmp_path, IDS)
    sp = paths.shard(0)["preds"]
    kept = sp.read_text(encoding="utf-8").splitlines()[:-1]
    sp.write_text("\n".join(kept) + "\n", encoding="utf-8", newline="\n")
    _refused_and_staging_untouched(paths, tmp_path, "[shard_row_count]", names_shard="shard 0")


def test_the_clean_boundary_message_states_the_expected_arithmetic(tmp_path):
    """The operator has to be able to tell a truncated pull from a smaller pool, so the refusal
    prints n_problems x k and says a short shard is never a smaller pool."""
    paths = build_shards(tmp_path, IDS)
    sp = paths.shard(0)["preds"]
    kept = sp.read_text(encoding="utf-8").splitlines()[:-CR.K]
    sp.write_text("\n".join(kept) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(SystemExit) as e:
        MG.merge(paths, ids=IDS, eval_ids=CLEAN_EVAL)
    msg = str(e.value)
    assert f"k={CR.K}" in msg and "never a smaller pool" in msg
    assert f"expected {len(SP.build_plan(IDS, 2)[0]['prompt_ids'])} problems" in msg


def test_merge_rejects_a_shard_truncated_to_zero_rows(tmp_path):
    """Truncated to nothing is caught EARLIER — by the quadruple presence check, which treats an
    empty file as absent. Asserted so the zero case cannot fall between two guards."""
    paths = build_shards(tmp_path, IDS)
    paths.shard(1)["preds"].write_bytes(b"")
    _refused_and_staging_untouched(paths, tmp_path, "[artifacts]",
                                   names_shard="r3_cand_preds.shard1.jsonl")


def test_a_conforming_pair_of_shards_still_merges(tmp_path):
    """The positive control for both steps: every refusal above must be caused by the injected
    violation, not by the fixture. Untouched shards merge, and the merged artifact appears."""
    paths = build_shards(tmp_path, IDS)
    rep = MG.merge(paths, ids=IDS, eval_ids=CLEAN_EVAL)
    assert rep["merged"]["n_rows"] == len(IDS) * CR.K
    assert all(p.exists() for p in paths.merged.values())


def test_truncation_is_rejected_before_the_merged_artifact_is_even_opened(tmp_path):
    """D77 as a property, not an anecdote: merge once successfully, delete the outputs, then
    truncate and re-merge. If any precondition ran after a write, a stale merged file would
    reappear."""
    paths = build_shards(tmp_path, IDS)
    MG.merge(paths, ids=IDS, eval_ids=CLEAN_EVAL)
    for p in paths.merged.values():
        p.unlink()
    _truncate_mid_row(paths.shard(0)["preds"])
    _refused_and_staging_untouched(paths, tmp_path, "[read]",
                                   names_shard="r3_cand_preds.shard0.jsonl")
