"""R3-3f — the SEGMENT wiring: the pull-back collision, and the staging flag that bakes a segment.

TWO THINGS ARE PROVED HERE.

1. NAMESPACING (scripts/r3_cand_merge.py). Segment 2 pulls back the same four artifact kinds as
   segment 1. Before this unit they carried the SAME repo-side names, so running the HUMAN ACTION
   checklist for pool_growth_01 would have written over the segment-1 half whose sha256 pairs.jsonl,
   verdicts.jsonl and the ingest receipt all record. segment=None must still produce segment 1's
   four names EXACTLY — the namespacing is worthless if it silently moved segment 1 too.

2. STAGING (sft/kaggle/build_and_push.sh). Asserted by READING the script, not by running it: D62
   leaves bash unresolvable in the hermetic image, so a subprocess test would SKIP there and a
   skipped guard is a guard nobody has. The bash paths themselves were exercised by hand and the
   output is in the R3-3f RESULTS block; what must never drift silently is asserted here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import json  # noqa: E402

import r3_cand_merge as MG  # noqa: E402
import r3_shard_plan as SP  # noqa: E402

SEGMENT = "pool_growth_01"
PUSH_SH = ROOT / "sft/kaggle/build_and_push.sh"

# Segment 1's four per-shard names, spelled out rather than derived from the code under test — a
# derived expectation would move with the bug.
SEG1_SHARD0 = {
    "preds": "sft/data/r3_cand_preds.shard0.jsonl",
    "env": "sft/runs/r3_cand/cand_env.shard0.json",
    "banner": "sft/runs/r3_cand/cand_banner.shard0.txt",
    "pip_freeze": "sft/runs/r3_cand/cand_pip_freeze.shard0.txt",
}


def _rel(paths: dict[str, Path], root: Path) -> dict[str, str]:
    return {k: p.relative_to(root).as_posix() for k, p in paths.items()}


def test_segment_none_reproduces_segment_1_names_exactly(tmp_path):
    p = MG.CandShardPaths(tmp_path, 2)
    assert _rel(p.shard(0), tmp_path) == SEG1_SHARD0
    assert _rel(p.shard(1), tmp_path) == {k: v.replace("shard0", "shard1")
                                          for k, v in SEG1_SHARD0.items()}
    assert _rel(p.merged, tmp_path) == {
        "preds": "sft/data/r3_cand_preds.jsonl",
        "env": "sft/runs/r3_cand/cand_env.json",
        "banner": "sft/runs/r3_cand/cand_banner.txt",
        "pip_freeze": "sft/runs/r3_cand/cand_pip_freeze.txt",
        "report": "sft/runs/r3_cand/merge_report.json",
    }


def test_the_segment_argument_and_the_field_agree(tmp_path):
    """shard(i, segment=...) and CandShardPaths(segment=...) are the same switch, so a caller
    cannot get one namespacing and the merge another."""
    assert MG.CandShardPaths(tmp_path, 2).shard(0, SEGMENT) == \
        MG.CandShardPaths(tmp_path, 2, SEGMENT).shard(0)


@pytest.mark.parametrize("i", [0, 1])
def test_segment_2_collides_with_none_of_segment_1(tmp_path, i):
    seg1 = MG.CandShardPaths(tmp_path, 2)
    seg2 = MG.CandShardPaths(tmp_path, 2, SEGMENT)

    seg1_all = {p for j in (0, 1) for p in seg1.shard(j).values()} | set(seg1.merged.values())
    seg2_shard = seg2.shard(i)

    assert set(seg2_shard) == set(SEG1_SHARD0), "the four artifact KINDS must not change"
    assert not (set(seg2_shard.values()) & seg1_all), "segment 2 lands on a segment-1 path"
    assert not (set(seg2.merged.values()) & seg1_all), "the MERGED targets collide"
    for kind, p in seg2_shard.items():
        rel = p.relative_to(tmp_path).as_posix()
        assert rel.startswith(MG.SEGMENT_DIR + "/"), f"{kind} is not under the segment dir: {rel}"
        assert f".{SEGMENT}.shard{i}." in rel, f"{kind} is not segment-namespaced: {rel}"


def test_the_two_segments_disagree_on_every_single_path(tmp_path):
    seg1, seg2 = MG.CandShardPaths(tmp_path, 2), MG.CandShardPaths(tmp_path, 2, SEGMENT)
    for i in (0, 1):
        for kind in SEG1_SHARD0:
            assert seg1.shard(i)[kind] != seg2.shard(i)[kind], kind
    for kind in seg1.merged:
        assert seg1.merged[kind] != seg2.merged[kind], kind


def test_the_overwrite_guard_fires_before_anything_is_written(tmp_path):
    """A merged destination that already exists is a REFUSAL, not a rewrite — and the refusal must
    happen before the write loop, so the pre-existing bytes survive verbatim."""
    paths = MG.CandShardPaths(tmp_path, 2, SEGMENT)
    victim = paths.merged["preds"]
    victim.parent.mkdir(parents=True, exist_ok=True)
    victim.write_text("PRECIOUS\n", encoding="utf-8")

    with pytest.raises(MG.CandMergeError) as e:
        MG.merge(paths, ids=["a"], eval_ids=[])
    msg = str(e.value)
    assert "destination_exists" in msg
    assert victim.name in msg
    assert victim.read_text(encoding="utf-8") == "PRECIOUS\n", "the guard overwrote what it guards"
    # And nothing else was created alongside it.
    assert not paths.merged["report"].exists()


def test_segment_1_paths_are_guarded_too(tmp_path):
    """The guard is not a segment-2 feature. Re-running the UNSEGMENTED merge over an existing
    sft/data/r3_cand_preds.jsonl must refuse just as loudly — that file is the frozen 656-row pool.
    """
    paths = MG.CandShardPaths(tmp_path, 2)
    victim = paths.merged["preds"]
    victim.parent.mkdir(parents=True, exist_ok=True)
    victim.write_text("656 ROWS\n", encoding="utf-8")
    with pytest.raises(MG.CandMergeError) as e:
        MG.merge(paths, ids=["a"], eval_ids=[])
    assert "destination_exists" in str(e.value)
    assert victim.read_text(encoding="utf-8") == "656 ROWS\n"


# --- R3-3g: the id set is NAMED, never inherited -------------------------------------------------
# The papercut this closes: merge() defaulted `ids` to segment 1's 82, so `--segment pool_growth_01`
# namespaced the PATHS while the shape checks still described the other segment's pool. It hard-
# failed on shard shape rather than producing a wrong pool — but the two GPU sessions it sits behind
# are unrecoverable, and a caller must not be able to reach that failure by omission.

# main()'s return shape, so the CLI can be driven without a merge running.
FAKE_REPORT = {
    "merged": {"n_rows": 0, "n_problems": 0, "k": 8, "run_id": "merge:fake"},
    "shards": [],
    "parity": {"env_keys": [], "row_keys": [], "pip_freeze_packages": 0},
}


def test_merge_refuses_when_no_id_set_is_named(tmp_path):
    with pytest.raises(MG.CandMergeError) as e:
        MG.merge(MG.CandShardPaths(tmp_path, 2, SEGMENT))
    msg = str(e.value)
    assert "ids_unspecified" in msg
    # BOTH segments are named, so the message tells the operator what to pass, not just what broke.
    assert "sft/data/r3_cand_selected_ids.json" in msg
    assert "sft/data/r3_pool_growth_01_selected_ids.json" in msg
    assert SEGMENT in msg


def test_each_segment_resolves_to_its_own_pinned_id_list():
    seg1, seg2 = MG.segment_ids(None), MG.segment_ids(SEGMENT)
    assert len(seg1) == 82, "segment 1 must still resolve to the 82"
    assert len(seg2) == 24, "pool_growth_01 must resolve to the 24"
    assert not set(seg1) & set(seg2), "the segments are disjoint (D90)"
    assert seg1 == SP.selected_ids(), "segment 1 is the same list the shard plan reads"
    pinned = json.loads(MG.SEGMENT_SELECTIONS[SEGMENT].read_text(encoding="utf-8"))
    assert seg2 == pinned["ids"], "the 24 must come back in the PINNED partition order"


def test_an_unknown_segment_is_refused_not_defaulted():
    with pytest.raises(MG.CandMergeError) as e:
        MG.segment_ids("pool_growth_02")
    assert "not a known candidate segment" in str(e.value)


def test_the_cli_names_the_same_segment_for_paths_and_ids(monkeypatch):
    """--segment must reach BOTH surfaces. One word, one segment, or the guarantee is half a
    guarantee."""
    seen = {}

    def spy(paths, *, ids, eval_ids=None):
        seen.update(paths_segment=paths.segment, ids=ids)
        return FAKE_REPORT

    monkeypatch.setattr(MG, "merge", spy)
    MG.main(["--segment", SEGMENT])
    assert seen == {"paths_segment": SEGMENT, "ids": SEGMENT}
    seen.clear()
    MG.main([])
    assert seen == {"paths_segment": None, "ids": None}, "the segment-1 call site still names it"


# --- the staging flag (read, never run — see the module docstring) ------------------------------

def test_the_kernel_carries_exactly_one_segment_marker():
    src = (ROOT / "sft/kaggle/kernel_r3_cand.py").read_text(encoding="utf-8")
    assert src.count("SEGMENT_FLAG_LINE") == 1
    assert 'SELECTED_NAME = "r3_cand_selected_ids.json"  # SEGMENT_FLAG_LINE' in src, \
        "the in-repo DEFAULT must stay segment 1 — an unstaged kernel is unchanged behaviour (D94)"


def test_the_staging_script_bakes_asserts_and_reads_back_the_segment():
    sh = PUSH_SH.read_text(encoding="utf-8")
    assert "assert_one_marker SEGMENT_FLAG_LINE" in sh, "the marker is not asserted (exit 3 path)"
    assert "assert_readback SEGMENT_FLAG_LINE" in sh, "the staged line is not read back"
    assert "r3_pool_growth_01_selected_ids.json" in sh, "pool_growth_01 resolves to no artifact"
    assert SEGMENT + ")" in sh, "pool_growth_01 is not a recognised SEGMENT value"
    # An unknown segment and an absent artifact both exit non-zero.
    assert "is not a known segment" in sh
    assert "NOT in the assembled" in sh
    # The banner names all three things the operator checks the run against.
    assert "[push] SEGMENT=" in sh and "SELECTED_NAME=" in sh and "problems this session" in sh
    # And SEGMENT_FLAG_LINE joins the "what will run" grep, so a push always prints what it baked.
    assert "SHARD_FLAG_LINE\\|SEGMENT_FLAG_LINE" in sh


def test_the_segment_2_ids_artifact_ships_in_the_payload():
    """The one failure this cannot catch at staging time is the one that costs a GPU session: the
    kernel opening a name the payload does not carry."""
    src = (ROOT / "sft/kaggle/payload.py").read_text(encoding="utf-8")
    assert '("sft/data/r3_pool_growth_01_selected_ids.json", ' \
           '"r3_pool_growth_01_selected_ids.json")' in src
    manifest = (ROOT / "sft/kaggle/payload_manifest.json").read_text(encoding="utf-8")
    assert '"dst": "r3_pool_growth_01_selected_ids.json"' in manifest
    assert '"dst": "r3_cand_selected_ids.json"' in manifest, "segment 1 must still ship"
