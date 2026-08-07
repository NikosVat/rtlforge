"""R3-3k — the pair builder made UNION-AWARE through the ONE segment map.

Same shape R3-3h gave the ingest and R3-3j gave the grader, third repetition: `--segment` names the
verdicts, the preds AND the output names, all off r3_cand_merge.CandShardPaths, so no caller can
re-spell a path and no two surfaces can name different segments.

What these tests defend is the thing that would be silent if it broke: segment 1 alone must keep
resolving to the FROZEN pairs.jsonl / r3_pair_yield_result.json (the preserved record of a REJECTED
gate application, D91, never edited), and anything else must be refused BEFORE a byte is written.

Pure Python — no bash subprocess, because bash is unresolvable in the R0 image (D62) and a
subprocess test would have added a skip.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path

import pytest

from sft.pref import pool as poolmod

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import r3_build_pairs as R  # noqa: E402
import r3_cand_merge as MG  # noqa: E402

S1 = None                       # the map's OWN key for segment 1 — the sentinel, not a new alias
S2 = "pool_growth_01"
CONTRACT = ROOT / "docs/specs/r3_pair_yield_contract.json"
AMENDMENT = ROOT / "docs/specs/r3_pair_yield_amendment_01.json"
UNION_PAIRS = ROOT / "sft/runs/r3_pairs/pairs.union_None_pool_growth_01.jsonl"
UNION_YIELD = ROOT / "sft/runs/r3_pairs/r3_pair_yield_result.union_None_pool_growth_01.json"
STRUCK = ("DEGENERATE_MAX", "DIVERSITY_MIN_MEDIAN_DISTINCT")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# --- (a) N values, and the name is invariant to argument ORDER ----------------

def test_a_segment_is_repeatable_and_the_name_is_order_invariant():
    forward = R.pairs_for([S1, S2])
    reverse = R.pairs_for([S2, S1])
    assert {k: v.name for k, v in forward.items()} == {k: v.name for k, v in reverse.items()}
    assert forward["pairs"].name == "pairs.union_None_pool_growth_01.jsonl"
    assert forward["yield"].name == "r3_pair_yield_result.union_None_pool_growth_01.json"
    # the tag is the SORTED segment names, so a third segment cannot make order matter either
    assert R.UNION_PREFIX + "_".join(sorted([str(S1), str(S2)])) in forward["pairs"].name


def test_a_the_cli_parses_repeated_segment_flags():
    """argparse must APPEND, not overwrite — one --segment winning silently is the whole hazard."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", action="append", dest="segments", default=None)
    got = ap.parse_args(["--segment", "None", "--segment", S2]).segments
    assert got == ["None", S2]
    assert [R.segment_key(s) for s in got] == [S1, S2]


def test_a_duplicate_segments_collapse():
    assert R.pairs_for([S1, S1])["pairs"].name == R.PAIRS_NAME


# --- (b) a union resolution may NEVER land on the frozen names ----------------

def test_b_no_multi_segment_resolution_reaches_the_frozen_names():
    for segs in ([S1, S2], [S2, S1], [S2]):
        out = R.pairs_for(segs)
        assert out["pairs"].name != R.PAIRS_NAME, segs
        assert out["yield"].name != R.YIELD_NAME, segs
        assert out["receipt"].name != R.RECEIPT_NAME, segs


def test_b_the_guard_refuses_a_frozen_collision_outright():
    """The property above is what holds today; THIS is the assert that holds if the naming rule is
    ever changed. Hand it a resolution that collides and it must refuse."""
    base = R.pairs_for([S1])                       # exactly the frozen triple
    with pytest.raises(SystemExit) as e:
        R.refuse_frozen_collision([S1, S2], base)
    msg = str(e.value)
    assert R.PAIRS_NAME in msg and "REFUSED" in msg
    assert "D91" in msg
    # ...and it stays silent for segment 1 alone, which is ALLOWED to own those names
    R.refuse_frozen_collision([S1], base)


# --- (c) an unknown segment REFUSES rather than defaulting --------------------

def test_c_an_unknown_segment_refuses_and_names_the_known_ones():
    for bad in ("pool_growth_02", "segment1", ""):
        with pytest.raises(SystemExit) as e:
            R.pairs_for([bad])
        assert "not a known candidate segment" in str(e.value), bad
    with pytest.raises(SystemExit):
        R.inputs_for("nope")


def test_c_segment_key_only_maps_the_maps_own_spelling():
    assert R.segment_key("None") is S1
    assert R.segment_key(S2) == S2
    assert R.segment_key("none") == "none"        # NOT the sentinel — and therefore unknown
    with pytest.raises(SystemExit):
        R.pairs_for([R.segment_key("none")])


# --- (d) segment 1 alone resolves to the two FROZEN names --------------------

def test_d_segment_1_alone_resolves_to_the_frozen_names():
    out = R.pairs_for([S1])
    assert out["pairs"].name == R.PAIRS_NAME == "pairs.jsonl"
    assert out["yield"].name == R.YIELD_NAME == "r3_pair_yield_result.json"
    assert out["receipt"].name == R.RECEIPT_NAME == "pair_build_receipt.json"
    # the default (no --segment at all) is the same resolution
    assert R.pairs_for([None]) == out
    assert out["pairs"] == ROOT / "sft/runs/r3_pairs/pairs.jsonl"


def test_d_inputs_come_from_the_map_slots_not_from_literals():
    for seg in (S1, S2):
        v, p = R.inputs_for(seg)
        assert v == MG.CandShardPaths(ROOT, segment=seg).graded["verdicts"]
        assert p == MG.CandShardPaths(ROOT, segment=seg).merged["preds"]
        assert v.exists() and p.exists(), seg


def test_d_out_root_moves_the_whole_tree_outside_the_repo(tmp_path):
    out = R.pairs_for([S1, S2], out_root=tmp_path)
    for p in out.values():
        assert tmp_path in p.parents, p
        assert ROOT not in p.parents
    # the NAMES are unchanged by the relocation — only the root moves
    assert out["pairs"].name == R.pairs_for([S1, S2])["pairs"].name


# --- (e) no sft/runs literal in the resolution path --------------------------

def test_e_no_sft_runs_literal_in_the_resolution_path():
    """Line 46 used to be `VERDICTS = ROOT / "sft/runs/r3_pairs/verdicts.jsonl"`. Every input and
    every output now comes off the map; the only surviving mention may be prose."""
    hits = []
    for n, line in enumerate((ROOT / "scripts/r3_build_pairs.py")
                             .read_text(encoding="utf-8").splitlines(), 1):
        if "sft/runs" in line and not line.lstrip().startswith("#"):
            hits.append(f"{n}: {line.strip()}")
    assert hits == [], hits
    for gone in ("VERDICTS", "PREDS", "OUT_DIR"):
        assert not hasattr(R, gone), f"{gone} is still a module-level path source"


# --- (f) the constants, and the two STRUCK keys ------------------------------

def test_f_templated_seq_cap_is_the_literal_035():
    assert poolmod.TEMPLATED_SEQ_CAP == 0.35


def test_f_the_gate_is_exactly_two_criteria_at_100_and_20():
    criteria = json.loads(AMENDMENT.read_text(encoding="utf-8"))["ruling_2_criteria"]
    assert criteria["gating_criteria"] == {"YIELD_MIN_PAIRS": 100, "YIELD_MIN_PROBLEMS": 20}
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert contract["YIELD_MIN_PAIRS"] == 100 and contract["YIELD_MIN_PROBLEMS"] == 20
    assert sorted(criteria["struck_from_gating"]) == sorted(STRUCK)


def test_f_the_struck_keys_appear_nowhere_in_the_gating_path():
    """They may be NAMED as struck (that is the record). What they may never be is a criterion:
    nothing in apply_gate's own logic may mention them."""
    src = inspect.getsource(R.apply_gate).replace(R.apply_gate.__doc__, "")   # prose is not logic
    body = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
    for key in STRUCK:
        assert key not in body, f"{key} reached apply_gate's logic"

    result = json.loads(UNION_YIELD.read_text(encoding="utf-8"))
    assert set(result["gating_criteria"]) == {"YIELD_MIN_PAIRS", "YIELD_MIN_PROBLEMS"}
    assert sorted(result["struck_from_gating"]) == sorted(STRUCK)
    for key in STRUCK:
        assert key not in result["gating_criteria"]


# --- the committed union artifact (assert, never skip) -----------------------

def test_the_union_artifact_is_the_106_problem_rebuild():
    pairs = _jsonl(UNION_PAIRS)
    assert len(pairs) == 183
    seg2 = {r["problem_id"] for r in
            _jsonl(ROOT / "sft/runs/r3_pool_growth/verdicts.pool_growth_01.jsonl")}
    assert len(seg2) == 24
    assert sum(1 for p in pairs if p["problem_id"] in seg2) == 64
    assert len({p["problem_id"] for p in pairs}) == 67
    seq = sum(1 for p in pairs if p["source"] == "templated_seq")
    assert seq / len(pairs) <= poolmod.TEMPLATED_SEQ_CAP


def test_the_gate_admitted_on_its_two_criteria_only():
    result = json.loads(UNION_YIELD.read_text(encoding="utf-8"))
    assert result["gating_criteria"]["YIELD_MIN_PAIRS"] == {
        "threshold": 100, "observed": 183, "pass": True}
    assert result["gating_criteria"]["YIELD_MIN_PROBLEMS"] == {
        "threshold": 20, "observed": 67, "pass": True}
    assert result["admitted"] is True


def test_the_frozen_84_pair_artifact_is_untouched():
    """D91: the 84-pair set and its REJECT are the preserved record of a rejected gate application.
    This unit rebuilt ALONGSIDE them, never over them."""
    for rel, want in (("sft/runs/r3_pairs/pairs.jsonl",
                       "575ad17f0e39255b6035f936e83992a924fade261b260097300b77b83a3879d9"),
                      ("sft/runs/r3_pairs/r3_pair_yield_result.json",
                       "ce9056b75f0891d06011e5015854f0c3f82ae04772fa54ae0ecb4043c250504e")):
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert got == want, f"{rel} moved: {got[:12]}.. != {want[:12]}.."
    old = json.loads((ROOT / "sft/runs/r3_pairs/r3_pair_yield_result.json")
                     .read_text(encoding="utf-8"))
    assert old["admitted"] is False and old["gating_criteria"]["YIELD_MIN_PAIRS"]["observed"] == 84
