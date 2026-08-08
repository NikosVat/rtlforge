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
import math
import sys
from pathlib import Path

import pytest

from sft.pref import build_pairs as BP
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


# --- (g)(h)(i) R3-3m — the seq cap's PREFIX behaviour, pinned as an invariant ---
#
# D99: the observed nesting (|old & new| = 84, |old \ new| = 0) is not contamination — the allowance
# floor(0.35/0.65 * n_orig) is monotone in n_orig and _apply_seq_cap takes a PREFIX of a fixed
# deterministic order, so old <= new is FORCED. Monotone stability under union is what we want (a
# new segment may add admitted pairs, never silently retract one), so it is promoted from accident
# to tested invariant here. These tests pin the behaviour; they change no code and no cap.

def _pair(pid: str, source: str, ci: int = 0, ri: int = 1) -> dict:
    """The only keys _apply_seq_cap reads: source, and the three sort-key fields."""
    return {"prompt_id": pid, "source": source,
            "chosen": {"candidate_idx": ci}, "rejected": {"candidate_idx": ri}}


def _seq_list(n: int) -> list[dict]:
    # REVERSED on purpose: if the cap ever stopped sorting, a prefix of THIS list would differ.
    return [_pair(f"seq{i:03d}", "templated_seq") for i in range(n)][::-1]


def _kept_seq(n_orig: int, seq: list[dict]) -> tuple[list[dict], dict]:
    kept, info = BP._apply_seq_cap([_pair(f"orig{i:03d}", "original") for i in range(n_orig)]
                                   + list(seq))
    return [p for p in kept if p["source"] == "templated_seq"], info


def _ids(pairs: list[dict]) -> list[tuple]:
    return [(p["prompt_id"], p["chosen"]["candidate_idx"], p["rejected"]["candidate_idx"])
            for p in pairs]


def test_g_the_seq_cap_keeps_a_PREFIX_and_55_is_the_prefix_of_119():
    """The exact D99 arithmetic: n_orig 55 -> 119 moved the allowance 29 -> 64, and the 29 are the
    first 29 of the 64. Same seq candidate list on both sides."""
    seq = _seq_list(200)
    kept55, info55 = _kept_seq(55, seq)
    kept119, info119 = _kept_seq(119, seq)
    assert info55["max_templated_seq_allowed"] == 29
    assert info119["max_templated_seq_allowed"] == 64
    assert len(kept55) == 29 and len(kept119) == 64
    assert _ids(kept55) == _ids(kept119)[:29]
    # ...and the allowance is exactly the formula, off the SAME constant the build uses
    cap = poolmod.TEMPLATED_SEQ_CAP
    for n_orig, want in ((55, 29), (119, 64)):
        assert int(math.floor(cap / (1 - cap) * n_orig)) == want


def test_h_the_cap_is_monotone_under_a_growing_original_count():
    """A larger n_orig may ADD seq pairs; it may never retract one. This is the property that makes
    a union rebuild safe, and the reason D91's non-nesting prediction could not have held."""
    seq = _seq_list(200)
    ns = [0, 1, 13, 55, 56, 80, 119, 120, 371]
    for i, n in enumerate(ns):
        base, base_info = _kept_seq(n, seq)
        for m in ns[i:]:
            grown, grown_info = _kept_seq(m, seq)
            assert set(_ids(base)) <= set(_ids(grown)), (n, m)
            assert grown_info["max_templated_seq_allowed"] >= base_info["max_templated_seq_allowed"]
            assert _ids(base) == _ids(grown)[:len(base)]      # prefix, not merely a subset


def test_h_the_prefix_is_the_sorted_order_not_the_input_order():
    """The selection is SORT ORDER ALONE (D99). Shuffling the input cannot change which pairs
    survive — if it could, the cap would be selecting on arrival order."""
    seq = _seq_list(200)
    assert _ids(_kept_seq(119, seq)[0]) == _ids(_kept_seq(119, sorted(seq, key=str))[0])
    assert _ids(_kept_seq(119, seq)[0]) == sorted(_ids(seq))[:64]


def test_i_argument_order_cannot_change_the_pairs_the_receipt_or_the_yield(tmp_path):
    """R3-3k's test_a pins the NAME's order-invariance. This pins the BYTES: the whole build, run
    under opposite --segment orders into two roots, must agree on all three artifacts. That is the
    surface the R3-3k order-dependence actually broke (pairs agreed; receipt and yield did not)."""
    fwd, rev = tmp_path / "fwd", tmp_path / "rev"
    R.run(segments=[S1, S2], out_root=fwd)
    R.run(segments=[S2, S1], out_root=rev)
    out_f, out_r = R.pairs_for([S1, S2], out_root=fwd), R.pairs_for([S2, S1], out_root=rev)
    for kind in ("pairs", "receipt", "yield"):
        assert out_f[kind].read_bytes() == out_r[kind].read_bytes(), f"{kind} differs by order"
    # and the forward pass reproduces the PROMOTED union pairs byte-for-byte
    assert out_f["pairs"].read_bytes() == UNION_PAIRS.read_bytes()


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
