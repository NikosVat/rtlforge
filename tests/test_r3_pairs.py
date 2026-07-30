"""R3 STEP 3 — preference-pair construction machinery (host-only, no GPU, no yosys).

Drives sft.pref.build_pairs on the committed pre-graded fixtures and locks the
composite score, the pairing rules, the <=35% templated_seq cap, the no-signal drop,
the reported thesis numbers, and idempotency. Also exercises the hermetic-verify wiring
with a monkeypatched verifier so the grade path is covered without iverilog/yosys.
Part of the docker unit gate (scripts/unit_gate.sh).
"""
import json

from sft.pref import build_pairs as B
from sft.pref import pool as P

FIX = str(B.FIXTURE_CANDS)


def _sig(rung, synth=False, latch=False):
    return {"compiles": rung >= 1, "simulates": rung >= 2, "tests_passed": rung >= 3,
            "synthesizes": synth, "latches_inferred": latch}


# --- composite score (DECISIONS-locked lexicographic order) ------------------

def test_composite_rung_dominates_then_synth_then_latch():
    assert B.rung(_sig(3)) == 3 and B.rung(_sig(2)) == 2
    assert B.rung(_sig(1)) == 1 and B.rung(_sig(0)) == 0
    # rung dominates: a rung-2 with no synth still beats a rung-1 with synth
    assert B.composite(_sig(2, synth=False)) > B.composite(_sig(1, synth=True))
    # synth breaks a rung tie; latch is the last tiebreak (no-latch wins)
    assert B.composite(_sig(2, synth=True)) > B.composite(_sig(2, synth=False))
    assert B.composite(_sig(3, synth=True, latch=False)) > B.composite(_sig(3, synth=True, latch=True))


# --- pairing on the fixtures -------------------------------------------------

def test_build_pairs_headline(tmp_path):
    rep = B.build(FIX, tmp_path / "p.jsonl", seed=B.SEED)
    assert rep["pair_count"] == 9
    assert rep["per_source"] == {"original": 6, "templated_seq": 3}
    assert rep["prompts_dropped_no_signal"] == 1          # oai21: all candidates equal
    # every pair strictly separates chosen from rejected on the composite
    pairs = [json.loads(l) for l in (tmp_path / "p.jsonl").read_text().splitlines()]
    for p in pairs:
        assert p["chosen"]["composite"] > p["rejected"]["composite"]


def test_cap_per_prompt_and_templated_seq_cap(tmp_path):
    rep = B.build(FIX, tmp_path / "p.jsonl", seed=B.SEED)
    # <=4 pairs per prompt
    assert all(int(k) <= 4 for k in rep["per_prompt_pair_distribution"])
    # templated_seq capped to <=35% of FINAL pairs, and the cap actually bit
    assert rep["templated_seq_share"] <= P.TEMPLATED_SEQ_CAP
    cap = rep["templated_seq_cap"]
    assert cap["applied"] and cap["pre_cap_templated_seq"] == 6 and cap["post_cap_templated_seq"] == 3


def test_adjacent_pairs_retained_and_thesis_numbers(tmp_path):
    rep = B.build(FIX, tmp_path / "p.jsonl", seed=B.SEED)
    adj = rep["adjacent_vs_distant"]
    assert adj["adjacent"] >= 1 and adj["distant"] >= 1      # both kinds present
    assert adj["same_rung"] == 2                             # synth-only + latch-penalty ties
    # THE argument: pairs from prompts where NO candidate reached tests_passed
    assert rep["pairs_from_no_pass_prompts"] == 2
    # rung-transition histogram includes an adjacent step (e.g. 2->1) and a distant one (3->0)
    assert rep["rung_transition_histogram"]["2->1"] >= 1
    assert rep["rung_transition_histogram"]["3->0"] >= 1


def test_idempotent_byte_identical(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    B.build(FIX, a, seed=B.SEED)
    B.build(FIX, b, seed=B.SEED)
    assert a.read_bytes() == b.read_bytes()


def test_overlap_guard_runs_and_passes(tmp_path):
    rep = B.build(FIX, tmp_path / "p.jsonl", seed=B.SEED)
    assert rep["overlap_guard"]["ok"] and rep["overlap_guard"]["exact_duplicate_count"] == 0


# --- hermetic-verify wiring (candidate lacking `signals` gets graded) --------

def test_verify_path_grades_ungraded_candidate(tmp_path, monkeypatch):
    raw = tmp_path / "raw.jsonl"
    with raw.open("w", encoding="utf-8") as f:
        for i, rg in enumerate((3, 0)):        # a pass and a fail, no `signals` field
            f.write(json.dumps({"prompt_id": "nand3", "candidate_idx": i, "seed": B.SEED,
                                "completion": f"```verilog\nmodule m{i}; endmodule\n```",
                                "source": "original", "family": "combinational"}) + "\n")
    graded = {0: _sig(3, synth=True), 1: _sig(0)}
    monkeypatch.setattr(B, "verify_signals",
                        lambda cand, pool_by_id, **k: graded[cand["candidate_idx"]])
    rep = B.build(str(raw), tmp_path / "p.jsonl", seed=B.SEED, verify=True)
    assert rep["pair_count"] == 1                # one strictly-separated pair, verifier-graded
    pair = json.loads((tmp_path / "p.jsonl").read_text().splitlines()[0])
    assert pair["chosen"]["rung"] == 3 and pair["rejected"]["rung"] == 0


def test_no_verify_refuses_ungraded(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({"prompt_id": "nand3", "candidate_idx": 0, "seed": B.SEED,
                               "completion": "x", "source": "original"}) + "\n", encoding="utf-8")
    import pytest
    with pytest.raises(SystemExit, match="lack `signals`"):
        B.build(str(raw), tmp_path / "p.jsonl", seed=B.SEED, verify=False)
