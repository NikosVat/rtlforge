"""R3-3c — the pair build, asserted against the PRE-REGISTERED ruling.

The ruling (docs/specs/r3_pair_yield_amendment_01.json, pinned as the 9th entry of the candidate
byte-freeze registry BEFORE a single pair existed) says D33 governs: strictly-different composite
over the lexicographic ladder, ties dropped, <=4 pairs per prompt, adjacent-rung pairs RETAINED.
sft/pref/build_pairs.py already implements exactly that and is consumed UNMODIFIED, so these tests
assert the RULE as it reaches the artifact — through scripts/r3_build_pairs.py, the thin adapter —
rather than re-testing build_pairs' internals (tests/test_r3_pairs.py already locks those).

T1-T8 run on small hand-built candidate sets. They use REAL pool problem ids (originals, which carry
an inline testbench) so the pool join and the structural ingest guard are exercised for real, but
every completion and every signal is synthetic — no candidate of the real run is involved.
T9-T11 assert on the committed artifact itself and never skip.

stdlib + repo only: no network, no GPU, no verifier tools. Runs in the R0 image, hence no host_only.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

from sft.kaggle import cand_rows as CR
from sft.pref import build_pairs as B
from sft.pref import pool as P
from sft.r3_config import R3_ARM_LOAD_CONFIG

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import r3_build_pairs as R  # noqa: E402

RUN_ID = "beef1234-0000-4000-8000-abcdefabcdef"
PAIRS = ROOT / "sft/runs/r3_pairs/pairs.jsonl"

# A PASS x FAIL pairing path, at grep level: a product of a pass-ish and a fail-ish name, in either
# order, spelled with `*` or with the prose ` x `. The rejected rule cannot be implemented without
# one of these forms, and neither may exist anywhere under sft/ or scripts/ (amendment ruling 1).
PRODUCT_RE = re.compile(r"\bpass\w*\s*\*\s*\w*fail|\bfail\w*\s*\*\s*\w*pass"
                        r"|\bpass\w*\s+x\s+\w*fail|\bfail\w*\s+x\s+\w*pass", re.I)


# --- fixtures ----------------------------------------------------------------

def _originals(n: int) -> list[dict]:
    """The first n `original` pool entries — real ids, inline testbench, no seqgen rebuild."""
    originals = [p for p in P.resolve_pool() if p["source"] == "original"]
    assert len(originals) >= n, f"pool has only {len(originals)} originals, need {n}"
    return originals[:n]


def _sig(rung: int, *, synthesizes: bool = True, latches: bool = False) -> dict:
    """A signal dict landing on a chosen ladder rung. rung 3=tests_passed .. 0=fails."""
    return {"compiles": rung >= 1, "simulates": rung >= 2, "tests_passed": rung >= 3,
            "synthesizes": synthesizes, "latches_inferred": latches}


def _fixture(tmp_path, spec: dict, *, same_completion: bool = False):
    """spec: {pool task_id: [signals, ...]}. Writes a preds file (rows built by the WRITER's own
    cand_rows.cand_row, not hand-assembled) and the matching verdicts file. Returns both paths."""
    src = {p["task_id"]: p for p in P.resolve_pool()}
    tmp_path.mkdir(parents=True, exist_ok=True)
    preds, verdicts = [], []
    for pid, sigs in spec.items():
        for idx, sig in enumerate(sigs):
            completion = ("```verilog\nmodule m; endmodule\n```" if same_completion else
                          f"```verilog\n// {pid} {idx}\nmodule m; endmodule\n```")
            preds.append(CR.cand_row(
                prompt_id=pid, candidate_idx=idx, completion=completion,
                source=src[pid]["source"], family=src[pid].get("family", "unknown"),
                run_id=RUN_ID, load_config=R3_ARM_LOAD_CONFIG))
            verdicts.append({
                "problem_id": pid, "sample_idx": idx,
                "shard_run_id": RUN_ID, "verdict": "PASS" if sig["tests_passed"] else "FAIL",
                "verifier_exit": 0 if sig["tests_passed"] else 1,
                "completion_sha256": hashlib.sha256(completion.encode("utf-8")).hexdigest(),
                "abstained": False, "signals": sig, "error": None})
    ppath = tmp_path / "preds.jsonl"
    vpath = tmp_path / "verdicts.jsonl"
    ppath.write_text("".join(CR.serialize(r) + "\n" for r in preds), encoding="utf-8", newline="\n")
    vpath.write_text("".join(json.dumps(v, sort_keys=True) + "\n" for v in verdicts),
                     encoding="utf-8", newline="\n")
    return vpath, ppath


def _run(tmp_path, spec, out=None, paths=None, **kw):
    vpath, ppath = paths or _fixture(tmp_path, spec, **kw)
    out_dir = out or (tmp_path / "out")
    receipt = R.run(vpath, ppath, out_dir,
                    verdicts_sha=R.sha_bin(vpath), preds_sha=R.sha_bin(ppath))
    rows = [json.loads(ln) for ln in
            (out_dir / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    return receipt, rows


def _lex(row, side):
    return tuple(row[f"{side}_composite"])


# --- T1-T8: the rule, on synthetic candidate sets -----------------------------

def test_t1_only_strictly_different_composites_pair(tmp_path):
    """A tie yields NOTHING; the same set with one composite moved yields a pair."""
    a, b = _originals(2)
    receipt, rows = _run(tmp_path / "tied", {a["task_id"]: [_sig(1) for _ in range(4)]})
    assert rows == []
    assert receipt["report_only"]["tie_dropped_prompt_count"] == 1

    receipt2, rows2 = _run(tmp_path / "split",
                           {b["task_id"]: [_sig(1), _sig(1), _sig(3), _sig(1)]})
    assert len(rows2) == 1
    assert receipt2["report_only"]["tie_dropped_prompt_count"] == 0


def test_t2_chosen_composite_beats_rejected_on_the_ladder(tmp_path):
    """Lexicographic (rung, synthesizes, no-latch): chosen is STRICTLY greater, every pair."""
    a, = _originals(1)
    spec = {a["task_id"]: [_sig(3), _sig(2), _sig(2, synthesizes=False), _sig(1),
                           _sig(1, latches=True), _sig(0), _sig(0), _sig(3)]}
    _, rows = _run(tmp_path, spec)
    assert rows
    for r in rows:
        assert _lex(r, "chosen") > _lex(r, "rejected"), r


def test_t3_at_most_four_pairs_per_problem(tmp_path):
    """Six distinct composites offer 15 pairs; the cap admits 4 and the receipt counts the rest."""
    a, = _originals(1)
    spec = {a["task_id"]: [_sig(3), _sig(3, synthesizes=False), _sig(2), _sig(2, latches=True),
                           _sig(1), _sig(0), _sig(0), _sig(1)]}
    receipt, rows = _run(tmp_path, spec)
    assert len(rows) == 4
    assert receipt["pre_cap_pair_count"] == 15
    assert receipt["report_only"]["cap_dropped_pair_count"] == 11


def test_t4_adjacent_rung_pairs_are_retained(tmp_path):
    """The whole thesis mechanism: partial progress (2 vs 1) is a preference signal, not noise."""
    a, = _originals(1)
    receipt, rows = _run(tmp_path, {a["task_id"]: [_sig(2), _sig(1)]})
    assert len(rows) == 1
    assert rows[0]["rung_delta"] == 1 and rows[0]["kind"] == "adjacent"
    assert receipt["report_only"]["adjacent_rung_pair_count"] == 1


def test_t5_a_problem_with_no_pass_still_yields_pairs(tmp_path):
    """The 29 zero-PASS problems are the both_fail tail R3 exists to reach — they must contribute."""
    a, = _originals(1)
    receipt, rows = _run(tmp_path, {a["task_id"]: [_sig(2), _sig(1), _sig(0), _sig(0)]})
    assert rows, "a problem where NO candidate reached tests_passed produced no pairs"
    assert all(r["prompt_has_pass"] is False for r in rows)
    assert receipt["report_only"]["both_fail_problem_count"] == 1


def test_t6_sides_are_distinct_candidates_of_the_same_problem(tmp_path):
    a, b = _originals(2)
    _, rows = _run(tmp_path, {a["task_id"]: [_sig(3), _sig(1), _sig(0)],
                              b["task_id"]: [_sig(2), _sig(0)]})
    assert rows
    for r in rows:
        assert r["chosen_id"] != r["rejected_id"]
        assert r["chosen_id"].startswith(r["problem_id"] + "#")
        assert r["rejected_id"].startswith(r["problem_id"] + "#")


def test_t7_the_runner_is_byte_idempotent(tmp_path):
    a, = _originals(1)
    paths = _fixture(tmp_path, {a["task_id"]: [_sig(3), _sig(2), _sig(1), _sig(0)]})
    out = tmp_path / "out"
    _run(tmp_path, None, out=out, paths=paths)
    first = (out / "pairs.jsonl").read_bytes(), (out / "pair_build_receipt.json").read_bytes()
    _run(tmp_path, None, out=out, paths=paths)
    assert ((out / "pairs.jsonl").read_bytes(),
            (out / "pair_build_receipt.json").read_bytes()) == first


def test_t8_a_verdicts_sha_mismatch_refuses_to_emit(tmp_path):
    """The runner is pinned to ONE graded input. Anything else is a different measurement."""
    a, = _originals(1)
    vpath, ppath = _fixture(tmp_path, {a["task_id"]: [_sig(3), _sig(0)]})
    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        R.run(vpath, ppath, out_dir, verdicts_sha=R.VERDICTS_SHA256, preds_sha=R.sha_bin(ppath))
    assert "verdicts" in str(e.value).lower()
    assert not (out_dir / "pairs.jsonl").exists(), "refused, but still wrote an artifact"


# --- T9-T11: the committed artifact (assert, never skip) -----------------------

def _real_pairs() -> list[dict]:
    assert PAIRS.exists(), f"{PAIRS} does not exist — the R3-3c build has not run"
    return [json.loads(ln) for ln in PAIRS.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_t9_every_committed_pair_obeys_the_rule():
    rows = _real_pairs()
    assert rows
    per_problem: dict = {}
    for r in rows:
        assert _lex(r, "chosen") > _lex(r, "rejected"), r["problem_id"]          # T2
        assert r["chosen_id"] != r["rejected_id"]                                # T6
        assert r["chosen_id"].startswith(r["problem_id"] + "#")
        assert r["rejected_id"].startswith(r["problem_id"] + "#")
        per_problem[r["problem_id"]] = per_problem.get(r["problem_id"], 0) + 1
    assert max(per_problem.values()) <= 4                                        # T3


def test_t10_provenance_names_the_rule_and_the_amendment():
    amendment = json.loads(
        (ROOT / "docs/specs/r3_pair_yield_amendment_01.json").read_text(encoding="utf-8"))
    for r in _real_pairs():
        prov = r["provenance"]
        assert prov["rule"] == "D33"
        assert prov["amendment_id"] == amendment["amendment_id"] == "r3_pair_yield_amendment_01"


def test_t11_no_pass_times_fail_pairing_path_anywhere():
    body = (ROOT / "scripts/r3_build_pairs.py").read_text(encoding="utf-8")
    assert not PRODUCT_RE.search(body), "the runner contains a PASS-times-FAIL construct"
    assert "itertools" not in body, "the runner enumerates a cross product"
    offenders = sorted(
        p.relative_to(ROOT).as_posix()
        for d in ("sft", "scripts") for p in (ROOT / d).rglob("*.py")
        if PRODUCT_RE.search(p.read_text(encoding="utf-8", errors="replace")))
    assert offenders == [], offenders


def test_the_runner_calls_build_pairs_unmodified():
    """The adapter must not fork the rule: build_pairs is imported, and its bytes are pinned."""
    assert R.BUILD_PAIRS_SHA256 == R.sha_text(ROOT / "sft/pref/build_pairs.py")
    assert R.AMENDMENT_SHA256 == R.sha_text(ROOT / "docs/specs/r3_pair_yield_amendment_01.json")
    assert B.composite({"tests_passed": True, "simulates": True, "compiles": True,
                        "synthesizes": True, "latches_inferred": False}) == (3, 1, 1)
