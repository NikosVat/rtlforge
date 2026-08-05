"""R3-2v STEP 7 — THE CONSUMPTION PROOF. Does R3-3's pair builder actually eat the R3-2 artifact?

This is the point of the unit. A contract that describes an artifact nobody can consume is a
document, not a contract; R3-2u shipped a fully-validated arm that measured nothing, and the way
that gets caught early is by running the REAL downstream entry point against the REAL row shape
BEFORE a GPU session is spent producing 656 of them.

So: synthesize a CONFORMING candidate file (4 real pool problems x k=8, rows built by
sft.kaggle.cand_rows.cand_row — not hand-written, or the proof is about the test's idea of the
schema), then call sft.pref.build_pairs.build() unmodified in a tmpdir and require a non-empty pair
set with chosen/rejected populated.

Offline and hermetic. Two variants, deliberately:
  * REAL VERIFIER — completions are scripted to land on different rungs and are graded by the R0
    verifier through build_pairs' own verify path. Skipped where iverilog/vvp/yosys are absent
    (the host); RUNS in the gate image, which is where the claim has to hold.
  * MONKEYPATCHED — the same file, the same entry point, verify_signals stubbed. Runs EVERYWHERE,
    so the candidates->verify->pairs wiring is covered on the host too.

If build_pairs cannot consume the artifact, the CONTRACT bends (docs/specs/r3_cand_contract.md
section 2), never build_pairs: the R3-1 machinery is already built and its consumers already exist.
"""
from __future__ import annotations

import json
import shutil

import pytest

from sft.kaggle import cand_rows as CR
from sft.pref import build_pairs as B
from sft.pref import pool as P
from sft.r3_config import R3_ARM_LOAD_CONFIG

RUN_ID = "cafe1234-0000-4000-8000-abcdefabcdef"
N_PROBLEMS = 4
_TOOLS = ("iverilog", "vvp", "yosys")
_MISSING = [t for t in _TOOLS if shutil.which(t) is None]

# Syntactically broken RTL — cannot compile, so it lands on rung 0 under the R0 verifier.
BROKEN = "```verilog\nmodule broken( ; endmodule\n```"


def _problems():
    """The first N_PROBLEMS `original` entries of the sha-pinned SELECTION. Originals carry a
    testbench inline, so build_pairs._resolve_testbench needs no seqgen rebuild and the test stays
    hermetic."""
    sel = json.loads((P.ROOT / "sft/data/r3_cand_selected_ids.json").read_text(encoding="utf-8"))
    chosen = set(sel["ids"])
    originals = [p for p in P.resolve_pool()
                 if p["source"] == "original" and p["task_id"] in chosen]
    assert len(originals) >= N_PROBLEMS, (
        f"only {len(originals)} `original` problems in the pinned selection — the consumption "
        f"proof needs at least {N_PROBLEMS} with an inline testbench")
    return originals[:N_PROBLEMS]


def _write_cand_file(path, problems):
    """A conforming candidate artifact: 4 problems x k=8, half the samples the pool REFERENCE
    (which the testbench accepts) and half syntactically broken, so the composite separates."""
    lines = []
    for p in problems:
        for idx in range(CR.K):
            completion = (f"```verilog\n{p['reference']}\n```" if idx % 2 == 0 else BROKEN)
            lines.append(CR.serialize(CR.cand_row(
                prompt_id=p["task_id"], candidate_idx=idx, completion=completion,
                source=p["source"], family=p.get("family", "unknown"), run_id=RUN_ID,
                load_config=R3_ARM_LOAD_CONFIG)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def _assert_consumable(rep, out):
    assert rep["pair_count"] > 0, (
        "build_pairs consumed the candidate artifact but emitted ZERO pairs — the artifact carries "
        "no preference signal the R3-3 trainer could use")
    pairs = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(pairs) == rep["pair_count"]
    for pr in pairs:
        for side in ("chosen", "rejected"):
            assert pr[side]["completion"], f"{side} side has an empty completion"
            assert "signals" in pr[side] and "rung" in pr[side]
        assert pr["chosen"]["composite"] > pr["rejected"]["composite"]
        assert pr["prompt_id"] and pr["source"] in ("original", "templated_seq")
    return pairs


def test_cand_rows_are_a_superset_of_build_pairs_input_keys():
    """The schema claim the whole unit rests on, asserted against the CONSUMER's own required set."""
    from sft.pref import validate_candidates as V
    required = set(V.REQUIRED) | {"source"}     # `source` is read unguarded in _pairs_for_prompt
    assert required <= set(CR.CAND_ROW_KEYS), sorted(required - set(CR.CAND_ROW_KEYS))


def test_structural_guard_accepts_the_contract_rows(tmp_path):
    """build_pairs' FIRST action is validate_candidates.structural(). If that refuses, nothing
    downstream ever runs — so it is asserted on its own, before the pairing claim."""
    from sft.pref import validate_candidates as V
    path = _write_cand_file(tmp_path / "r3_cand_preds.jsonl", _problems())
    rep = V.structural(str(path))
    assert rep.ok, rep.errors
    assert rep.n_candidates == N_PROBLEMS * CR.K and rep.n_prompts == N_PROBLEMS


def test_build_pairs_consumes_cand_artifact_monkeypatched(tmp_path, monkeypatch):
    """The candidates->verify->pairs wiring, everywhere. verify_signals is stubbed so this runs on a
    host without yosys; build_pairs itself is UNMODIFIED and still routes through _ensure_signals."""
    path = _write_cand_file(tmp_path / "r3_cand_preds.jsonl", _problems())
    graded = {True: {"compiles": True, "simulates": True, "tests_passed": True,
                     "synthesizes": True, "latches_inferred": False},
              False: {"compiles": False, "simulates": False, "tests_passed": False,
                      "synthesizes": False, "latches_inferred": False}}
    seen = []

    def _stub(cand, pool_by_id, **kw):
        seen.append(cand["prompt_id"])
        return graded[cand["candidate_idx"] % 2 == 0]

    monkeypatch.setattr(B, "verify_signals", _stub)
    out = tmp_path / "pairs.jsonl"
    rep = B.build(str(path), out, seed=B.SEED, verify=True)
    assert len(seen) == N_PROBLEMS * CR.K, "not every candidate reached the verify path"
    _assert_consumable(rep, out)


@pytest.mark.skipif(bool(_MISSING), reason=f"R0 verifier tools missing: {_MISSING}")
def test_build_pairs_consumes_cand_artifact_real_verifier(tmp_path):
    """The same artifact, graded by the REAL hermetic R0 verifier through build_pairs' own path.
    No network, no GPU; this is the variant that runs in scripts/unit_gate.sh."""
    path = _write_cand_file(tmp_path / "r3_cand_preds.jsonl", _problems())
    out = tmp_path / "pairs.jsonl"
    rep = B.build(str(path), out, seed=B.SEED, verify=True)
    pairs = _assert_consumable(rep, out)
    # The scripted separation must be REAL, not an artifact of a stub: at least one pair has to
    # cross a rung boundary, which only a verifier that actually ran can produce.
    assert any(p["rung_delta"] > 0 for p in pairs)
