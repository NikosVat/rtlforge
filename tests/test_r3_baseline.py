"""R3-2d STEPS 3+5 — the dtype-matched baseline kernel and the within-dtype R2f recompare.

MACHINERY only: no GPU, no training, no real data. The kernel module must stay import-safe on the
host (no torch at module level) so these run in the offline docker gate.
"""
import ast
import json
from pathlib import Path

import pytest

from sft.eval import grade_r2f as G
from sft.eval import r2f_recompare as RC
from sft.kaggle import kernel_r3 as K
from sft.kaggle import kernel_r3_baseline as B

KAGGLE = Path(__file__).resolve().parent.parent / "sft" / "kaggle"


# --- STEP 3: the baseline kernel ---------------------------------------------

def test_identity_sentinel_is_distinct_and_first():
    assert B.KERNEL_UNIT == "R3-2d"
    assert B.KERNEL_IDENTITY == "[kernel] unit=R3-2d script=kernel_r3_baseline.py"
    assert B.KERNEL_UNIT != K.KERNEL_UNIT          # never confusable with the candidate kernel
    # R3-2f: the identity now prints at MODULE level (ahead of the bootstrap and every sft import)
    # so an IMPORT-time crash still names the kernel. Full ordering is asserted by AST in
    # tests/test_kernel_importable.py; here just pin that it is a module-level statement.
    tree = ast.parse((KAGGLE / "kernel_r3_baseline.py").read_text(encoding="utf-8"))
    assert any(isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
               and getattr(n.value.func, "id", "") == "print"
               and any(getattr(a, "id", "") == "KERNEL_IDENTITY" for a in n.value.args)
               for n in tree.body), "identity sentinel must print at module level"


# --- R3-2f STEP 3: a SMOKE probe can never be mistaken for the measurement ----

def test_smoke_output_never_shares_the_real_artifact_path():
    assert B.SMOKE_OUT_NAME != B.OUT_NAME
    assert "smoke" in B.SMOKE_OUT_NAME.lower() and "smoke" not in B.OUT_NAME.lower()


def test_grade_refuses_smoke_rows_and_smoke_filenames(tmp_path):
    from sft import preds_schema
    row = {"id": "and2", "split": "public", "completion": "```verilog\nmodule m; endmodule\n```"}
    tagged = tmp_path / "preds.jsonl"            # real name, but rows carry the flag
    tagged.write_text(json.dumps({**row, preds_schema.SMOKE_FIELD: True}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="SMOKE ARTIFACT REFUSED"):
        G.run(str(tagged), str(tmp_path / "grade.json"))
    named = tmp_path / B.SMOKE_OUT_NAME          # clean rows, but a smoke name
    named.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="SMOKE ARTIFACT REFUSED"):
        G.run(str(named), str(tmp_path / "grade.json"))


def test_validate_candidates_refuses_smoke(tmp_path):
    import sft.pref.validate_candidates as vc
    from sft import preds_schema
    cand = {"prompt_id": "and2", "candidate_idx": 0, "seed": K.SAMPLING_SEED, "completion": "x"}
    tagged = tmp_path / "r3_candidates.jsonl"
    tagged.write_text(json.dumps({**cand, preds_schema.SMOKE_FIELD: True}) + "\n", encoding="utf-8")
    rep = vc.structural(str(tagged))
    assert not rep.ok and "SMOKE ARTIFACT REFUSED" in rep.errors[0]
    named = tmp_path / "r3_smoke_candidates.jsonl"
    named.write_text(json.dumps(cand) + "\n", encoding="utf-8")
    rep = vc.structural(str(named))
    assert not rep.ok and "SMOKE ARTIFACT REFUSED" in rep.errors[0]


def test_eval_decode_is_the_frozen_r1c_greedy_config():
    # the ONLY thing that differs from R1c is the load config — decode must be byte-identical
    assert B.R3_EVAL_DECODE == G.R1C_DECODE == {"do_sample": False, "gen_max_new_tokens": 1024}
    src = (KAGGLE / "kernel_r3_baseline.py").read_text(encoding="utf-8")
    for token in ("do_sample=True", "temperature=", "top_p="):
        assert token not in src, f"baseline kernel must not sample ({token!r} found)"


def test_no_training_and_no_adapter():
    src = (KAGGLE / "kernel_r3_baseline.py").read_text(encoding="utf-8")
    for token in ("Trainer", "SFTTrainer", "PeftModel", "get_peft_model", "adapter_dir",
                  ".train()", "r2f_adapter"):
        assert token not in src, f"EVAL-ONLY kernel references training/adapter symbol {token!r}"


def test_leg_a_is_the_arm_config_and_leg_b_is_r1c():
    assert B.LEG_A["load_config"]["load_in_4bit"] is True
    assert B.LEG_A["load_config"] == K.LOAD_CONFIG          # exactly the arm's load config
    assert B.LEG_B["load_config"]["load_in_4bit"] is False   # R1c float16 unquantized
    # the two legs differ ONLY in the quantization keys
    diff = {k for k in B.LEG_A["load_config"]
            if B.LEG_A["load_config"][k] != B.LEG_B["load_config"][k]}
    assert diff == {"load_in_4bit", "quant_type"}


def test_leg_a_covers_all_three_splits_and_runs_first():
    assert [lbl for _f, lbl in B.LEG_A_SPLITS] == ["held", "public", "probe"]
    assert [lbl for _f, lbl in B.LEG_B_SPLITS] == ["public"]
    src = (KAGGLE / "kernel_r3_baseline.py").read_text(encoding="utf-8")
    body = src.split("def main()", 1)[1]
    assert body.index("LEG_A_SPLITS") < body.index("LEG_B_SPLITS"), "leg A must complete first"


def test_resume_skips_written_rows(tmp_path):
    out = tmp_path / "preds.jsonl"
    rows = [{"id": "p1", "split": "public", "completion": "x", "leg": "A_4bit_nf4"},
            {"id": "p2", "split": "held", "completion": "y", "leg": "A_4bit_nf4"}]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"partial": ',
                   encoding="utf-8")   # trailing partial line from a killed session
    done = B._done_keys(str(out))
    assert ("A_4bit_nf4", "public", "p1") in done and ("A_4bit_nf4", "held", "p2") in done
    assert len(done) == 2               # the truncated line is ignored, not fatal


# --- R3-2i: SMOKE must print the [budget] projection ------------------------

def _smoke_dataset(tmp_path, n=2):
    """A minimal payload dir: public.jsonl with `n` id/prompt tasks the leg reads."""
    (tmp_path / "public.jsonl").write_text(
        "".join(json.dumps({"id": f"p{i}", "prompt": f"task {i}"}) + "\n" for i in range(n)),
        encoding="utf-8")
    return str(tmp_path)


def test_smoke_probe_fires_and_prints_budget_line(tmp_path, monkeypatch, capsys):
    """The full-run threshold is PROBE_CANDIDATES=16; smoke produces 2, so without the min() the
    probe would stay silent. Assert the [budget] line prints AND is flagged SMOKE/high-variance,
    with `total` still the full-run 197 (not the 2 completions actually run)."""
    monkeypatch.setattr(B, "_load_base", lambda cfg: (None, None))
    monkeypatch.setattr(B, "_greedy", lambda m, t, p: "```verilog\nmodule m; endmodule\n```")
    ds = _smoke_dataset(tmp_path)
    n = B._run_leg(B.LEG_A, ds, str(tmp_path / "out.jsonl"), (("public.jsonl", "public"),),
                   limit=2, budget_total=197, smoke=True)
    out = capsys.readouterr().out
    assert n == 2
    assert "[budget]" in out and "SMOKE projection" in out and "HIGH-VARIANCE" in out
    assert "projected_total=" in out            # the real _budget_or_abort line printed
    assert "budget=9.0h" in out                 # GEN_BUDGET_HOURS unchanged for the real run


def test_smoke_budget_abort_still_fires_when_projection_exceeds_budget(tmp_path, monkeypatch):
    """The smoke lower threshold must not disarm the guard: a projection over GEN_BUDGET_HOURS
    still raises (non-zero exit). Force it by pinning elapsed large via time.monotonic."""
    monkeypatch.setattr(B, "_load_base", lambda cfg: (None, None))
    monkeypatch.setattr(B, "_greedy", lambda m, t, p: "x")
    ticks = iter([0.0] + [1.0e6] * 8)           # t0=0, every later read is 1e6s elapsed
    monkeypatch.setattr(B.time, "monotonic", lambda: next(ticks))
    ds = _smoke_dataset(tmp_path)
    with pytest.raises(SystemExit, match="ABORT"):
        B._run_leg(B.LEG_A, ds, str(tmp_path / "out.jsonl"), (("public.jsonl", "public"),),
                   limit=2, budget_total=197, smoke=True)


# --- STEP 5: within-dtype R2f recompare (committed UNRUN) --------------------

def _grade(pass_ids, n=10, load=None):
    g = {"splits": {"public": {"problems": [
        {"id": f"p{i}", "functional_pass": i in pass_ids, "abstained": False}
        for i in range(n)]}}}
    if load is not None:
        g["load_config"] = load
    return g


FOURBIT = dict(K.LOAD_CONFIG)
FLOAT16 = dict(G.R1C_LOAD_CONFIG)


def test_recompare_refuses_cross_dtype():
    with pytest.raises(SystemExit, match="LOAD CONFIG DRIFT"):
        RC.recompare(_grade(set(range(4)), load=FLOAT16), _grade(set(range(6)), load=FOURBIT))


def test_recompare_refuses_when_load_config_absent():
    with pytest.raises(SystemExit, match="LOAD CONFIG MISSING"):
        RC.recompare(_grade(set(range(4))), _grade(set(range(6)), load=FOURBIT))


def test_recompare_within_dtype_computes_delta_and_mcnemar():
    base = _grade({0, 1, 2, 3}, load=FOURBIT)          # 4/10
    r2f = _grade({0, 1, 2, 3, 4, 5}, load=FOURBIT)     # 6/10, b=2 fixed, c=0 broken
    res = RC.recompare(base, r2f)
    assert res["within_dtype"] is True
    assert res["base_public_pass_at_1"] == 0.4 and res["r2f_public_pass_at_1"] == 0.6
    assert res["delta"] == 0.2
    assert res["mcnemar"]["b_fixed"] == 2 and res["mcnemar"]["c_broken"] == 0
    assert res["load_config"] == FOURBIT


def test_r2f_stored_predictions_are_still_committed():
    root = Path(__file__).resolve().parent.parent
    preds = root / "sft/runs/r2f_7b/preds.jsonl"
    assert preds.exists(), "R2f stored predictions are the input to the within-dtype recompare"
    lines = [ln for ln in preds.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert {"held", "public", "probe"} <= {json.loads(ln)["split"] for ln in lines}
