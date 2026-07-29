"""R2f PRE-REGISTERED verdict — committed BEFORE any R2f number exists.

The stop rule is only real if the code that decides win/lose is frozen before the
run. This script hardcodes that rule; there are NO CLI thresholds to tune. It reads
the R1 baseline grade and the R2f grade (both in sft.eval.grade_r2f nested format)
and emits PASS/FAIL:

  W1  public pass@1 strictly greater than the R1 baseline (the 0.381 bar).
  W2  LOCALIZATION — net gain on the frozen both_fail-sequential target set
      (sft/eval/r2f_target_set.json) is positive AND is the MAJORITY of the total
      net public gain. This is the load-bearing test (see LIMITATION below).
  W3  held-out REGRESSION GUARD — held-out is saturated at 1.000; any drop is
      reported, a drop of MORE THAN ONE problem fails the arm.
  W4  NO CATASTROPHIC FORGETTING — the non-sequential public subset must not
      regress by more than 2 problems.

PASS requires W1 AND W2 AND W3 AND W4. Anything else closes R2 as a confirmed
NEGATIVE result. Also emitted: the template-memorization diagnostic (probe pass@1
minus public pass@1) — a large positive delta means the model learned the
templates, not the capability.

LIMITATION (belongs in the paper): the corpus-size confound is unfixable at $0 —
there is no matched-size non-sequential control run, so R2f trains on more optimizer
steps than R1 regardless. W2 is the discriminator precisely because a generic
step-count effect would lift public problems diffusely, whereas the programmatic
sequential corpus should lift the sequential shared-ceiling problems specifically.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TARGET_SET = ROOT / "sft/eval/r2f_target_set.json"
R1C_PUBLIC_PASS_AT_1 = 0.381   # the pre-registered bar (R1 base = 59/155 = 0.3806 -> 0.381)


def load_grade(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _problems(grade: dict, split: str) -> list[dict]:
    return grade.get("splits", {}).get(split, {}).get("problems", [])


def _by_id(problems) -> dict:
    return {p["id"]: p for p in problems}


def _pass1(problems) -> float:
    """functional_pass over ATTEMPTED (non-abstained) — the pass@1 definition."""
    att = [p for p in problems if not p.get("abstained")]
    return sum(1 for p in att if p["functional_pass"]) / len(att) if att else 0.0


def _passes(problems, ids=None) -> int:
    """Count functional_pass, optionally restricted to a set of ids."""
    return sum(1 for p in problems
               if p["functional_pass"] and (ids is None or p["id"] in ids))


def load_target_ids(path=TARGET_SET) -> list[str]:
    return load_grade(path)["target_ids"]


def verdict(baseline: dict, r2f: dict, target_ids=None) -> dict:
    if target_ids is None:
        target_ids = load_target_ids()
    target = set(target_ids)

    pub_b, pub_r = _problems(baseline, "public"), _problems(r2f, "public")
    held_b, held_r = _problems(baseline, "held"), _problems(r2f, "held")
    probe_r = _problems(r2f, "probe")
    bmap = _by_id(pub_b)

    # --- W1: public pass@1 strictly beats the baseline ------------------------
    base_p1, r2f_p1 = _pass1(pub_b), _pass1(pub_r)
    w1 = r2f_p1 > base_p1

    # --- W2: localization -----------------------------------------------------
    net_public_gain = _passes(pub_r) - _passes(pub_b)
    present_target = target & set(bmap)
    net_target_gain = _passes(pub_r, present_target) - _passes(pub_b, present_target)
    # "majority of the total net public gain": strictly more than half.
    w2 = (net_target_gain > 0 and net_public_gain > 0
          and net_target_gain * 2 > net_public_gain)

    # --- W3: held-out regression guard ---------------------------------------
    held_drop = _passes(held_b) - _passes(held_r)
    w3 = held_drop <= 1

    # --- W4: no catastrophic forgetting on the non-sequential subset ----------
    nonseq_ids = {p["id"] for p in pub_b if not p.get("sequential")}
    nonseq_regression = _passes(pub_b, nonseq_ids) - _passes(pub_r, nonseq_ids)
    w4 = nonseq_regression <= 2

    passed = w1 and w2 and w3 and w4

    # --- template-memorization diagnostic ------------------------------------
    probe_p1 = _pass1(probe_r) if probe_r else None
    memo = None if probe_p1 is None else round(probe_p1 - r2f_p1, 4)

    return {
        "pass": passed,
        "verdict": "PASS — R2f beats R1 with localized, non-forgetting gains" if passed
        else "FAIL — R2 closes as a confirmed negative result",
        "W1_public_beats_baseline": {
            "ok": w1, "baseline_pass_at_1": round(base_p1, 4),
            "r2f_pass_at_1": round(r2f_p1, 4), "bar": R1C_PUBLIC_PASS_AT_1,
        },
        "W2_localization": {
            "ok": w2, "net_public_gain": net_public_gain,
            "net_target_gain": net_target_gain, "target_size": len(present_target),
            "rule": "net_target_gain > 0 AND net_target_gain is the majority of net_public_gain",
        },
        "W3_heldout_regression_guard": {
            "ok": w3, "held_drop": held_drop, "rule": "drop of more than 1 problem fails",
        },
        "W4_no_catastrophic_forgetting": {
            "ok": w4, "nonseq_regression": nonseq_regression,
            "nonseq_size": len(nonseq_ids), "rule": "non-seq must not regress by more than 2",
        },
        "template_memorization": {
            "probe_pass_at_1": None if probe_p1 is None else round(probe_p1, 4),
            "public_pass_at_1": round(r2f_p1, 4),
            "delta": memo,
            "note": "large positive delta => templates memorized, not capability learned",
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R2f pre-registered PASS/FAIL verdict")
    ap.add_argument("--baseline", required=True, help="R1 baseline grade JSON (grade_r2f format)")
    ap.add_argument("--r2f", required=True, help="R2f grade JSON (grade_r2f format)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = verdict(load_grade(args.baseline), load_grade(args.r2f))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n",
                                  encoding="utf-8")
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
