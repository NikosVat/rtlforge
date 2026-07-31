"""R3 PRE-REGISTERED verdict — committed NOW, UNRUN. Thresholds hardcoded; NO CLI overrides.

The stop rule is only real if the win/lose code is frozen before any R3 number exists.
R3 initializes from BASE (Qwen/Qwen2.5-Coder-7B-Instruct). Reads the baseline grade and the R3
grade (both sft.eval.grade_r2f nested format: splits.{public,held,probe}.problems[] with
functional_pass + abstained).

BASELINE REFERENT AMENDED R3-2d (D39), before any R3 candidate or eval number existed: the bar is
READ from the baseline artifact (its measured public pass@1) instead of the literal 0.381, and the
run REFUSES if the baseline and the arm were produced under different load configs. R1c's 0.381 was
measured on an UNQUANTIZED float16 base while R3 generates/evaluates 4-bit NF4 (D38) — comparing
across those confounds the arm with quantization. THRESHOLDS ARE UNCHANGED; only the referent moved.

  P1  public pass@1 > the MEASURED same-load-config baseline AND paired McNemar EXACT
      two-sided p < 0.05.
      (R2f cleared a bare 0.400 threshold with p=0.678 — a bare threshold is not evidence.)
  P2  NON-TARGET REGRESSION IS FIRST-CLASS: of the problems the BASE passes, R3 may break
      at most 2. R2f broke 10. This is the R2f lesson promoted to a primary criterion.
  P3  held-out regression guard: a drop of MORE THAN 1 problem fails the arm.
  P4  memorization DIAGNOSTIC: probe pass@1 minus public pass@1. A delta >= +0.20 (R2f's
      was +0.267) is FLAGGED and requires the templated_seq pair share reported alongside.
      P4 FLAGS, it does not fail — pre-committing that distinction now prevents relitigating
      it later.

PASS requires P1 AND P2 AND P3. Anything else closes R3 on its own terms. Reuses the
r2f_stats McNemar-exact primitive (does NOT reimplement it).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sft.eval.r2f_stats import mcnemar_exact  # exact two-sided binomial on discordants

# BASELINE REFERENT (amended R3-2d, BEFORE any R3 candidate or eval number existed — D39).
# The bar is no longer a literal: it is READ from the committed baseline artifact, which must have
# been measured under the SAME load config as the arm. HISTORICAL R1c values, kept for provenance
# and NOT used as criteria — they were measured on an UNQUANTIZED float16 base:
#     R1c public pass@1 = 0.381   (59/155)
#     R1c held   pass@1 = 1.000   (12/12)
# Comparing an arm loaded 4-bit NF4 against those numbers confounds the arm with quantization (D38).
R1C_HISTORICAL_PUBLIC_FLOAT16 = 0.381   # provenance ONLY — never a threshold
R1C_HISTORICAL_HELD_FLOAT16 = 1.000     # provenance ONLY — never a threshold
R2F_SECONDARY = 0.400           # reported as context ONLY, never a criterion
P1_ALPHA = 0.05
P2_MAX_BASE_BREAKS = 2
P3_MAX_HELD_DROP = 1
P4_MEMO_FLAG_DELTA = 0.20


def load_grade(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_config_of(grade: dict):
    """The load config a grade artifact was produced under. Looked for at the top level and under
    config_check (grade_r2f's provenance block). None => the artifact does not record one."""
    if "load_config" in grade:
        return grade["load_config"]
    return grade.get("config_check", {}).get("load_config")


def assert_baseline_comparable(baseline: dict, arm: dict) -> dict:
    """REFUSE (non-zero) unless the baseline and the arm were produced under the SAME load config.

    The verdict's bar is the baseline artifact's measured pass@1; if the two were loaded
    differently (float16 vs 4-bit NF4) the comparison confounds the arm with quantization, which is
    exactly the D38 finding. Reuses grade_r2f.assert_load_parity — no second implementation."""
    from sft.eval.grade_r2f import assert_load_parity
    return assert_load_parity(load_config_of(baseline), load_config_of(arm),
                              a_name="baseline", b_name="r3_arm")


def _problems(grade, split):
    return grade.get("splits", {}).get(split, {}).get("problems", [])


def _attempted_pass(p) -> bool:
    return bool(p["functional_pass"]) and not p.get("abstained")


def _pass1(problems) -> float:
    att = [p for p in problems if not p.get("abstained")]
    return sum(1 for p in att if p["functional_pass"]) / len(att) if att else 0.0


def _paired_bc(pub_b, pub_r) -> tuple[int, int]:
    """(b, c) discordant counts on paired public problems: b = base-fail -> R3-pass,
    c = base-pass -> R3-fail. c is ALSO the P2 non-target-regression count."""
    rmap = {p["id"]: p for p in pub_r}
    b = c = 0
    for pb in pub_b:
        pr = rmap[pb["id"]]
        bp, rp = _attempted_pass(pb), _attempted_pass(pr)
        if not bp and rp:
            b += 1
        elif bp and not rp:
            c += 1
    return b, c


def verdict(baseline: dict, r3: dict, *, templated_seq_share: float | None = None) -> dict:
    pub_b, pub_r = _problems(baseline, "public"), _problems(r3, "public")
    held_b, held_r = _problems(baseline, "held"), _problems(r3, "held")
    probe_r = _problems(r3, "probe")

    base_p1, r3_p1 = _pass1(pub_b), _pass1(pub_r)
    b, c = _paired_bc(pub_b, pub_r)
    mc = mcnemar_exact(b, c)

    # P1: strictly beats the MEASURED baseline bar AND the paired win is significant.
    # The bar is the baseline artifact's own public pass@1 (same load config as the arm — enforced
    # by assert_baseline_comparable), not a literal. Threshold logic is UNCHANGED (D39).
    p1 = (r3_p1 > base_p1) and (mc["p_two_sided"] < P1_ALPHA)

    # P2: of the problems the BASE passes, R3 breaks at most 2 (= c on public).
    p2 = c <= P2_MAX_BASE_BREAKS

    # P3: held-out regression guard.
    held_drop = sum(1 for p in held_b if _attempted_pass(p)) - \
        sum(1 for p in held_r if _attempted_pass(p))
    p3 = held_drop <= P3_MAX_HELD_DROP

    passed = p1 and p2 and p3

    # P4: memorization diagnostic (FLAGS, never fails).
    probe_p1 = _pass1(probe_r) if probe_r else None
    memo_delta = None if probe_p1 is None else round(probe_p1 - r3_p1, 4)
    p4_flag = memo_delta is not None and memo_delta >= P4_MEMO_FLAG_DELTA

    return {
        "pass": passed,
        "verdict": "PASS — R3 beats BASE with a significant, non-regressing preference gain"
        if passed else "CLOSE — R3 does not clear the pre-registered rule (P1 AND P2 AND P3)",
        "baseline": {
            "measured_public_pass_at_1": round(base_p1, 4),
            "measured_held_pass_at_1": round(_pass1(held_b), 4),
            "source": "read from the baseline grade artifact (same load config as the arm)",
            "r1c_historical_float16_public": R1C_HISTORICAL_PUBLIC_FLOAT16,
            "r1c_historical_float16_held": R1C_HISTORICAL_HELD_FLOAT16,
            "historical_note": "the R1c 0.381/1.000 pair was measured UNQUANTIZED float16 and is "
                               "provenance only; using it as the bar for a 4-bit arm would confound "
                               "the arm with quantization (D38/D39)",
            "r2f_secondary_context_only": R2F_SECONDARY,
        },
        "P1_public_beats_baseline_significantly": {
            "ok": p1, "r3_pass_at_1": round(r3_p1, 4), "base_pass_at_1": round(base_p1, 4),
            "bar": round(base_p1, 4), "mcnemar_b_fixed": b, "mcnemar_c_broken": c,
            "mcnemar_p_two_sided": round(mc["p_two_sided"], 4), "alpha": P1_ALPHA,
            "rule": "public pass@1 > the MEASURED same-load-config baseline AND McNemar exact "
                    "two-sided p < 0.05",
        },
        "P2_non_target_regression": {
            "ok": p2, "base_passing_broken": c, "max_allowed": P2_MAX_BASE_BREAKS,
            "rule": "of problems the BASE passes, R3 may break at most 2 (R2f broke 10)",
        },
        "P3_heldout_regression_guard": {
            "ok": p3, "held_drop": held_drop, "max_allowed": P3_MAX_HELD_DROP,
            "rule": "a drop of more than 1 held-out problem fails",
        },
        "P4_memorization_diagnostic": {
            "flag": p4_flag, "probe_pass_at_1": None if probe_p1 is None else round(probe_p1, 4),
            "public_pass_at_1": round(r3_p1, 4), "delta": memo_delta,
            "flag_threshold": P4_MEMO_FLAG_DELTA,
            "templated_seq_pair_share": templated_seq_share,
            "note": "diagnostic only — flags, does NOT fail; a flagged delta requires the "
                    "templated_seq pair share to be read alongside it.",
        },
        "decision_rule": "PASS = P1 AND P2 AND P3 (P4 is a diagnostic flag, not a gate)",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3 pre-registered PASS/CLOSE verdict (no threshold knobs)")
    ap.add_argument("--baseline", required=True, help="R1 baseline grade JSON (grade_r2f format)")
    ap.add_argument("--r3", required=True, help="R3 grade JSON (grade_r2f format)")
    ap.add_argument("--templated-seq-share", type=float, default=None,
                    help="templated_seq share of the R3 pairs (for the P4 flag context)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    baseline, arm = load_grade(args.baseline), load_grade(args.r3)
    # REFUSE before computing anything if the two artifacts are not load-config comparable (D39).
    parity = assert_baseline_comparable(baseline, arm)
    res = verdict(baseline, arm, templated_seq_share=args.templated_seq_share)
    res["load_config_parity"] = parity
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n",
                                  encoding="utf-8")
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
