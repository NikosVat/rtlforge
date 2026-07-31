"""R3-2d STEP 5 — recompute the R2f public comparison WITHIN ONE LOAD CONFIG. COMMITTED UNRUN.

THE LIMITATION THIS ADDRESSES: R2f's public comparison (0.400 vs the 0.381 bar, McNemar p=0.678)
was CROSS-DTYPE. The R1 baseline it was measured against came from an UNQUANTIZED float16 base
(bake/gen.py), while the R2f arm was generated from a 4-bit NF4 QLoRA load (sft/train_qlora.py
build_model_and_tokenizer, load_in_4bit). So part of the +3 net public movement may be
quantization, not the adapter. R2-CLOSE's conclusion (CLOSED NEGATIVE) does not depend on the
sign of a +3 noise result, but the number itself was never a within-dtype comparison, and this
module is what makes it one.

NOT AFFECTED by the load-config issue: the probe-vs-public memorization contrast (+0.267). Both
of its terms come from the SAME R2f preds file under the SAME load, so the contrast is internal
and stands as reported.

This recomputes, from STORED predictions only (no GPU, no regeneration):
  * R2f public pass@1
  * base public pass@1 under the SAME load config
  * paired McNemar exact two-sided p (REUSES r2f_stats.mcnemar_exact — not reimplemented)
It REFUSES (non-zero) unless the two grades record the same load_config — the whole point.

It cannot run until the dtype-matched base grade exists (the R3-2d Leg A artifact graded offline);
it is committed now, unrun, so the recomputation cannot be shaped by seeing its own result.

CLI (run offline in the verifier container once the baseline grade lands):
  python -m sft.eval.r2f_recompare --base <base_4bit_grade.json> \
      --r2f sft/runs/r2f_7b/grade_r2f.json --out sft/runs/r2f_7b/recompare_within_dtype.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sft.eval.grade_r2f import assert_load_parity
from sft.eval.r2f_stats import mcnemar_exact

ROOT = Path(__file__).resolve().parent.parent.parent
R2F_GRADE = ROOT / "sft/runs/r2f_7b/grade_r2f.json"


def _load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _problems(grade: dict, split: str = "public") -> list[dict]:
    return grade.get("splits", {}).get(split, {}).get("problems", [])


def _load_config_of(grade: dict):
    if "load_config" in grade:
        return grade["load_config"]
    return grade.get("config_check", {}).get("load_config")


def _passed(p: dict) -> bool:
    return bool(p["functional_pass"]) and not p.get("abstained")


def recompare(base_grade: dict, r2f_grade: dict) -> dict:
    """Within-dtype R2f public recomputation. Raises SystemExit if the loads differ."""
    parity = assert_load_parity(_load_config_of(base_grade), _load_config_of(r2f_grade),
                                a_name="base", b_name="r2f")
    base_p, r2f_p = _problems(base_grade), _problems(r2f_grade)
    rmap = {p["id"]: p for p in r2f_p}
    b = c = 0
    for pb in base_p:
        pr = rmap[pb["id"]]                     # KeyError = split drift, surfaced loudly
        bp, rp = _passed(pb), _passed(pr)
        if not bp and rp:
            b += 1
        elif bp and not rp:
            c += 1
    mc = mcnemar_exact(b, c)

    def rate(ps):
        att = [p for p in ps if not p.get("abstained")]
        return round(sum(1 for p in att if p["functional_pass"]) / len(att), 4) if att else 0.0

    return {
        "within_dtype": True,
        "load_config": parity["base"],
        "n_paired": len(base_p),
        "base_public_pass_at_1": rate(base_p),
        "r2f_public_pass_at_1": rate(r2f_p),
        "delta": round(rate(r2f_p) - rate(base_p), 4),
        "mcnemar": {"b_fixed": b, "c_broken": c,
                    "p_two_sided": round(mc["p_two_sided"], 6)},
        "note": "recomputed from STORED predictions within ONE load config. The ORIGINAL R2f "
                "public comparison was cross-dtype (float16 baseline vs 4-bit arm); this is the "
                "within-dtype version. The probe-vs-public memorization contrast (+0.267) was "
                "always internal to one load and is unaffected.",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Recompute R2f public vs base WITHIN one load config")
    ap.add_argument("--base", required=True, help="dtype-matched base grade JSON (R3-2d leg A)")
    ap.add_argument("--r2f", default=str(R2F_GRADE), help="R2f grade JSON")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = recompare(_load(args.base), _load(args.r2f))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n",
                                  encoding="utf-8")
    print(json.dumps(res, indent=2, sort_keys=True))
    print(f"within-dtype: base={res['base_public_pass_at_1']} r2f={res['r2f_public_pass_at_1']} "
          f"delta={res['delta']} McNemar p={res['mcnemar']['p_two_sided']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
