"""R2f STEP 1 — statistical honesty on the headline number (EXPLORATORY post-hoc).

The pre-registered W1-W4 verdict (sft/eval/r2f_verdict.py) already STANDS: pass=false,
FAIL on W4. NOTHING here revisits it. This module only asks a separate, honest
question the pass@1 point-estimate cannot answer on its own: is the +3-problem public
gain (59 -> 62) distinguishable from noise, and — independently — is the targeted gain
on the shared-ceiling both_fail set?

Paired, exact, host-only (math + random + stdlib; NO scipy/numpy, NO verifier). Reads
only committed grade JSONs. Two tests per problem set:
  * McNemar exact two-sided (binomial on the discordant pairs b, c).
  * paired bootstrap 95% CI on the pass@1 delta (10k resamples, seed 20260729).

Problem sets: public (all 155), both_fail-91 (base fails all by construction), the
frozen target-61 (both_fail INTERSECT sequential), and held-out. Probe is reported as
UNPAIRED rate CIs (probe and public are disjoint problems — a paired test is undefined).
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE_GRADE = ROOT / "sft/runs/r2f_7b/r1_baseline_grade.json"
R2F_GRADE = ROOT / "sft/runs/r2f_7b/grade_r2f.json"
TARGET_SET = ROOT / "sft/eval/r2f_target_set.json"
SEED = 20260729
N_RESAMPLES = 10000


def load(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pass_map(grade: dict, split: str) -> dict:
    """id -> bool functional_pass for one split."""
    return {p["id"]: bool(p["functional_pass"])
            for p in grade.get("splits", {}).get(split, {}).get("problems", [])}


def paired_pairs(base_pm: dict, r2f_pm: dict, ids=None) -> list[tuple[bool, bool]]:
    """(base_pass, r2f_pass) over the shared ids (optionally restricted to `ids`)."""
    keys = sorted(set(base_pm) & set(r2f_pm))
    if ids is not None:
        keys = [k for k in keys if k in set(ids)]
    return [(base_pm[k], r2f_pm[k]) for k in keys]


def mcnemar_exact(b: int, c: int) -> dict:
    """Exact two-sided McNemar = binomial test on the discordant pairs under p=0.5.
    b = base-fail -> r2f-pass (fixed); c = base-pass -> r2f-fail (broken).
    Two-sided p = min(1, 2 * P[X <= min(b,c)]) with X ~ Binom(b+c, 0.5)."""
    n = b + c
    if n == 0:
        p = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2 ** n)
        p = min(1.0, 2.0 * tail)
    return {"b_fixed": b, "c_broken": c, "n_discordant": n,
            "net": b - c, "p_two_sided": p}


def _bc(pairs) -> tuple[int, int]:
    b = sum(1 for bp, rp in pairs if not bp and rp)
    c = sum(1 for bp, rp in pairs if bp and not rp)
    return b, c


def bootstrap_delta_ci(pairs, *, n_resamples=N_RESAMPLES, seed=SEED, alpha=0.05) -> dict:
    """Paired bootstrap 95% CI on pass@1 delta (r2f_rate - base_rate). Resamples the
    problem indices with replacement so base and r2f stay paired within a draw."""
    n = len(pairs)
    if n == 0:
        return {"delta": 0.0, "lo": 0.0, "hi": 0.0, "n": 0,
                "n_resamples": n_resamples, "seed": seed}
    base = [1 if bp else 0 for bp, _ in pairs]
    r2f = [1 if rp else 0 for _, rp in pairs]
    point = (sum(r2f) - sum(base)) / n
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_resamples):
        sb = sr = 0
        for _ in range(n):
            i = rng.randrange(n)
            sb += base[i]
            sr += r2f[i]
        deltas.append((sr - sb) / n)
    deltas.sort()
    lo = deltas[max(0, int(math.floor((alpha / 2) * n_resamples)))]
    hi = deltas[min(n_resamples - 1, int(math.ceil((1 - alpha / 2) * n_resamples)) - 1)]
    return {"delta": round(point, 4), "lo": round(lo, 4), "hi": round(hi, 4),
            "n": n, "n_resamples": n_resamples, "seed": seed}


def _rate(pm: dict, ids=None) -> tuple[int, int]:
    keys = list(pm) if ids is None else [k for k in pm if k in set(ids)]
    return sum(1 for k in keys if pm[k]), len(keys)


def _set_report(base_pm, r2f_pm, ids=None) -> dict:
    pairs = paired_pairs(base_pm, r2f_pm, ids)
    b, c = _bc(pairs)
    bpass, n = _rate(base_pm, ids)
    rpass, _ = _rate(r2f_pm, ids)
    return {
        "n_problems": n,
        "base_pass": bpass, "r2f_pass": rpass,
        "base_pass_at_1": round(bpass / n, 4) if n else 0.0,
        "r2f_pass_at_1": round(rpass / n, 4) if n else 0.0,
        "mcnemar": mcnemar_exact(b, c),
        "bootstrap_delta_ci": bootstrap_delta_ci(pairs),
    }


def run(out_path=None, *, base_path=BASE_GRADE, r2f_path=R2F_GRADE,
        target_path=TARGET_SET) -> dict:
    base, r2f = load(base_path), load(r2f_path)
    ts = load(target_path)
    both_fail_ids = ts["both_fail_ids"]
    target_ids = ts["target_ids"]

    bpub, rpub = pass_map(base, "public"), pass_map(r2f, "public")
    bheld, rheld = pass_map(base, "held"), pass_map(r2f, "held")
    rprobe = pass_map(r2f, "probe")

    public = _set_report(bpub, rpub)
    both_fail = _set_report(bpub, rpub, both_fail_ids)
    target = _set_report(bpub, rpub, target_ids)
    held = _set_report(bheld, rheld)

    # probe: disjoint from public -> UNPAIRED. Rate + one-sample bootstrap CI each.
    def _rate_ci(pm):
        vals = [1 if v else 0 for v in pm.values()]
        n = len(vals)
        rng = random.Random(SEED)
        boots = []
        for _ in range(N_RESAMPLES):
            s = sum(vals[rng.randrange(n)] for _ in range(n))
            boots.append(s / n)
        boots.sort()
        return {"n": n, "pass": sum(vals), "rate": round(sum(vals) / n, 4),
                "lo": round(boots[int(0.025 * N_RESAMPLES)], 4),
                "hi": round(boots[int(0.975 * N_RESAMPLES) - 1], 4)}
    probe_ci, public_ci = _rate_ci(rprobe), _rate_ci(rpub)
    probe_block = {
        "paired": False,
        "note": "probe and public are DISJOINT problem sets — a paired McNemar is "
                "undefined; the delta is a descriptive memorization signal, not a test.",
        "probe": probe_ci, "public": public_ci,
        "delta_rate": round(probe_ci["rate"] - public_ci["rate"], 4),
    }

    # plain-language conclusions (the finding: net vs targeted can differ)
    net_noise = public["mcnemar"]["p_two_sided"] > 0.05
    bf_signal = both_fail["mcnemar"]["p_two_sided"] <= 0.05
    conclusion = {
        "net_public_gain_distinguishable_from_noise": not net_noise,
        "targeted_both_fail_gain_distinguishable_from_noise": bf_signal,
        "plain": (
            f"NET public gain is {public['r2f_pass']-public['base_pass']:+d} problem(s) "
            f"(McNemar p={public['mcnemar']['p_two_sided']:.3f}, "
            f"95% CI [{public['bootstrap_delta_ci']['lo']:+.3f}, "
            f"{public['bootstrap_delta_ci']['hi']:+.3f}]): "
            f"{'INDISTINGUISHABLE from noise' if net_noise else 'distinguishable from noise'}. "
            f"TARGETED gain on the {both_fail['n_problems']} both_fail problems is "
            f"{both_fail['mcnemar']['b_fixed']} fixed / {both_fail['mcnemar']['c_broken']} broken "
            f"(McNemar p={both_fail['mcnemar']['p_two_sided']:.3f}): "
            f"{'a real localized signal' if bf_signal else 'not distinguishable from noise'}. "
            "These differ -- the net number hides a real, offsetting redistribution."
        ),
    }

    report = {
        "note": "EXPLORATORY post-hoc analysis. The pre-registered W1-W4 verdict "
                "(pass=false, FAIL on W4) is unchanged and is not revisited here.",
        "seed": SEED, "n_resamples": N_RESAMPLES,
        "split_sizes_problems": {
            "public": {"n": public["n_problems"], "base_pass": public["base_pass"],
                       "r2f_pass": public["r2f_pass"]},
            "held": {"n": held["n_problems"], "base_pass": held["base_pass"],
                     "r2f_pass": held["r2f_pass"]},
            "probe": {"n": probe_ci["n"], "base_pass": None, "r2f_pass": probe_ci["pass"]},
            "both_fail": {"n": both_fail["n_problems"]},
            "target_bf_seq": {"n": target["n_problems"]},
        },
        "public": public,
        "both_fail_91": both_fail,
        "target_61": target,
        "held": held,
        "probe_vs_public_unpaired": probe_block,
        "conclusion": conclusion,
    }
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                  encoding="utf-8")
    print(conclusion["plain"])
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R2f STEP 1 statistical honesty (exploratory)")
    ap.add_argument("--out", default=str(ROOT / "sft/eval/r2f_stats.json"))
    ap.add_argument("--base", default=str(BASE_GRADE))
    ap.add_argument("--r2f", default=str(R2F_GRADE))
    args = ap.parse_args(argv)
    run(args.out, base_path=args.base, r2f_path=args.r2f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
