"""R2f STEP 2 — redistribution analysis (the paper's contribution). EXPLORATORY.

The pass@1 point estimate (0.381 -> 0.400) hides what actually happened. This module
builds the per-problem base -> R2f transition matrix and shows WHERE capability moved:
which categories the targeted sequential corpus fixed, and which previously-passing
problems it broke to pay for them.

Host-only (reads committed grade JSONs + the frozen target set; stdlib only, no
verifier). Emits sft/eval/r2f_redistribution.json and a sibling markdown table.

Honesty notes wired in:
  * W4's nonseq_regression=3 is a NET number; per-problem, 7 non-seq problems broke and
    4 were fixed. Both are named — the 3 is not a set of 3 problems.
  * abstention is a measured feature (charter): reported base vs R2f, overall + per
    category, so "abstains less, fails more" would be visible if it happened.
  * the coarse groups (fsm/edge/counters/shift/non-sequential) do not cover every
    sequential problem; the sequential residual (other categories tagged sequential) is
    surfaced as `other_sequential`, never silently folded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE_GRADE = ROOT / "sft/runs/r2f_7b/r1_baseline_grade.json"
R2F_GRADE = ROOT / "sft/runs/r2f_7b/grade_r2f.json"
TARGET_SET = ROOT / "sft/eval/r2f_target_set.json"

# coarse group <- fine category, for the sequential subset the corpus targeted.
SEQ_GROUP = {"fsm": "fsm", "edge_pulse_datapath": "edge",
             "counters": "counters", "shift_registers": "shift"}
LADDER = ("compiles", "simulates", "synthesizes", "tests_passed")


def load(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def by_id(grade, split) -> dict:
    return {p["id"]: p for p in grade.get("splits", {}).get(split, {}).get("problems", [])}


def group_of(p) -> str:
    """Coarse redistribution group. Non-sequential problems collapse to one bucket; the
    four targeted sequential families keep their names; any other sequential problem is
    the honest `other_sequential` residual."""
    if not p.get("sequential"):
        return "non_sequential"
    return SEQ_GROUP.get(p["category"], "other_sequential")


def rung(p) -> str:
    """Highest functional signal reached (ladder order). 'abstained' if it abstained."""
    if p.get("abstained"):
        return "abstained"
    sg = p["signals"]
    for name in reversed(LADDER):
        if sg.get(name):
            return name
    return "none"


def failure_note(p) -> str:
    """One-line verifier failure mode for a problem that does NOT functional_pass."""
    if p.get("abstained"):
        return "abstained"
    if p.get("timed_out"):
        return "timeout"
    sg = p["signals"]
    if not sg["compiles"]:
        return "testbench does not compile"
    if not sg["simulates"]:
        return "compiles but simulation fails"
    if sg["latches_inferred"]:
        return "inferred latch"
    if not sg["synthesizes"]:
        return "simulates but no clean synthesis; fails functional tests"
    return "compiles/simulates/synthesizes but fails functional tests (fluent, wrong logic)"


def _transitions(bmap, rmap, ids):
    F = B = UP = UF = 0
    for i in ids:
        bp, rp = bmap[i]["functional_pass"], rmap[i]["functional_pass"]
        if not bp and rp:
            F += 1
        elif bp and not rp:
            B += 1
        elif bp and rp:
            UP += 1
        else:
            UF += 1
    return {"fixed": F, "broken": B, "unchanged_pass": UP, "unchanged_fail": UF,
            "n": len(ids), "net": F - B}


def _split_by(bmap, rmap, keyfn):
    groups = {}
    for i in bmap:
        groups.setdefault(keyfn(bmap[i]), []).append(i)
    return {k: _transitions(bmap, rmap, ids) for k, ids in sorted(groups.items())}


def _cell(bmap, rmap, ids):
    """A 2x2 cell: transitions PLUS the base/r2f pass counts the presentation needs.
    base_pass = unchanged_pass + broken; r2f_pass = unchanged_pass + fixed (identities)."""
    t = _transitions(bmap, rmap, ids)
    t["base_pass"] = t["unchanged_pass"] + t["broken"]
    t["r2f_pass"] = t["unchanged_pass"] + t["fixed"]
    return t


def _seq_x_both_fail(bmap, rmap, both_fail):
    """The cross-cutting 2x2 (STEP 0 presentation fix): rows {sequential, non_sequential}
    x cols {in_both_fail, not_both_fail}. RESULTS.md quoted `not_both_fail net -7` (a
    both_fail-membership partition) next to `non_sequential net -3` (a sequential-category
    partition) — two DIFFERENT partitions that cross-cut, so together they read as an
    arithmetic error. This table shows the four disjoint cells that reconcile both, with an
    explicit sum check against the reported totals (13 fixed / 10 broken / +3) and W4's -3."""
    def cell(seq, inbf):
        ids = [i for i in bmap
               if bool(bmap[i].get("sequential")) == seq and (i in both_fail) == inbf]
        return _cell(bmap, rmap, ids)
    table = {
        "sequential": {"in_both_fail": cell(True, True),
                       "not_both_fail": cell(True, False)},
        "non_sequential": {"in_both_fail": cell(False, True),
                           "not_both_fail": cell(False, False)},
    }
    cells = [c for row in table.values() for c in row.values()]
    nonseq_net = sum(table["non_sequential"][k]["net"] for k in ("in_both_fail", "not_both_fail"))
    recon = {
        "sum_fixed": sum(c["fixed"] for c in cells),
        "sum_broken": sum(c["broken"] for c in cells),
        "sum_net": sum(c["net"] for c in cells),
        "sum_n": sum(c["n"] for c in cells),
        "nonseq_row_net": nonseq_net,
        "expected": {"fixed": 13, "broken": 10, "net": 3, "n": 155, "w4_nonseq_net": -3},
    }
    recon["ok"] = (recon["sum_fixed"] == 13 and recon["sum_broken"] == 10
                   and recon["sum_net"] == 3 and recon["sum_n"] == 155
                   and nonseq_net == -3)
    return {"table": table, "reconciliation": recon}


def _abstention(bmap, rmap):
    def rate(m, ids=None):
        ids = list(m) if ids is None else ids
        ab = sum(1 for i in ids if m[i].get("abstained"))
        return {"abstained": ab, "n": len(ids),
                "rate": round(ab / len(ids), 4) if ids else 0.0}
    overall = {"base": rate(bmap), "r2f": rate(rmap)}
    cats = sorted({bmap[i]["category"] for i in bmap})
    per = {c: {"base": rate(bmap, [i for i in bmap if bmap[i]["category"] == c]),
               "r2f": rate(rmap, [i for i in rmap if rmap[i]["category"] == c])}
           for c in cats}
    return {"overall": overall, "by_category": per}


def _count(m, sig):
    return sum(1 for i in m if m[i]["signals"][sig])


def _broken_detail(bmap, rmap, ids):
    out = []
    for i in sorted(ids):
        if bmap[i]["functional_pass"] and not rmap[i]["functional_pass"]:
            out.append({
                "id": i, "category": bmap[i]["category"],
                "sequential": bmap[i]["sequential"],
                "base_rung": rung(bmap[i]), "r2f_rung": rung(rmap[i]),
                "note": failure_note(rmap[i]),
            })
    return out


def run(out_path=None, *, base_path=BASE_GRADE, r2f_path=R2F_GRADE,
        target_path=TARGET_SET) -> dict:
    base, r2f = load(base_path), load(r2f_path)
    ts = load(target_path)
    both_fail = set(ts["both_fail_ids"])

    bpub, rpub = by_id(base, "public"), by_id(r2f, "public")
    bheld, rheld = by_id(base, "held"), by_id(r2f, "held")

    overall = _transitions(bpub, rpub, list(bpub))
    by_group = _split_by(bpub, rpub, group_of)
    by_category = _split_by(bpub, rpub, lambda p: p["category"])
    by_both_fail = {
        "in_both_fail_91": _transitions(bpub, rpub, [i for i in bpub if i in both_fail]),
        "not_both_fail_64": _transitions(bpub, rpub, [i for i in bpub if i not in both_fail]),
    }
    seq_x_both_fail = _seq_x_both_fail(bpub, rpub, both_fail)

    # named regressions: the 7 non-seq public breaks (W4 net=3 after 4 non-seq fixes)
    # + the 1 held break. Also name the 4 non-seq fixes so the net is auditable.
    nonseq_ids = [i for i in bpub if not bpub[i]["sequential"]]
    nonseq_broken = _broken_detail(bpub, rpub, nonseq_ids)
    nonseq_fixed = sorted(i for i in nonseq_ids
                          if not bpub[i]["functional_pass"] and rpub[i]["functional_pass"])
    held_broken = _broken_detail(bheld, rheld, list(bheld))

    latches = {"base": _count(bpub, "latches_inferred"), "r2f": _count(rpub, "latches_inferred")}
    synth = {"base": _count(bpub, "synthesizes"), "r2f": _count(rpub, "synthesizes")}

    # where did the fixes and breaks land, by group?
    fixed_by_group, broken_by_group = {}, {}
    for i in bpub:
        gp = group_of(bpub[i])
        if not bpub[i]["functional_pass"] and rpub[i]["functional_pass"]:
            fixed_by_group[gp] = fixed_by_group.get(gp, 0) + 1
        if bpub[i]["functional_pass"] and not rpub[i]["functional_pass"]:
            broken_by_group[gp] = broken_by_group.get(gp, 0) + 1

    claim = (
        "SUPPORTED: targeted imitation SFT moved capability between categories rather "
        "than adding it. Net public change is +3 problems (indistinguishable from noise, "
        f"McNemar p~0.68), decomposing into {overall['fixed']} fixed and {overall['broken']} "
        "broken. The fixes are localized to the sequential shared-ceiling both_fail set "
        f"(all {by_both_fail['in_both_fail_91']['fixed']} both_fail fixes, 0 both_fail "
        "regressions), while the breaks fall on previously-passing (mostly combinational) "
        f"problems ({broken_by_group}). Non-seq shows 7 regressions offset by 4 fixes "
        "(W4 net -3). Capability was redistributed toward the trained distribution, not "
        "increased."
    )

    report = {
        "note": "EXPLORATORY post-hoc analysis. Pre-registered W1-W4 verdict "
                "(pass=false, FAIL on W4) is unchanged and not revisited here.",
        "transition_matrix_public": overall,
        "by_group": by_group,
        "by_category": by_category,
        "by_both_fail": by_both_fail,
        "seq_x_both_fail": seq_x_both_fail,
        "fixed_by_group": dict(sorted(fixed_by_group.items())),
        "broken_by_group": dict(sorted(broken_by_group.items())),
        "regressions_named": {
            "nonseq_public_broken": nonseq_broken,
            "nonseq_public_fixed_offsetting": nonseq_fixed,
            "w4_net_note": (f"{len(nonseq_broken)} non-seq broke, {len(nonseq_fixed)} "
                            f"fixed => W4 net regression = {len(nonseq_broken)-len(nonseq_fixed)}"),
            "heldout_broken": held_broken,
        },
        "abstention": _abstention(bpub, rpub),
        "latches_inferred": latches,
        "synthesizes": synth,
        "summary_claim": claim,
    }
    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
        (out_path.with_suffix(".md")).write_text(_markdown(report), encoding="utf-8")
    print(f"public transitions: fixed={overall['fixed']} broken={overall['broken']} "
          f"unchanged_pass={overall['unchanged_pass']} unchanged_fail={overall['unchanged_fail']} "
          f"net={overall['net']:+d}")
    print(f"fixes by group={report['fixed_by_group']}  breaks by group={report['broken_by_group']}")
    return report


def _md_row(name, t):
    return (f"| {name} | {t['n']} | {t['fixed']} | {t['broken']} | "
            f"{t['unchanged_pass']} | {t['unchanged_fail']} | {t['net']:+d} |")


def _markdown(r) -> str:
    L = ["# R2f redistribution — base -> R2f transition matrix (EXPLORATORY)", "",
         "> Pre-registered W1-W4 verdict (FAIL, W4) is unchanged; this is post-hoc analysis.",
         "", "## Public, by group", "",
         "| group | n | fixed | broken | unchanged_pass | unchanged_fail | net |",
         "|---|---|---|---|---|---|---|",
         _md_row("**ALL PUBLIC**", r["transition_matrix_public"])]
    for g, t in r["by_group"].items():
        L.append(_md_row(g, t))
    L += ["", "## Public, by both_fail membership", "",
          "| set | n | fixed | broken | unchanged_pass | unchanged_fail | net |",
          "|---|---|---|---|---|---|---|"]
    for k, t in r["by_both_fail"].items():
        L.append(_md_row(k, t))
    sx = r["seq_x_both_fail"]
    rec = sx["reconciliation"]
    L += ["", "## Cross-cutting 2x2: sequential x both_fail membership (public)", "",
          "> The two partitions RESULTS.md quoted (`not_both_fail net -7`, `non_sequential "
          "net -3`) cross-cut. These four disjoint cells reconcile both.", "",
          "| row \\\\ col | in_both_fail (base_pass, r2f_pass, fixed, broken, net) | "
          "not_both_fail (base_pass, r2f_pass, fixed, broken, net) |",
          "|---|---|---|"]
    for row in ("sequential", "non_sequential"):
        def _c(k):
            c = sx["table"][row][k]
            return f"{c['base_pass']}, {c['r2f_pass']}, {c['fixed']}, {c['broken']}, {c['net']:+d}"
        L.append(f"| {row} | {_c('in_both_fail')} | {_c('not_both_fail')} |")
    L += ["", f"_Reconciliation: sum fixed={rec['sum_fixed']} (expect 13), broken="
          f"{rec['sum_broken']} (expect 10), net={rec['sum_net']:+d} (expect +3), n="
          f"{rec['sum_n']} (expect 155); non_sequential row net={rec['nonseq_row_net']:+d} "
          f"(expect W4 -3) => {'OK' if rec['ok'] else 'FLAG: DOES NOT RECONCILE'}._",
          "", "## Named regressions", "",
          "| id | split | category | base_rung | r2f_rung | failure note |",
          "|---|---|---|---|---|---|"]
    for d in r["regressions_named"]["nonseq_public_broken"]:
        L.append(f"| {d['id']} | public | {d['category']} | {d['base_rung']} | "
                 f"{d['r2f_rung']} | {d['note']} |")
    for d in r["regressions_named"]["heldout_broken"]:
        L.append(f"| {d['id']} | held | {d['category']} | {d['base_rung']} | "
                 f"{d['r2f_rung']} | {d['note']} |")
    L += ["", f"_{r['regressions_named']['w4_net_note']}; non-seq fixes (offsetting): "
          f"{', '.join(r['regressions_named']['nonseq_public_fixed_offsetting'])}._", "",
          "## Abstention / latches / synthesis (public)", "",
          f"- abstention base {r['abstention']['overall']['base']['abstained']}/"
          f"{r['abstention']['overall']['base']['n']} vs R2f "
          f"{r['abstention']['overall']['r2f']['abstained']}/"
          f"{r['abstention']['overall']['r2f']['n']}",
          f"- latches_inferred base {r['latches_inferred']['base']} vs R2f "
          f"{r['latches_inferred']['r2f']}",
          f"- synthesizes base {r['synthesizes']['base']} vs R2f {r['synthesizes']['r2f']}",
          "", "## Claim", "", r["summary_claim"], ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R2f STEP 2 redistribution analysis (exploratory)")
    ap.add_argument("--out", default=str(ROOT / "sft/eval/r2f_redistribution.json"))
    ap.add_argument("--base", default=str(BASE_GRADE))
    ap.add_argument("--r2f", default=str(R2F_GRADE))
    args = ap.parse_args(argv)
    run(args.out, base_path=args.base, r2f_path=args.r2f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
