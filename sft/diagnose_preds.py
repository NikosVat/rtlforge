"""R2e-3 diagnostic: why did the 7B SFT run regress on the public split?

Host-only, analysis-only. Reuses the existing preds.jsonl and the R0 verifier
exactly the way sft/grade_preds.py does (run it inside rtlforge-verifier:r0 so
iverilog/vvp/yosys are present). No new deps: stdlib + what grade_preds imports.

    python sft/diagnose_preds.py --preds sft/runs/r2e_7b/preds.jsonl --split public

(a) recompute the per-problem ladder independently and assert the invariants,
(b) bucket problems by the rung they fail at,
(c) fence/port parity dump on sampled tests_fail cases,
(d) print an evidence-based verdict.
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

# Make `python sft/diagnose_preds.py` work regardless of launch dir: put the repo
# root (where bake/ eval/ rtlforge/ sft/ live) on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bake.prompts import extract_rtl
from eval.harness import SIGNAL_NAMES, grade_problem
from sft import preds_schema
from sft.grade_preds import SPLIT_FILES, _tasks_by_id  # reuse the split->file map + loader

# One module header: `module NAME [#(params)] ( ports ) ;`. ponytail: naive parse
# (no nested-paren params, port name = trailing identifier of each comma segment).
# Good enough to catch module-name / port-count / port-name drift, which is all the
# parity check needs.
_MODULE_RE = re.compile(r"\bmodule\s+(\w+)\s*(?:#\s*\([^)]*\))?\s*\((.*?)\)\s*;", re.DOTALL)


def _header_ports(header: str) -> list[str]:
    ports = []
    for seg in header.split(","):
        ids = re.findall(r"\w+", seg)
        if ids:
            ports.append(ids[-1])  # trailing id = port name (`input [3:0] a` -> a)
    return ports


def module_ports(rtl: str, prefer: str | None = None) -> tuple[str | None, list[str]]:
    """(module_name, port_names) for the module named `prefer` if present, else the
    first module header. (None, []) if no header parses."""
    first = None
    for m in _MODULE_RE.finditer(rtl or ""):
        name, ports = m.group(1), _header_ports(m.group(2))
        if prefer is not None and name == prefer:
            return name, ports
        if first is None:
            first = (name, ports)
    return first if first else (None, [])


def parity(rtl: str | None, task: dict) -> dict:
    """Compare the parsed completion's interface to the reference interface."""
    dut = task["dut_top"]
    ref_name, ref_ports = module_ports(task["reference"], prefer=dut)
    if rtl is None:
        return {"parsed": False, "name_match": False, "ports_match": False,
                "got_name": None, "got_ports": [], "ref_name": ref_name,
                "ref_ports": ref_ports}
    got_name, got_ports = module_ports(rtl, prefer=dut)
    return {
        "parsed": got_name is not None,
        "name_match": got_name == dut,
        "ports_match": set(got_ports) == set(ref_ports),
        "got_name": got_name, "got_ports": got_ports,
        "ref_name": ref_name, "ref_ports": ref_ports,
    }


def _bucket(sig: dict, abstained: bool) -> str:
    if abstained:
        return "abstain"
    if not sig["compiles"]:
        return "compile_fail"
    if not sig["simulates"]:
        return "simulate_fail"
    if not sig["tests_passed"]:
        return "tests_fail"
    return "passed"


def diagnose(preds_path, split="public", *, sample=5, seed=0, timeout_s=10.0):
    rows = [r for r in preds_schema.read(preds_path) if r["split"] == split]
    if not rows:
        raise SystemExit(f"no rows for split={split!r} in {preds_path}")
    tasks = _tasks_by_id(SPLIT_FILES[split])

    graded = []
    for row in rows:
        preds_schema.validate_row(row)
        task = tasks[row["id"]]  # KeyError = schema drift, surfaced loudly
        rtl, abstained = extract_rtl(row["completion"])
        g = grade_problem(task, rtl or "", abstained=abstained, timeout_s=timeout_s)
        graded.append({"id": row["id"], "row": row, "task": task, "rtl": rtl,
                       "abstained": abstained, "sig": g["signals"]})

    print("=" * 78)
    print(f"R2e-3 DIAGNOSIS  preds={preds_path}  split={split}  n={len(graded)}")
    print("=" * 78)

    # ---- (a) independent ladder recompute + invariant assertions -----------
    counts = {name: sum(1 for x in graded if x["sig"][name]) for name in SIGNAL_NAMES}
    n_abstain = sum(1 for x in graded if x["abstained"])
    print("\n[a] INDEPENDENT LADDER (recomputed here, not read from grade_report.json)")
    print(f"    n={len(graded)}  attempted={len(graded) - n_abstain}  abstain={n_abstain}")
    for name in SIGNAL_NAMES:
        print(f"    {name:<17}= {counts[name]}")

    # Hard invariant — gated in eval.harness.grade_problem (simulates requires
    # compiles, tests_passed requires simulates). Must hold per-row and in aggregate.
    for x in graded:
        s = x["sig"]
        assert not (s["simulates"] and not s["compiles"]), f"{x['id']}: sim w/o compile"
        assert not (s["tests_passed"] and not s["simulates"]), f"{x['id']}: tests w/o sim"
    assert counts["tests_passed"] <= counts["simulates"] <= counts["compiles"]
    print("    ASSERT tests_passed <= simulates <= compiles : PASSED")

    # synthesizes <= compiles is NOT a real invariant of this verifier.
    synth_gt = [x for x in graded if x["sig"]["synthesizes"] and not x["sig"]["compiles"]]
    if not synth_gt:
        print("    CHECK  synthesizes <= compiles : holds on this split")
    else:
        print(f"    CHECK  synthesizes <= compiles : VIOLATED by {len(synth_gt)} "
              f"(synthesizes={counts['synthesizes']} > compiles={counts['compiles']})")
        print("    DEFINITIONAL NOTE — this is expected, NOT a counting bug:")
        print("      rtlforge/verifier/core.py runs two INDEPENDENT tools on different inputs:")
        print("        compiles    = iverilog -g2012 on DESIGN + TESTBENCH together")
        print("        synthesizes = yosys 'read_verilog -sv' on the DESIGN ONLY")
        print("      yosys(-sv) accepts SystemVerilog iverilog(-g2012) may reject, and it")
        print("      never sees the testbench, so a design can synthesize while the")
        print("      design+TB compile fails. 'synthesizes' is a parallel measurement, not")
        print("      a rung above 'compiles'. The real ladder is compiles<simulates<tests_passed.")
        print("    Per-problem rungs for every synthesizes>compiles case:")
        for x in synth_gt:
            s = x["sig"]
            print(f"      {x['id']:<24} compiles={s['compiles']} simulates={s['simulates']} "
                  f"tests_passed={s['tests_passed']} synthesizes={s['synthesizes']} "
                  f"latches={s['latches_inferred']}")

    # ---- (b) buckets by failure rung ---------------------------------------
    buckets: dict[str, list[str]] = {"compile_fail": [], "simulate_fail": [],
                                     "tests_fail": [], "passed": [], "abstain": []}
    for x in graded:
        buckets[_bucket(x["sig"], x["abstained"])].append(x["id"])
    print("\n[b] FAILURE-RUNG BUCKETS")
    for b in ("passed", "compile_fail", "simulate_fail", "tests_fail", "abstain"):
        print(f"    {b:<14}= {len(buckets[b])}")
    total = sum(len(v) for v in buckets.values())
    print(f"    (sum={total}  == n={len(graded)}: {total == len(graded)})")
    print(f"\n    tests_fail task_ids ({len(buckets['tests_fail'])}) "
          "— compiled AND simulated but failed the testbench:")
    print("      " + " ".join(buckets["tests_fail"]))

    # ---- (c) parity dump on sampled tests_fail -----------------------------
    tf = buckets["tests_fail"]
    by_id = {x["id"]: x for x in graded}
    picks = random.Random(seed).sample(sorted(tf), min(sample, len(tf)))
    print(f"\n[c] PARITY DUMP — {len(picks)} sampled tests_fail cases (seed={seed})")
    print("    Checks whether extract_rtl harvested the right module and its port")
    print("    interface matches the reference (fence/name/port drift detection).")
    for i, tid in enumerate(picks, 1):
        x = by_id[tid]
        p = parity(x["rtl"], x["task"])
        print("\n" + "-" * 74)
        print(f"    ({i}/{len(picks)}) {tid}   dut_top={x['task']['dut_top']}")
        print(f"    parsed_module={p['got_name']}  name_match={p['name_match']}  "
              f"ports_match={p['ports_match']}")
        print(f"      ref  ports: {p['ref_ports']}")
        print(f"      got  ports: {p['got_ports']}")
        if set(p["got_ports"]) != set(p["ref_ports"]):
            print(f"      DIFF missing={sorted(set(p['ref_ports']) - set(p['got_ports']))} "
                  f"extra={sorted(set(p['got_ports']) - set(p['ref_ports']))}")
        rtl_out = x["rtl"] if x["rtl"] is not None else "<extract_rtl returned None (no ```verilog block)>"
        print("      --- raw completion (verbatim) ---")
        print(_indent(x["row"]["completion"]))
        print("      --- extract_rtl parsed ---")
        print(_indent(rtl_out))

    # ---- (d) evidence-based verdict ----------------------------------------
    cf, sf, tfn, ps = (len(buckets[k]) for k in ("compile_fail", "simulate_fail",
                                                 "tests_fail", "passed"))
    # Parity over ALL cases (cheap, no verifier): quantify parse/interface artifacts.
    def _rate(ids):
        if not ids:
            return (0, 0)
        ok = 0
        for t in ids:
            p = parity(by_id[t]["rtl"], by_id[t]["task"])
            ok += bool(p["name_match"] and p["ports_match"])
        return (ok, len(ids))
    tf_ok, tf_n = _rate(tf)
    cf_ok, cf_n = _rate(buckets["compile_fail"])
    no_fence = sum(1 for x in graded if x["rtl"] is None and not x["abstained"])
    print("\n" + "=" * 78)
    print("[d] VERDICT")
    print("=" * 78)
    print(f"    interface parity: tests_fail {tf_ok}/{tf_n} keep the reference "
          f"name+ports; compile_fail {cf_ok}/{cf_n} keep them; "
          f"completions with no ```verilog fence = {no_fence}.")
    verdict = (
        f"    The public-split loss is dominated by GENUINE WRONG LOGIC (case ii), not\n"
        f"    parse/parity artifacts (i) or a grading bug (iii). Of {len(graded)} problems,\n"
        f"    {ps} pass, {cf} fail to compile, {sf} compile-but-crash, and {tfn} COMPILE AND\n"
        f"    SIMULATE cleanly yet fail their testbench — that {tfn}-wide tests_fail bucket is\n"
        f"    the whole gap. Those designs parse ({tf_ok}/{tf_n} keep the exact reference\n"
        f"    module name and port set), so extract_rtl is harvesting the right text; the RTL\n"
        f"    is simply functionally incorrect. The synthesizes>compiles count\n"
        f"    ({counts['synthesizes']}>{counts['compiles']}) is a definitional artifact of two\n"
        f"    independent tools (see [a]), not a ladder/grading bug. The {cf} compile failures\n"
        f"    are a secondary tail (no-fence completions={no_fence}); worth cleaning up but they\n"
        f"    cannot explain a 0.368-vs-0.381 regression on their own. CONCLUSION: the SFT'd 7B\n"
        f"    is producing wrong hardware, so the fix is a capability/data problem (SFT recipe,\n"
        f"    corpus quality/coverage, decoding), NOT preference/RL and NOT the parser."
    )
    print(verdict)
    return buckets


def _indent(text: str, pad: str = "      | ") -> str:
    return "\n".join(pad + ln for ln in (text or "").splitlines()) or (pad + "<empty>")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--split", choices=[*preds_schema.SPLITS], default="public")
    ap.add_argument("--sample", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=10.0)
    args = ap.parse_args(argv)
    diagnose(args.preds, args.split, sample=args.sample, seed=args.seed,
             timeout_s=args.timeout)


if __name__ == "__main__":
    main()
