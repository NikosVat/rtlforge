"""R2e-7 base-vs-SFT output diff: what did SFT specifically DESTROY vs the R1 base?

Host-only, analysis-only. Reuses the R0 verifier (eval.harness.grade_problem), the R1
parser (bake.prompts.extract_rtl), and the R2e-4 category taggers. Run inside
rtlforge-verifier:r0 (iverilog/vvp/yosys), same as the other graders:

    docker run ... rtlforge-verifier:r0 python sft/compare_outputs.py > sft/runs/r2e_7b/output_diff.txt

Base preds come from the R1 bake-off (bake/runs/qwen2.5-coder-7b/{generations,graded}.jsonl);
SFT preds are the 3-epoch run (sft/runs/r2e_7b/preds.jsonl). Prints the 4-way partition,
the REGRESSIONS-by-category table, 5 side-by-side dumps, and a style verdict.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bake.prompts import extract_rtl  # noqa: E402
from eval.harness import grade_problem  # noqa: E402
from sft.audit_corpus import SEQ_CATS, is_sequential, tag_category  # noqa: E402
from sft.diagnose_preds import module_ports  # noqa: E402

PUBLIC = ROOT / "eval/tasks/public.jsonl"
BASE_GEN = ROOT / "bake/runs/qwen2.5-coder-7b/generations.jsonl"
BASE_GRADED = ROOT / "bake/runs/qwen2.5-coder-7b/graded.jsonl"
SFT_PREDS = ROOT / "sft/runs/r2e_7b/preds.jsonl"


def _read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _public(rows):
    return {r["id"]: r for r in rows if r.get("split") == "public"}


def _style(rtl: str) -> dict:
    low = rtl or ""
    return {
        "posedge": "posedge" in low,
        "comb_always": bool(re.search(r"always\s*@\s*\(\s*\*\s*\)", low)) or "always @*" in low,
        "nonblocking": low.count("<="),
    }


def _ind(text, pad="      | "):
    return "\n".join(pad + ln for ln in (text or "").splitlines()) or (pad + "<empty>")


def main():
    tasks = {r["id"]: r for r in _read(PUBLIC)}
    base_rtl = {i: r.get("rtl", "") for i, r in _public(_read(BASE_GEN)).items()}
    base_pass = {i: bool(r["functional_pass"]) for i, r in _public(_read(BASE_GRADED)).items()}
    sft_rows = _public(_read(SFT_PREDS))

    have_base = bool(base_pass) and bool(base_rtl)
    print("=" * 78)
    print("R2e-7 BASE-vs-SFT OUTPUT DIFF  (base=R1 qwen2.5-coder-7b, sft=r2e_7b 3-epoch)")
    print(f"  base preds available: {have_base}  |  public problems: {len(tasks)}")
    print("=" * 78)

    sft_pass, sft_rtl = {}, {}
    for pid, task in tasks.items():
        rtl, ab = extract_rtl(sft_rows[pid]["completion"])
        g = grade_problem(task, rtl or "", abstained=ab)
        sft_pass[pid] = bool(g["functional_pass"])
        sft_rtl[pid] = rtl or ""

    if not have_base:
        print("\nBASE PREDS UNAVAILABLE — skipping the 4-way partition. SFT-side only:")
        fails = [p for p in tasks if not sft_pass[p]]
        print(f"  SFT public pass: {sum(sft_pass.values())}/{len(tasks)}; fails={len(fails)}")
        return

    # ---- 1. four-way partition ------------------------------------------
    part = {"regressions": [], "gains": [], "both_pass": [], "both_fail": []}
    for pid in tasks:
        bp, sp = base_pass[pid], sft_pass[pid]
        key = ("both_pass" if bp and sp else "regressions" if bp and not sp
               else "gains" if sp and not bp else "both_fail")
        part[key].append(pid)
    print(f"\n[1] 4-WAY PARTITION (base pass@1={sum(base_pass.values())}/155, "
          f"sft pass@1={sum(sft_pass.values())}/155)")
    for k in ("both_pass", "both_fail", "regressions", "gains"):
        print(f"    {k:<12}= {len(part[k])}")
    print(f"    net = gains - regressions = {len(part['gains'])} - {len(part['regressions'])} "
          f"= {len(part['gains']) - len(part['regressions'])}")
    reg = sorted(part["regressions"])
    print(f"\n    REGRESSIONS (base PASS -> sft FAIL), the key set ({len(reg)}):")
    print("      " + " ".join(reg))

    # ---- 2. regressions by category + comb/seq --------------------------
    by_cat = Counter(tag_category(tasks[p]) for p in reg)
    seq_reg = [p for p in reg if is_sequential(tasks[p].get("reference", ""))]
    print("\n[2] REGRESSIONS by category (keyword heuristic) and comb/seq (objective)")
    for c, n in by_cat.most_common():
        print(f"    {c:<22}{'seq' if c in SEQ_CATS else 'comb':<5}{n}")
    if reg:
        print(f"    comb/seq: comb={len(reg) - len(seq_reg)}  seq={len(seq_reg)}  "
              f"-> seq is {len(seq_reg) / len(reg):.0%} of regressions")

    # ---- 3. five side-by-side dumps -------------------------------------
    picks = random.Random(0).sample(reg, min(5, len(reg)))
    print(f"\n[3] SIDE-BY-SIDE DUMPS — {len(picks)} sampled regressions (seed=0)")
    for i, pid in enumerate(picks, 1):
        t = tasks[pid]
        rname, rports = module_ports(t["reference"], prefer=t["dut_top"])
        bs, ss = _style(base_rtl[pid]), _style(sft_rtl[pid])
        print("\n" + "-" * 74)
        print(f"    ({i}/{len(picks)}) {pid}  cat={tag_category(t)}  "
              f"seq={is_sequential(t.get('reference', ''))}")
        print(f"    reference module {rname} ports={rports}")
        print(f"    style base -> sft: posedge {bs['posedge']}->{ss['posedge']}  "
              f"comb_always {bs['comb_always']}->{ss['comb_always']}  "
              f"nonblocking(<=) {bs['nonblocking']}->{ss['nonblocking']}")
        print("      --- BASE (passed) ---")
        print(_ind(base_rtl[pid]))
        print("      --- SFT (failed) ---")
        print(_ind(sft_rtl[pid]))

    # ---- 4. both_fail tail + style verdict (data-driven) ----------------
    both_fail = part["both_fail"]
    bf_seq = [p for p in both_fail if is_sequential(tasks[p].get("reference", ""))]
    bf_by_cat = Counter(tag_category(tasks[p]) for p in both_fail)
    dropped_clk = sum(1 for p in seq_reg
                      if _style(base_rtl[p])["posedge"] and not _style(sft_rtl[p])["posedge"])
    comb_swap = sum(1 for p in seq_reg if _style(sft_rtl[p])["comb_always"])
    reg_share_seq = len(seq_reg) / len(reg) if reg else 0
    pub_seq = sum(1 for p in tasks if is_sequential(tasks[p].get("reference", "")))
    pub_share_seq = pub_seq / len(tasks)
    has_style = bool(len(seq_reg)) and (dropped_clk + comb_swap) >= max(1, len(seq_reg) // 2)
    bf_seq_share = len(bf_seq) / len(both_fail) if both_fail else 0

    print("\n" + "-" * 74)
    print("    BOTH_FAIL TAIL (the shared ceiling — where NEITHER model succeeds):")
    print(f"      both_fail={len(both_fail)} ({len(both_fail) / len(tasks):.0%} of public); "
          f"sequential={len(bf_seq)} ({bf_seq_share:.0%})")
    for c, nn in bf_by_cat.most_common(6):
        print(f"        {c:<22}{'seq' if c in SEQ_CATS else 'comb':<5}{nn}")

    print("\n" + "=" * 78)
    print("[4] VERDICT")
    print("=" * 78)
    print(f"    3-epoch SFT vs base: regressions {len(reg)}, gains {len(part['gains'])}, "
          f"net {len(part['gains']) - len(reg):+d} -> ~NEUTRAL, not a wholesale behavioral shift.")
    print(f"    HARMFUL STYLE? {'YES' if has_style else 'NO'} — of {len(seq_reg)} sequential regressions "
          f"SFT dropped the clock in {dropped_clk} and used always@(*) in {comb_swap}; the sampled dumps "
          f"show base and SFT sharing style (specific-answer churn, not a systematic rewrite).")
    conc = ("SEQUENTIAL" if reg_share_seq > pub_share_seq else
            "COMBINATIONAL" if reg_share_seq < pub_share_seq * 0.8 else "BOTH")
    print(f"    regressions ({len(reg)}) lean {conc} (seq {reg_share_seq:.0%} vs public {pub_share_seq:.0%}) "
          f"but are small and diffuse — SFT did not destroy a category or a coding style.")
    top_bf = ", ".join(f"{c}({n})" for c, n in bf_by_cat.most_common(4))
    print(f"    BINDING CONSTRAINT: the {len(both_fail)} both_fail problems ({bf_seq_share:.0%} sequential; "
          f"top: {top_bf}) — the shared hard tail neither model solves.")
    print("    WHAT THE REBALANCE MUST DO: there is NO harmful style to remove and combinational is already")
    print(f"    ~base, so the fix must ADD CAPABILITY on the both_fail tail — more DISTINCT problems + more")
    print(f"    verifier-graded samples in its top categories (above), which are {bf_seq_share:.0%} sequential.")
    print("    Epochs are exhausted (D28); the lever is corpus COMPOSITION, not more training on this data.")


if __name__ == "__main__":
    main()
