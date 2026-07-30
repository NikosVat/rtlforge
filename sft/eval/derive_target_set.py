"""Freeze the W2 localization target set BEFORE any R2f number exists.

The R2f verdict's W2 checks that the public gain is LOCALIZED to the sequential
problems the programmatic corpus targets — the shared-ceiling "both_fail"
problems that NEITHER the R1 base NOR the R2e SFT could solve. That set is a
pre-registered constant: it must be derived and committed now, so R2f-3 has zero
discretion over which problems count.

Definition (identical to sft/compare_outputs.py):
  both_fail      = public problems the R1 base fails AND the R2e 3-epoch SFT fails
  target (bf_seq)= both_fail INTERSECT is_sequential(reference)   (objective:
                   'posedge'/'negedge' appears in the golden reference)

Reuses the R0 verifier (eval.harness.grade_problem), the R1 parser
(bake.prompts.extract_rtl), and the R2e category taggers — no new grading path.
Grades the R2e preds LIVE (not via the audit cache) so the count reproduces
compare_outputs.py exactly; therefore run INSIDE the verifier container:

    MSYS_NO_PATHCONV=1 docker run --rm --network none -v "$(pwd -W):/w" -w /w \
        rtlforge-verifier:r0 python sft/eval/derive_target_set.py

Idempotent: byte-identical output on re-run (sorted ids, sorted keys).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # bake/ eval/ sft/ importable regardless of launch dir

from bake.prompts import extract_rtl  # noqa: E402
from eval.harness import grade_problem  # noqa: E402
from sft.audit_corpus import is_sequential, tag_category  # noqa: E402
PUBLIC = ROOT / "eval/tasks/public.jsonl"
BASE_GRADED = ROOT / "bake/runs/qwen2.5-coder-7b/graded.jsonl"   # R1 base, per-problem
R2E_PREDS = ROOT / "sft/runs/r2e_7b/preds.jsonl"                 # R2e 3-epoch preds
OUT = ROOT / "sft/eval/r2f_target_set.json"


def _read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def derive(*, timeout_s: float = 10.0) -> dict:
    tasks = {r["id"]: r for r in _read(PUBLIC)}
    base_pass = {r["id"]: bool(r["functional_pass"])
                 for r in _read(BASE_GRADED) if r.get("split") == "public"}
    r2e = {r["id"]: r for r in _read(R2E_PREDS) if r.get("split") == "public"}

    r2e_pass = {}
    for pid, task in tasks.items():
        rtl, ab = extract_rtl(r2e[pid]["completion"])
        g = grade_problem(task, rtl or "", abstained=ab, timeout_s=timeout_s)
        r2e_pass[pid] = bool(g["functional_pass"])

    both_fail = [pid for pid in tasks
                 if not base_pass[pid] and not r2e_pass[pid]]
    target = sorted(pid for pid in both_fail
                    if is_sequential(tasks[pid].get("reference", "")))

    return {
        "provenance": {
            "definition": "public problems failed by BOTH R1 base and R2e 3-epoch SFT, "
                          "intersected with is_sequential(reference)",
            "base_grade": str(BASE_GRADED.relative_to(ROOT)),
            "r2e_preds": str(R2E_PREDS.relative_to(ROOT)),
            "verifier": "r0 (grade_problem, live in-container)",
            "note": "Frozen pre-registration for R2f verdict W2. Do NOT edit by hand.",
        },
        "base_public_pass": sum(base_pass.values()),
        "r2e_public_pass": sum(r2e_pass.values()),
        "both_fail_count": len(both_fail),
        "both_fail_ids": sorted(both_fail),   # full 91 (seq+non-seq); target_ids is the seq subset
        "target_count": len(target),
        "target_ids": target,
        "by_category": dict(sorted(Counter(tag_category(tasks[p]) for p in target).items())),
    }


def main() -> int:
    out = derive()
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"both_fail={out['both_fail_count']} target(bf_seq)={out['target_count']} "
          f"-> {OUT.relative_to(ROOT)}")
    print(f"by_category={out['by_category']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
