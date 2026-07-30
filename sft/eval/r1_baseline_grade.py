"""Reshape the canonical R1 base grade into grade_r2f's nested format for the verdict.

r2f_verdict.py reads BOTH grades in sft.eval.grade_r2f format (splits -> public/held ->
problems[]). The R2f grade is produced by grade_r2f directly, but the R1 baseline was
graded during the bake-off and lives as a flat per-problem JSONL:
    bake/runs/qwen2.5-coder-7b/graded.jsonl   (the SAME file derive_target_set.py trusts)

This is a lossless reshape of that authoritative verifier result — it re-grades NOTHING
(functional_pass/abstained are the R1 verifier's own verdicts). It only:
  - nests problems under splits, renaming the held split held_out -> held (preds_schema.HELD),
  - adds the objective `sequential` tag (is_sequential on the task reference) that the
    W4 non-seq subset needs, matching how grade_r2f tags every problem.

Run offline (no training deps):  python -m sft.eval.r1_baseline_grade
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

from eval.harness import SIGNAL_NAMES, pass_at_1  # noqa: E402
from sft import preds_schema  # noqa: E402
from sft.audit_corpus import is_sequential, tag_category  # noqa: E402

BASE_GRADED = ROOT / "bake/runs/qwen2.5-coder-7b/graded.jsonl"
TASK_FILES = {preds_schema.PUBLIC: ROOT / "eval/tasks/public.jsonl",
              preds_schema.HELD: ROOT / "eval/tasks/held_out.jsonl"}
OUT = ROOT / "sft/runs/r2f_7b/r1_baseline_grade.json"
# graded.jsonl uses the bake-off split name; grade_r2f/verdict use preds_schema.HELD.
SPLIT_REMAP = {"public": preds_schema.PUBLIC, "held_out": preds_schema.HELD}


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _summary(results):
    return {
        "n": len(results),
        "attempted": sum(1 for r in results if not r["abstained"]),
        "abstained": sum(1 for r in results if r["abstained"]),
        "functional_pass": sum(1 for r in results if r["functional_pass"]),
        "pass_at_1": pass_at_1(results),
        "ladder": {n: sum(1 for r in results if r["signals"].get(n)) for n in SIGNAL_NAMES},
    }


def build():
    graded = _read_jsonl(BASE_GRADED)
    tasks = {s: {t["id"]: t for t in _read_jsonl(f)} for s, f in TASK_FILES.items()}
    by_split: dict[str, list[dict]] = {preds_schema.PUBLIC: [], preds_schema.HELD: []}
    for g in graded:
        split = SPLIT_REMAP[g["split"]]
        task = tasks[split][g["id"]]
        by_split[split].append({
            "id": g["id"],
            "split": split,
            "functional_pass": g["functional_pass"],
            "abstained": g["abstained"],
            "signals": g["signals"],
            "synth_clean": g.get("synth_clean"),
            "timed_out": g.get("timed_out"),
            "sequential": is_sequential(task.get("reference", "")),
            "category": tag_category(task),
        })
    note = "R1 baseline reshaped from bake-off graded.jsonl; not re-graded"
    return {
        "config_check": {"note": note},
        "splits": {s: {"summary": _summary(p), "problems": p} for s, p in by_split.items()},
    }


def main():
    report = build()
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for s, blk in report["splits"].items():
        m = blk["summary"]
        print(f"{s}: pass@1={m['pass_at_1']:.3f} functional_pass={m['functional_pass']} n={m['n']}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
