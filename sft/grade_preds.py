"""Offline grader for a Kaggle SFT run: join preds.jsonl -> eval problems, run the
EXISTING hermetic R0 verifier, report per-split pass@1 + ladder counts.

    python sft/grade_preds.py --preds <path.jsonl> [--split held|public|both]

Reuses R1's parser (bake.prompts.extract_rtl) and the R1/R2 verifier oracle
(eval.harness.grade_problem) — no verifier or parser is reimplemented here. Runs
with no network; the verifier's hard timeout is honored via `timeout_s`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bake.prompts import extract_rtl
from eval.harness import SIGNAL_NAMES, grade_problem, pass_at_1
from sft import preds_schema

# Canonical preds split -> the eval split file it grades against.
SPLIT_FILES = {
    preds_schema.HELD: "eval/tasks/held_out.jsonl",
    preds_schema.PUBLIC: "eval/tasks/public.jsonl",
}
DEFAULT_REPORT = "sft/out/grade_report.json"


def _tasks_by_id(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return {t["id"]: t for t in (json.loads(line) for line in f if line.strip())}


def grade(preds_rows, tasks_by_id, *, timeout_s: float = 10.0) -> list[dict]:
    """Grade preds rows against tasks joined by id. Returns eval.harness result dicts."""
    results = []
    for row in preds_rows:
        preds_schema.validate_row(row)
        task = tasks_by_id[row["id"]]  # KeyError = schema drift, surfaced loudly
        rtl, abstained = extract_rtl(row["completion"])
        r = grade_problem(task, rtl or "", abstained=abstained, timeout_s=timeout_s)
        r["split"] = row["split"]
        results.append(r)
    return results


def _summarize(results) -> dict:
    """Per-split pass@1 + ladder counts from graded results."""
    return {
        "n": len(results),
        "attempted": sum(1 for r in results if not r["abstained"]),
        "pass_at_1": pass_at_1(results),
        "ladder": {name: sum(1 for r in results if r["signals"][name])
                   for name in SIGNAL_NAMES},
    }


def run(preds_path, split="both", *, timeout_s: float = 10.0,
        out_path=DEFAULT_REPORT) -> dict:
    rows = preds_schema.read(preds_path)
    wanted = preds_schema.SPLITS if split == "both" else (split,)

    report = {}
    for s in wanted:
        srows = [r for r in rows if r["split"] == s]
        if not srows:
            continue
        results = grade(srows, _tasks_by_id(SPLIT_FILES[s]), timeout_s=timeout_s)
        report[s] = _summarize(results)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    for s, m in report.items():
        lad = m["ladder"]
        print(f"{s}: pass@1={m['pass_at_1']:.3f}  n={m['n']} attempted={m['attempted']}  "
              f"compiles={lad['compiles']} simulates={lad['simulates']} "
              f"tests_passed={lad['tests_passed']} synthesizes={lad['synthesizes']} "
              f"latches_inferred={lad['latches_inferred']}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="Grade SFT preds.jsonl offline (R0 verifier)")
    ap.add_argument("--preds", required=True, help="path to preds.jsonl")
    ap.add_argument("--split", choices=[*preds_schema.SPLITS, "both"], default="both")
    ap.add_argument("--timeout", type=float, default=10.0, help="per-problem verifier timeout (s)")
    ap.add_argument("--out", default=DEFAULT_REPORT, help="report json path")
    args = ap.parse_args(argv)
    run(args.preds, args.split, timeout_s=args.timeout, out_path=args.out)


if __name__ == "__main__":
    main()
