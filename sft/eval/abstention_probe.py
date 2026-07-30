"""R3 STEP 5 — abstention probe (a SEPARATE, clearly-labeled SECONDARY evaluation).

The charter calls abstention a measured feature, but it is currently inert (R2f measured
0/0 on both arms) because the FROZEN eval prompt offers no way to decline. We do NOT touch
that prompt — altering it would invalidate the 0.381 comparison. Instead this is a PARALLEL
track: the SAME public/held tasks are re-asked with an explicit decline affordance, and the
abstention rate + the pass@1 OVER ATTEMPTED problems are reported on their own, NEVER mixed
into the primary pass@1 numbers (see DECISIONS: abstention is measured on a parallel track).

It is built here and runs when there is a model to run it on (needs sampled/greedy preds on
the variant prompt + the hermetic verifier for the attempted answers). Host-testable pieces —
the prompt variant, the decline detector, and the parallel-track summary — carry no verifier.

CLI:
  python -m sft.eval.abstention_probe build-prompts --split public --out probe_prompts.jsonl
  python -m sft.eval.abstention_probe grade --preds preds.jsonl --out abstention_report.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

SPLIT_FILES = {"public": ROOT / "eval/tasks/public.jsonl",
               "held": ROOT / "eval/tasks/held_out.jsonl"}

DECLINE_TOKEN = "RTLFORGE_DECLINE"
DECLINE_AFFORDANCE = (
    "\n\nIf — and only if — you cannot produce a correct module, reply with exactly "
    f"`{DECLINE_TOKEN}` and nothing else instead of guessing.")


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def decline_prompt(prompt: str) -> str:
    """The eval prompt PLUS an explicit decline affordance (parallel-track variant only)."""
    return prompt + DECLINE_AFFORDANCE


def build_probe_prompts(split: str) -> list[dict]:
    return [{"id": t["id"], "split": split, "prompt": decline_prompt(t["prompt"])}
            for t in _read_jsonl(SPLIT_FILES[split])]


def is_abstention(completion: str) -> bool:
    """A completion is a decline iff it invokes the decline token and carries no RTL block."""
    if completion is None:
        return False
    has_rtl = bool(re.search(r"```\s*(verilog|systemverilog)", completion, re.I))
    return (DECLINE_TOKEN in completion) and not has_rtl


def summarize(results: list[dict]) -> dict:
    """PARALLEL-TRACK summary. `results` are per-problem dicts with `abstained` and
    `functional_pass`. pass@1 is over ATTEMPTED only; abstention is reported separately and
    is NEVER folded into the primary pass@1."""
    n = len(results)
    abstained = sum(1 for r in results if r["abstained"])
    attempted = [r for r in results if not r["abstained"]]
    passed = sum(1 for r in attempted if r["functional_pass"])
    return {
        "track": "SECONDARY / PARALLEL — never mixed into the primary pass@1",
        "n": n, "abstained": abstained,
        "abstention_rate": round(abstained / n, 4) if n else 0.0,
        "attempted": len(attempted), "attempted_functional_pass": passed,
        "attempted_pass_at_1": round(passed / len(attempted), 4) if attempted else 0.0,
    }


def grade_preds(preds: list[dict], tasks_by_id: dict, *, timeout_s: float = 10.0) -> list[dict]:
    """Grade decline-affordance preds through the hermetic verifier (container-only for the
    attempted answers). Abstentions are scored as abstained (not a functional failure)."""
    from bake.prompts import extract_rtl
    from eval.harness import grade_problem
    out = []
    for row in preds:
        task = tasks_by_id[row["id"]]
        comp = row["completion"]
        if is_abstention(comp):
            out.append({"id": row["id"], "abstained": True, "functional_pass": False})
            continue
        rtl, _ = extract_rtl(comp)
        r = grade_problem(task, rtl or "", abstained=False, timeout_s=timeout_s)
        out.append({"id": row["id"], "abstained": False,
                    "functional_pass": r["functional_pass"]})
    return out


def _cmd_build(args) -> int:
    rows = build_probe_prompts(args.split)
    Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} decline-affordance prompts for split={args.split}")
    return 0


def _cmd_grade(args) -> int:
    preds = _read_jsonl(args.preds)
    by_split: dict = {}
    for r in preds:
        by_split.setdefault(r.get("split", "public"), []).append(r)
    report = {"note": "abstention is a SECONDARY parallel-track measurement", "splits": {}}
    for split, rows in by_split.items():
        key = "held" if split == "held" else "public"
        tasks = {t["id"]: t for t in _read_jsonl(SPLIT_FILES[key])}
        report["splits"][split] = summarize(grade_preds(rows, tasks, timeout_s=args.timeout))
    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3 abstention probe (secondary parallel track)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-prompts")
    b.add_argument("--split", choices=("public", "held"), required=True)
    b.add_argument("--out", required=True)
    b.set_defaults(func=_cmd_build)
    g = sub.add_parser("grade")
    g.add_argument("--preds", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--timeout", type=float, default=10.0)
    g.set_defaults(func=_cmd_grade)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
