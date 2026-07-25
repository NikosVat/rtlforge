"""Grade generations through the offline R0 verifier, split public vs held_out."""
from __future__ import annotations

import json
from pathlib import Path

from eval.harness import (
    coverage,
    grade_problem,
    latch_rate,
    overall_pass,
    pass_at_1,
    synth_clean_rate,
)

SPLITS = ("public", "held_out")


def _records(src) -> list[dict]:
    """Accept a list of dicts or a jsonl path/str and return a list of dicts."""
    if isinstance(src, (str, Path)):
        with Path(src).open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    return list(src)


def _tasks_by_id(tasks) -> dict:
    """tasks: list of task dicts, or a path / comma-string / iterable of task files."""
    if isinstance(tasks, (str, Path)):
        tasks = str(tasks).split(",")
    if tasks and isinstance(tasks[0], dict):
        problems = list(tasks)
    else:
        problems = []
        for path in tasks:
            problems.extend(_records(path))
    return {t["id"]: t for t in problems}


def _split_metrics(subset: list[dict]) -> dict:
    return {
        "n": len(subset),
        "pass_at_1": pass_at_1(subset),
        "overall_pass": overall_pass(subset),
        "coverage": coverage(subset),
        "synth_clean_rate": synth_clean_rate(subset),
        "latch_rate": latch_rate(subset),
    }


def grade_file(generations, tasks, out_dir=None, *, timeout_s: float = 10.0) -> dict:
    """Grade every generation; return per-split summary. Optionally write files.

    generations: list of {id, split, rtl, abstained} or a generations.jsonl path.
    tasks: task dicts or task jsonl file(s) — used to look up testbench/reference by id.
    Writes graded.jsonl + summary.json to out_dir when given (idempotent overwrite).
    """
    gens = _records(generations)
    by_id = _tasks_by_id(tasks)

    graded = []
    for g in gens:
        r = grade_problem(by_id[g["id"]], g.get("rtl") or "",
                          abstained=g["abstained"], timeout_s=timeout_s)
        r["split"] = g["split"]
        graded.append(r)

    summary = {s: _split_metrics([r for r in graded if r["split"] == s]) for s in SPLITS}

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "graded.jsonl").open("w", encoding="utf-8") as f:
            for r in graded:
                f.write(json.dumps(r) + "\n")
        with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary
