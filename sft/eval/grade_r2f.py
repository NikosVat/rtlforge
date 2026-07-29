"""R2f offline grader — committed now, UNRUN. R2f-3 merely invokes it.

Grades a Kaggle preds.jsonl on THREE splits — public, held-out, and the probe —
through the EXACT R1c/R2e grading path (bake.prompts.extract_rtl -> the hermetic
R0 verifier eval.harness.grade_problem). Nothing about decoding or grading is
re-tuned here; a silent decode change would invalidate the 0.381 comparison, so
this asserts the R2f run's decode config equals R1c's recorded config and FAILS
LOUDLY otherwise.

Per-problem output is exhaustive so the verdict (sft/eval/r2f_verdict.py) has zero
discretion: for every problem it records the full 5-signal ladder, latches,
synthesizes, functional_pass, synth_clean, ABSTENTION (a measured feature, per the
charter), timed_out, and an objective sequential/category tag.

Runs offline in the verifier container (needs iverilog/vvp/yosys):
    MSYS_NO_PATHCONV=1 docker run --rm --network none -v "$(pwd -W):/w" -w /w \
        rtlforge-verifier:r0 python -m sft.eval.grade_r2f --preds preds.jsonl --out grade.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from bake.prompts import extract_rtl  # noqa: E402
from eval.harness import SIGNAL_NAMES, grade_problem, pass_at_1  # noqa: E402
from sft import preds_schema  # noqa: E402
from sft.audit_corpus import is_sequential, tag_category  # noqa: E402

SPLIT_FILES = {
    preds_schema.HELD: ROOT / "eval/tasks/held_out.jsonl",
    preds_schema.PUBLIC: ROOT / "eval/tasks/public.jsonl",
    preds_schema.PROBE: ROOT / "sft/data/r2f_probe.jsonl",
}
DECODE_CFG = ROOT / "sft/configs/qlora_t4.yaml"      # the R2f kernel's decode config
# R1c pass@1 (0.381) was greedy, max 1024 new tokens (bake/gen.py: temperature=0.0).
R1C_DECODE = {"do_sample": False, "gen_max_new_tokens": 1024}


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _read_decode_cfg(path=DECODE_CFG) -> dict:
    """Pull the two decode knobs from the yaml WITHOUT importing pyyaml (the verifier
    container lacks training deps). do_sample:false -> greedy; gen_max_new_tokens:int."""
    cfg = {}
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        s = ln.split("#", 1)[0].strip()
        if s.startswith("do_sample:"):
            cfg["do_sample"] = s.split(":", 1)[1].strip().lower() in ("true", "1", "yes")
        elif s.startswith("gen_max_new_tokens:"):
            cfg["gen_max_new_tokens"] = int(s.split(":", 1)[1].strip())
    return cfg


def assert_decode_parity() -> dict:
    """FAIL LOUDLY if the R2f decode config drifted from R1c's recorded config."""
    got = _read_decode_cfg()
    mism = {k: (R1C_DECODE[k], got.get(k)) for k in R1C_DECODE if got.get(k) != R1C_DECODE[k]}
    if mism:
        raise SystemExit(
            "DECODE DRIFT — R2f decoding differs from R1c's recorded config "
            f"(key: (R1c, R2f)) {mism}. A decode change invalidates the 0.381 "
            "comparison; fix sft/configs/qlora_t4.yaml, do not proceed.")
    return {"r1c": R1C_DECODE, "r2f": got, "match": True}


def _grade_split(rows, tasks_by_id, *, timeout_s: float) -> list[dict]:
    out = []
    for row in rows:
        preds_schema.validate_row(row)
        task = tasks_by_id[row["id"]]  # KeyError = schema drift, surfaced loudly
        rtl, abstained = extract_rtl(row["completion"])
        r = grade_problem(task, rtl or "", abstained=abstained, timeout_s=timeout_s)
        r["split"] = row["split"]
        r["sequential"] = is_sequential(task.get("reference", ""))
        r["category"] = tag_category(task)
        out.append(r)
    return out


def _summary(results) -> dict:
    return {
        "n": len(results),
        "attempted": sum(1 for r in results if not r["abstained"]),
        "abstained": sum(1 for r in results if r["abstained"]),
        "functional_pass": sum(1 for r in results if r["functional_pass"]),
        "pass_at_1": pass_at_1(results),
        "ladder": {name: sum(1 for r in results if r["signals"][name]) for name in SIGNAL_NAMES},
    }


def run(preds_path, out_path, *, timeout_s: float = 10.0) -> dict:
    cfg_check = assert_decode_parity()
    rows = preds_schema.read(preds_path)
    report = {"config_check": cfg_check, "splits": {}}
    for s in preds_schema.SPLITS:
        srows = [r for r in rows if r["split"] == s]
        if not srows:
            continue
        tasks = {t["id"]: t for t in _read_jsonl(SPLIT_FILES[s])}
        results = _grade_split(srows, tasks, timeout_s=timeout_s)
        report["splits"][s] = {"summary": _summary(results), "problems": results}

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                              encoding="utf-8")
    for s, blk in report["splits"].items():
        m = blk["summary"]
        print(f"{s}: pass@1={m['pass_at_1']:.3f} n={m['n']} attempted={m['attempted']} "
              f"abstained={m['abstained']} tests_passed={m['ladder']['tests_passed']}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Grade R2f preds (public/held/probe) offline")
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", default=str(ROOT / "sft/runs/r2f/grade_r2f.json"))
    ap.add_argument("--timeout", type=float, default=10.0)
    args = ap.parse_args(argv)
    run(args.preds, args.out, timeout_s=args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
