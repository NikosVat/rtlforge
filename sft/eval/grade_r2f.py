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


# R1c's LOAD config — the base was UNQUANTIZED float16 when public pass@1 = 0.381 was measured
# (bake/models.py DTYPE="float16"; bake/gen.py vllm.LLM(model, dtype=float16, tensor_parallel_size=2);
# transformers fallback sft/kaggle_sample.py device_map="auto", torch_dtype=float16, no load_in_4bit).
# Recorded here so a later 4-bit run cannot be compared against it silently — the R3-2c/D38 confound:
# assert_decode_parity used to compare ONLY do_sample + gen_max_new_tokens, so a 4-bit-vs-float16
# LOAD difference passed the guard unnoticed. It no longer does.
R1C_LOAD_CONFIG = {
    "dtype": "float16", "load_in_4bit": False, "quant_type": None, "double_quant": False,
    "compute_dtype": "float16", "device_map": "auto", "revision": None,
}
LOAD_KEYS = tuple(sorted(R1C_LOAD_CONFIG))


def assert_load_parity(a: dict, b: dict, *, a_name="baseline", b_name="arm") -> dict:
    """FAIL LOUDLY if two generation artifacts were produced under DIFFERENT load configs.

    A pass@1 comparison across load configs (e.g. float16 vs 4-bit NF4) confounds the arm with
    quantization: the difference measured is not attributable to the intervention. This is the
    guard whose ABSENCE produced D38 — do not weaken it into a warning."""
    if a is None or b is None:
        raise SystemExit(
            f"LOAD CONFIG MISSING — {a_name if a is None else b_name} records no load_config, so "
            "parity cannot be verified. Every generation artifact must record dtype/load_in_4bit/"
            "quant_type/double_quant/compute_dtype/device_map/revision (R3-2d).")
    mism = {k: (a.get(k), b.get(k)) for k in LOAD_KEYS if a.get(k) != b.get(k)}
    if mism:
        raise SystemExit(
            f"LOAD CONFIG DRIFT — {a_name} and {b_name} were produced under different load "
            f"configs (key: ({a_name}, {b_name})) {mism}. Comparing pass@1 across load configs "
            "confounds the arm with quantization (D38); measure both under ONE config.")
    return {a_name: dict(a), b_name: dict(b), "match": True}


def assert_decode_parity(load_a: dict | None = None, load_b: dict | None = None) -> dict:
    """FAIL LOUDLY if the R2f decode config drifted from R1c's recorded config, and — when two
    load configs are supplied — if the two artifacts were loaded differently (R3-2d)."""
    got = _read_decode_cfg()
    mism = {k: (R1C_DECODE[k], got.get(k)) for k in R1C_DECODE if got.get(k) != R1C_DECODE[k]}
    if mism:
        raise SystemExit(
            "DECODE DRIFT — R2f decoding differs from R1c's recorded config "
            f"(key: (R1c, R2f)) {mism}. A decode change invalidates the 0.381 "
            "comparison; fix sft/configs/qlora_t4.yaml, do not proceed.")
    out = {"r1c": R1C_DECODE, "r2f": got, "match": True}
    if load_a is not None or load_b is not None:
        out["load_parity"] = assert_load_parity(load_a, load_b)
    return out


def _filter_leg(rows: list[dict], leg: str | None) -> list[dict]:
    """Optional leg filter (R3-2m). leg=None returns rows UNCHANGED (identity) so the default
    grading path is byte-for-byte what it was before this arg existed; leg='A'/'B' keeps only rows
    whose recorded `leg` label starts with that letter (e.g. 'A_4bit_nf4', 'B_float16_unquantized')."""
    if leg is None:
        return rows
    return [r for r in rows if r.get("leg", "").startswith(leg)]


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


def run(preds_path, out_path, *, timeout_s: float = 10.0, leg: str | None = None) -> dict:
    cfg_check = assert_decode_parity()
    rows = preds_schema.read(preds_path)
    try:                                   # R3-2f: a 2-row smoke probe is not a measurement
        preds_schema.assert_not_smoke(preds_path, rows)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    rows = _filter_leg(rows, leg)          # R3-2m: leg=None is identity (default unchanged)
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
    ap.add_argument("--leg", choices=["A", "B"], default=None,
                    help="R3-2m: grade only rows whose leg label starts with A or B (default: all)")
    args = ap.parse_args(argv)
    run(args.preds, args.out, timeout_s=args.timeout, leg=args.leg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
