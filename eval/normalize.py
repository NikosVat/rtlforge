"""Normalize task sets into committed JSONL.

Two outputs, both deterministic (sorted by id, stable JSON):
  * public.jsonl    <- vendored VerilogEval spec-to-rtl problems (data/verilog-eval)
  * held_out.jsonl  <- our hand-authored eval.held_out_src.PROBLEMS
                       (also re-emits eval/tasks/held_out_refs/<id>.v)

Each record has EXACTLY: {id, prompt, dut_top, testbench, reference}.

VerilogEval adapter (the risky part): the upstream candidate module is named
`TopModule`, the golden is `RefModule`, and the testbench instantiates BOTH and
reports `Mismatches: N in M samples`. Our R0 verifier takes only (design, tb) and
keys off RTLFORGE_PASS/RTLFORGE_FAIL. So we:
  - reference  = upstream _ref.sv with RefModule -> TopModule (a valid candidate)
  - testbench  = upstream _ref.sv (RefModule oracle) + _test.sv, with a sentinel
                 injected right after the Mismatches print (0 mismatches -> PASS).
This adapter is asserted, not assumed: normalize fails loudly if the injection
point is missing, and tests/eval/test_references_pass.py grades every reference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from eval.held_out_src import PROBLEMS as HELD_OUT_PROBLEMS

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "eval" / "tasks"
DEFAULT_VENDOR = ROOT / "data" / "verilog-eval" / "dataset_spec-to-rtl"

FIELDS = ("id", "prompt", "dut_top", "testbench", "reference")

# Upstream problems that are internally inconsistent AT THE PINNED COMMIT: the
# shipped _ref.sv cannot compile against its own _test.sv. Excluding (not
# fabricating a reference) keeps the set reproducible. Verified: exactly these
# fail; all other public references compile+simulate+pass.
EXCLUSIONS = {
    # prompt is garbled; _ref.sv declares outputs Y1/Y3 but _test.sv wires Y2/Y4.
    "Prob099_m2014_q6c": "ref/test port mismatch (Y1,Y3 vs Y2,Y4); ref does not "
                         "compile against its own testbench",
}

# Upstream testbench line we inject after; identical across all 156 problems.
_MISMATCH_LINE = (
    '$display("Mismatches: %1d in %1d samples", stats1.errors, stats1.clocks);'
)
_SENTINEL = (
    "\n\t\tif (stats1.errors === 0 && stats1.clocks !== 0) $display(\"RTLFORGE_PASS\");"
    "\n\t\telse $display(\"RTLFORGE_FAIL\");"
)


def _record(problem: dict) -> dict:
    """Project to exactly FIELDS, in order."""
    return {k: problem[k] for k in FIELDS}


def _write_jsonl(path: Path, records: list[dict]) -> None:
    records = sorted(records, key=lambda r: r["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def normalize_public(vendor_dir: Path) -> list[dict]:
    """Adapt every VerilogEval spec-to-rtl problem into our schema."""
    if not vendor_dir.is_dir():
        sys.exit(
            f"vendor dir not found: {vendor_dir}\n"
            "Run eval/fetch_verilogeval.sh first (network step)."
        )
    records = []
    for prompt_file in sorted(vendor_dir.glob("*_prompt.txt")):
        stem = prompt_file.name[: -len("_prompt.txt")]
        if stem in EXCLUSIONS:
            continue
        ref_sv = (vendor_dir / f"{stem}_ref.sv").read_text(encoding="utf-8")
        test_sv = (vendor_dir / f"{stem}_test.sv").read_text(encoding="utf-8")
        prompt = prompt_file.read_text(encoding="utf-8")

        testbench = ref_sv + "\n" + test_sv
        if _MISMATCH_LINE not in testbench:
            sys.exit(f"{stem}: adapter injection point not found — upstream changed?")
        testbench = testbench.replace(
            _MISMATCH_LINE, _MISMATCH_LINE + _SENTINEL, 1
        )
        records.append(_record({
            "id": stem,
            "prompt": prompt,
            "dut_top": "TopModule",
            "testbench": testbench,
            "reference": ref_sv.replace("RefModule", "TopModule"),
        }))
    if not records:
        sys.exit(f"no problems found under {vendor_dir}")
    return records


def normalize_held_out() -> list[dict]:
    """Emit held_out.jsonl records and (re)write held_out_refs/<id>.v."""
    refs_dir = TASKS / "held_out_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for p in HELD_OUT_PROBLEMS:
        (refs_dir / f"{p['id']}.v").write_text(p["reference"], encoding="utf-8", newline="\n")
        records.append(_record(p))
    return records


def main() -> None:
    vendor = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_VENDOR
    pub = normalize_public(vendor)
    _write_jsonl(TASKS / "public.jsonl", pub)
    ho = normalize_held_out()
    _write_jsonl(TASKS / "held_out.jsonl", ho)
    print(f"public.jsonl: {len(pub)} problems   held_out.jsonl: {len(ho)} problems")


if __name__ == "__main__":
    main()
