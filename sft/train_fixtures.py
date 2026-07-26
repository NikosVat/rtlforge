"""Shared FIXTURE training tasks for R2b host tests + the offline smoke gate.

These are NOT the real training corpus (authored in R2c). They are 2 tiny
spec->RTL tasks built from the R0/R2a known-good AND gate — disjoint from the
held-out (12) and public (155) eval splits — used to prove the sampler and the
sampler->build_dataset pipe without a GPU or a real corpus.

The fake generator returns the known-good AND design for the greedy sample and a
wrong (OR) design for nucleus samples. write_smoke_fixture() runs the sampler
with that fake, adapts the rows to build_dataset's raw schema, and writes the
committed smoke fixture — so the step-5 gate really consumes step-4 completions.
"""
from __future__ import annotations

import json
from pathlib import Path

# --- R0 known-good AND gate. Ports in0/in1/out (NOT a/b/y) so the normalized
# token stream shares no 8-gram run with held-out `and2` -> guard overlap 0. ---
_AND = ("module dut(input in0, input in1, output out);\n"
        "  assign out = in0 & in1;\nendmodule\n")
_OR = ("module dut(input in0, input in1, output out);\n"     # wrong logic for an AND tb
       "  assign out = in0 | in1;\nendmodule\n")
_TB = (
    "`timescale 1ns/1ps\n"
    "module tb;\n"
    "  reg in0, in1;\n"
    "  wire out;\n"
    "  integer errors;\n"
    "  dut u(.in0(in0), .in1(in1), .out(out));\n"
    "  initial begin\n"
    "    errors = 0;\n"
    "    in0=0; in1=0; #1; if (out !== 1'b0) errors = errors + 1;\n"
    "    in0=0; in1=1; #1; if (out !== 1'b0) errors = errors + 1;\n"
    "    in0=1; in1=0; #1; if (out !== 1'b0) errors = errors + 1;\n"
    "    in0=1; in1=1; #1; if (out !== 1'b1) errors = errors + 1;\n"
    '    if (errors == 0) $display("RTLFORGE_PASS");\n'
    '    else $display("RTLFORGE_FAIL errors=%0d", errors);\n'
    "    $finish;\n"
    "  end\n"
    "endmodule\n"
)

GOOD_RAW = f"```verilog\n{_AND}```"   # passing canned completion
JUNK_RAW = f"```verilog\n{_OR}```"    # junk: compiles+simulates but fails the AND tb

TRAIN_TASKS = [
    {"id": "sm_and_a", "dut_top": "dut", "reference": _AND, "testbench": _TB,
     "prompt": "Design a 2-input AND gate module `dut`."},
    {"id": "sm_and_b", "dut_top": "dut", "reference": _AND, "testbench": _TB,
     "prompt": "Implement a 2-input AND gate `dut` (variant B)."},
]


def make_fake_generate_fn():
    """Fake generator matching the real sampling signature: greedy -> good, else -> junk."""
    def generate_fn(messages, *, seed, temperature, top_p, max_new_tokens):
        return GOOD_RAW if temperature == 0 else JUNK_RAW
    return generate_fn


def to_build_rows(sampler_rows: list[dict], tasks: list[dict]) -> list[dict]:
    """Adapt sampler rows -> build_dataset raw schema (spec prompt + testbench + extracted RTL)."""
    by_id = {t["id"]: t for t in tasks}
    rows = []
    for r in sampler_rows:
        t = by_id[r["task_id"]]
        rows.append({
            "task_id": r["task_id"],
            "prompt": t["prompt"],
            "split": "train",
            "sample_idx": r["sample_index"],
            "completion": r["extracted_rtl"] or "",
            "testbench": t["testbench"],
        })
    return rows


SMOKE_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "smoke_raw_completions.jsonl"


def write_smoke_fixture(path=SMOKE_FIXTURE, n: int = 2) -> list[dict]:
    """Generate the committed smoke fixture from the fake-sampled fixture tasks."""
    from sft.sample_completions import sample_completions

    sampler_rows = sample_completions(TRAIN_TASKS, make_fake_generate_fn(), n=n,
                                      base_model_sha="fixture-sha", out_path=None)
    build_rows = to_build_rows(sampler_rows, TRAIN_TASKS)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in build_rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return build_rows


if __name__ == "__main__":
    n = len(write_smoke_fixture())
    print(f"wrote {n} smoke raw rows -> {SMOKE_FIXTURE}")
