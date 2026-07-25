"""End-to-end gen->grade->summary on a stub, with NO model.

The stub returns each problem's OWN reference solution, so every attempt must pass
and coverage must be total. This proves the pipeline wiring, not model quality.
Skips on a host without the EDA tools (the real run is in the Docker container).
"""
import json
import shutil
from pathlib import Path

import pytest

from bake.gen import run_generation
from bake.grade import grade_file

TASKS = Path(__file__).resolve().parents[2] / "eval" / "tasks"
_MISSING = [t for t in ("iverilog", "vvp", "yosys") if shutil.which(t) is None]

pytestmark = pytest.mark.skipif(
    bool(_MISSING),
    reason=f"EDA tools not on PATH: {_MISSING} (run inside the Docker container)",
)


def _load(name, split):
    with (TASKS / name).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        r["split"] = split
    return rows


def _stub_generate_fn(problems):
    """generate_fn(messages)->text that echoes the matching problem's own reference.

    build_prompt embeds problem['prompt'] in the user message, and prompts are
    unique, so we can recover which problem is being asked and return its reference.
    """
    by_prompt = {p["prompt"]: p["reference"] for p in problems}

    def generate_fn(messages):
        user = messages[-1]["content"]
        for prompt, ref in by_prompt.items():
            if prompt and prompt in user:
                return f"```verilog\n{ref}\n```"
        return "ABSTAIN"

    return generate_fn


def test_pipeline_on_reference_stub():
    problems = _load("held_out.jsonl", "held_out") + _load("public.jsonl", "public")[:3]

    gens = run_generation(problems, _stub_generate_fn(problems))
    summary = grade_file(gens, problems)

    # Refs are clean by construction: every attempt passes, nothing abstains.
    assert summary["held_out"]["pass_at_1"] == 1.0
    assert summary["held_out"]["coverage"] == 1.0
    assert summary["public"]["pass_at_1"] == 1.0
    assert summary["public"]["n"] == 3
