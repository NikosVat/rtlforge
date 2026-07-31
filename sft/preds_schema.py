"""Single source of the preds.jsonl schema — imported by BOTH the kernel writer
(sft.train_qlora) and the offline grader (sft.grade_preds) so the two can never
drift.

One row per problem: {"id", "split", "completion"}. `completion` is the tuned
model's RAW reply text; the grader runs bake.prompts.extract_rtl on it (R1
parity) before the verifier, so completions MUST carry a ```verilog fenced block.
"""
from __future__ import annotations

import json
from pathlib import Path

HELD = "held"
PUBLIC = "public"
PROBE = "probe"  # R2f: in-distribution templated holdout (template-memorization diagnostic)
SPLITS = (HELD, PUBLIC, PROBE)
_REQUIRED = frozenset({"id", "split", "completion"})
SMOKE_FIELD = "smoke"   # every row a SMOKE run writes carries smoke=true — see assert_not_smoke


def assert_not_smoke(path, rows=None) -> None:
    """Refuse a SMOKE probe where a real measurement is expected (R3-2f).

    A 2-row smoke probe and a 197-row measurement are both valid JSONL and differ in nothing a
    schema check can see, so BOTH signals are used: the filename (smoke output never shares a name
    with the real artifact) and the per-row flag. Same rule that quarantined the R3-1 fixtures.
    Raises ValueError; callers re-raise it in their own error dialect."""
    name = Path(path).name
    if "smoke" in name.lower():
        raise ValueError(
            f"SMOKE ARTIFACT REFUSED: {name} is a smoke probe, not a measurement — grade/validate "
            "the full-run artifact only")
    for i, r in enumerate(rows or (), 1):
        if r.get(SMOKE_FIELD):
            raise ValueError(
                f"SMOKE ARTIFACT REFUSED: {name} row {i} carries {SMOKE_FIELD}=true — grade/"
                "validate the full-run artifact only")


def split_of(split_file) -> str:
    """Canonical split label for an eval split filename (held_out.jsonl -> 'held')."""
    name = Path(split_file).name.lower()
    if "probe" in name:
        return PROBE
    return HELD if "held" in name else PUBLIC


def make_row(id: str, split: str, completion: str) -> dict:
    assert split in SPLITS, f"bad split {split!r} (want one of {SPLITS})"
    return {"id": id, "split": split, "completion": completion}


def validate_row(row: dict) -> None:
    missing = _REQUIRED - row.keys()
    assert not missing, f"preds row missing {sorted(missing)}: {row}"
    assert row["split"] in SPLITS, f"bad split {row['split']!r} in {row}"


def read(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        validate_row(r)
    return rows


def write(rows, path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            validate_row(r)
            f.write(json.dumps(r) + "\n")
