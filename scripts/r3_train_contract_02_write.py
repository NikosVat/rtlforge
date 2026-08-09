#!/usr/bin/env python3
"""R3-3s — derive and freeze contract 02: the prompt bound moves DATASET-SIDE under a NEW name (D109).

THE OPERATOR REJECTED THE REFUSAL AND SELECTED R-III. This writer executes that and nothing more.

WHAT MOVES AND WHAT DOES NOT. The integer pre-registered in contract 01 under
`training.max_prompt_length` is TRANSPLANTED UNCHANGED into a dataset-side precondition under a NEW
key name — D108 (c) forbids the pre-registered name travelling over changed semantics, and WHERE a
bound is enforced determines WHAT it excludes: a trainer-side truncation reshapes every overlong
example, a dataset-side filter DROPS them. Different experiments, different bytes, different names.
The VALUE is not re-chosen, not tuned, not rounded, and if contract 01 carried no integer under that
key this writer REFUSES and writes nothing.

NOTHING IS MEASURED HERE (D109 g). The 183 admitted pairs are not read, not counted, not opened.
POST_BOUND_ADMISSION is fixed BLIND in these bytes and applied by a LATER unit; the retention count
that will be compared against it does not exist yet, which is the point.

CONTRACT 01 IS NEVER OPENED FOR WRITING (D105 a, D67). It is read with mode "r", once. There is
exactly ONE write-mode open in this file and it is on --out; tests/test_r3_train_contract_02.py
asserts that at grep level AND by running this writer and watching contract 01's st_mtime_ns.

    uv run --frozen python scripts/r3_train_contract_02_write.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DECISIONS = ROOT / "docs/DECISIONS.md"
CONTRACT_01 = ROOT / "docs/specs/r3_train_contract_01.json"
DEFAULT_OUT = ROOT / "docs/specs/r3_train_contract_02.json"

# The pre-registered trainer-side slot that has no home on the observed API, and the NEW dataset-side
# name it is transplanted to. The old name may not be reused (D108 c), so it appears here only as the
# thing being REMOVED.
OLD_KEY = "max_prompt_length"                 # under `training` in contract 01
NEW_SECTION = "dataset_prompt_budget"         # top level in contract 02
NEW_KEY = "budget_tokens"                     # inside NEW_SECTION


def require_d109(path: Path = DECISIONS) -> str:
    """Refuse outright unless D109 is already ruled — the same gate shape PROBE.require_d105,
    r3_addendum_build.require_d106 and r3_upstream_evidence_write.require_d108 use. A remedy selected
    after its artifact exists is a remedy the artifact could have been shaped to justify."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise SystemExit(f"REFUSING — cannot read {path}: {e}")
    if "D109" not in text:
        raise SystemExit(
            f"REFUSING — {path.name} carries no D109 entry. The REJECT, the selection of R-III, the "
            "exclusion-never-truncation rule and POST_BOUND_ADMISSION are what these bytes assert; "
            "without D109 on disk they would assert a remedy that could still be re-chosen after "
            "the contract was seen. Nothing written.")
    return "D109"


def read_contract_01(path: Path = CONTRACT_01) -> "tuple[dict, str]":
    """READ-ONLY, mode "r", and the TEXT sha comes back with it — the sha is what `derived_from`
    records, so it is computed from the bytes this call actually read rather than quoted."""
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    return json.loads(text), hashlib.sha256(text.encode("utf-8")).hexdigest()


def derive(c01: dict, text_sha: str) -> dict:
    """Contract 02, IN MEMORY, from contract 01. Every leaf that is not part of the pre-registered
    delta is carried across untouched — the delta is PROVED by the test, not asserted here."""
    bound = c01.get("training", {}).get(OLD_KEY)
    if isinstance(bound, bool) or not isinstance(bound, int):
        raise SystemExit(
            f"REFUSING — contract 01 carries no integer under training.{OLD_KEY} (got {bound!r}). "
            "D109 (b) transplants a pre-registered VALUE; there is nothing to transplant and "
            "choosing one here would be picking a hyperparameter after a refusal was felt. Nothing "
            "written.")

    c02 = json.loads(json.dumps(c01))          # deep copy through the same serialisation it is
    del c02["training"][OLD_KEY]               # written with, so no shared substructure survives

    c02["decision"] = "D109"
    c02["remedy"] = "R-III"
    c02["derived_from"] = text_sha
    # THE ONE DEPARTURE from D109's enumerated delta, disclosed in RESULTS: `unit` names the unit
    # that froze the bytes. Carrying "R3-3o" across would put a false provenance claim inside a
    # byte-frozen pre-registration, which is a worse defect than an extra changed leaf.
    c02["unit"] = "R3-3s"

    c02[NEW_SECTION] = {
        "side": "DATASET",
        NEW_KEY: bound,
        "key_name_note": (
            f"the pre-registered trainer-side name `{OLD_KEY}` is NOT reused (D108 c). It has no "
            "home on the observed API and its semantics have changed with the move, so the name "
            "does not travel with the value"),
        "transplanted_from": {
            "contract": "docs/specs/r3_train_contract_01.json",
            "key": f"training.{OLD_KEY}",
            "text_sha256": text_sha,
            "value_rechosen": False,
            "value_tuned": False,
        },
        "action_on_violation": "EXCLUDE",
        "truncation_forbidden": (
            "upstream prescribes filtering OR pre-truncating; this project FILTERS (D109 c). "
            "Truncating a prompt would change the task the pair was graded on and desynchronise the "
            "admitted pair set from the verdicts that produced it — the chosen and rejected "
            "completions were produced against the FULL prompt. D33 is NOT re-run and no pair is "
            "rebuilt"),
        "comparison": "strictly greater than the budget -> EXCLUDED",
        "measured_over": {
            "string": "the prompt string the trainer would tokenize",
            "tokenizer_of": c01["training"]["base_model_locked"],
            "tokenizer_source": "contract 01 training.base_model_locked",
            "chat_template": None,
            "add_special_tokens": None,
        },
        "open_items": [
            "CONTRACT 01 IS SILENT on the chat template applied to the prompt before tokenization. "
            "The applying unit MUST resolve it against a NAMED source and receipt the resolution; a "
            "resolution invented at application time without a receipt VOIDS the count. This "
            "contract does NOT guess (D109 d).",
            "CONTRACT 01 IS SILENT on add_special_tokens. Same rule, same receipt, same void "
            "condition (D109 d).",
        ],
        "post_bound_admission": {
            "min_retained_pairs": 165,
            "of_pairs": 183,
            "min_retained_problems": 60,
            "of_problems": 67,
            "below_either": (
                "REFUSE AND ESCALATE TO THE OPERATOR. The applying unit writes its receipt, changes "
                "no threshold, selects no new remedy, and STOPS"),
            "fixed_blind": True,
            "applied_by": "a LATER unit — not this one",
            "is_the_yield_gate": False,
            "not_the_yield_gate": (
                "D86/D87 stand and the yield gate is NOT re-applied — it applied exactly once per "
                "pair set and is finished. YIELD_MIN_PAIRS and YIELD_MIN_PROBLEMS are NOT read, NOT "
                "imported and NOT named by this rule's implementation (D109 e)"),
        },
        "measured_here": False,
        "why_unmeasured": (
            "the effect of this bound on the 183 admitted pairs is MEASURABLE, MAY BE NIL, and is "
            "NOT measured in the unit that fixes the threshold it would be compared against — "
            "D101's rule-before-arithmetic (D108 d, D109 g)"),
        "recipe_changed": False,
    }
    return c02


def flatten(obj, prefix: str = "") -> dict:
    """Every LEAF, keyed by its dotted path. Lists are leaves: a reordered list is a changed leaf,
    which is exactly what the delta proof needs to see."""
    if isinstance(obj, dict):
        out: dict = {}
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: obj}


def delta(c01: dict, c02: dict) -> dict:
    """The proof surface. Returned rather than printed so the test asserts on the SAME computation
    the writer reports."""
    a, b = flatten(c01), flatten(c02)
    return {
        "top_added": sorted(set(c02) - set(c01)),
        "top_removed": sorted(set(c01) - set(c02)),
        "leaves_added": sorted(set(b) - set(a)),
        "leaves_removed": sorted(set(a) - set(b)),
        "leaves_changed": sorted(k for k in set(a) & set(b) if a[k] != b[k]),
    }


def serialise(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, indent=2) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="derive and freeze contract 02 (D109, remedy R-III)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"default {DEFAULT_OUT}")
    args = ap.parse_args(argv)

    require_d109()
    c01, text_sha = read_contract_01()
    c02 = derive(c01, text_sha)

    d = delta(c01, c02)
    print(f"CONTRACT 01 text sha256 {text_sha[:12]}.. | training.{OLD_KEY} = "
          f"{c01['training'][OLD_KEY]} -> {NEW_SECTION}.{NEW_KEY} (VALUE UNCHANGED)")
    for name in ("top_added", "top_removed", "leaves_removed", "leaves_changed"):
        print(f"  {name}: {d[name]}")
    print(f"  leaves_added: {len(d['leaves_added'])}, all under {NEW_SECTION}/derived_from/remedy")

    blob = serialise(c02)
    out = Path(args.out)
    if out.exists():
        if out.read_bytes() == blob.encode("utf-8"):
            print(f"NO-OP — {out} already holds exactly these bytes.")
            return 0
        raise SystemExit(
            f"REFUSING TO OVERWRITE {out}: it exists and DIFFERS from what this writer derives. A "
            "pre-registration that can be re-emitted with a better answer after the first one was "
            "read is not frozen (D106's idempotency rule). Nothing written.")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(blob)
    print(f"CONTRACT 02 WRITTEN — {out}, raw sha256 "
          f"{hashlib.sha256(blob.encode('utf-8')).hexdigest()[:12]}.. The bound is DATASET-SIDE "
          "under a NEW name, the value is transplanted UNCHANGED, both library fields are STILL "
          "null, and NOTHING was measured over the 183 pairs (D109).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
