#!/usr/bin/env python3
"""R3-3s-a — freeze the upstream `max_prompt_length` removal record as SECONDARY evidence (D108).

R3-3r's REFUSAL stands and the R3-3s human gate is open. The operator must choose against a
git-tracked fact, not a chat message, so the reason `max_prompt_length` has no home on the observed
API is written to disk here — under a class that names its own weakness.

IT OBSERVES NOTHING. The ONLY observation of the installed API is
docs/evidence/r3/probe_receipt_15388122.json (D108 a). Everything in this artifact was retrieved from
upstream documentation and an issue tracker by the planning chat; it was not executed, imported or
observed on any machine in this project, and it may never close `training.library.name` or
`.version` — D106 (b) admits an observation into those fields only through a validator-GREEN receipt,
and that receipt is red. So `observational`, `ratifies` and `closes_library_fields` are LITERAL
false IN THE BYTES: the standing of this record travels with it, and a later reader cannot mistake a
corroborated refusal for a closed one.

IT SELECTS NOTHING. The three remedies are enumerated UNRANKED (D108 c) and no arithmetic is run over
the 183 admitted pairs (D108 d). This unit ratifies nothing, pins nothing, and never opens the frozen
contract for writing.

    uv run --frozen python scripts/r3_upstream_evidence_write.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DECISIONS = ROOT / "docs/DECISIONS.md"
DEFAULT_OUT = ROOT / "docs/evidence/r3/upstream_trl_removal_01.json"


def require_d108(path: Path = DECISIONS) -> str:
    """Refuse outright unless D108 is already ruled — the same gate shape PROBE.require_d105 and
    r3_addendum_build.require_d106 use. The evidence CLASS is what this writer stamps into the bytes,
    and a class written down afterwards is a class that could have been widened to fit whatever the
    retrieval happened to say."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise SystemExit(f"REFUSING — cannot read {path}: {e}")
    if "D108" not in text:
        raise SystemExit(
            f"REFUSING — {path.name} carries no D108 entry. SECONDARY_NON_OBSERVATIONAL, the "
            "three unranked remedies and the prohibition on closing either library field are what "
            "this artifact asserts about itself; without D108 on disk it would be asserting a "
            "standing that could still be raised after the fact. Nothing written.")
    return "D108"


def build() -> dict:
    """The artifact, verbatim as D108 fixes it. No input, no observation, no measurement — which is
    why this takes no arguments and reads no receipt: a builder that could consult the evidence is a
    builder whose output could be shaped by it."""
    return {
        "schema": "r3_upstream_evidence_01",
        "subject": "max_prompt_length",
        "evidence_class": "SECONDARY_NON_OBSERVATIONAL",
        "observational": False,
        "ratifies": False,
        "closes_library_fields": False,
        "retrieved_at": "2026-08-09",
        "retrieved_by": ("planning chat via web search; NOT executed, imported or observed on any "
                         "machine in this project"),
        "sources": [
            "https://github.com/huggingface/trl/issues/5018",
            "https://huggingface.co/docs/trl/reducing_memory_usage",
            "https://huggingface.co/docs/trl/dpo_trainer",
        ],
        "findings": [
            "TRL's own CI emitted a deprecation warning for the parameter naming a removal target "
            "release, and advised filtering overlong prompts out of the dataset before training "
            "instead.",
            "TRL's memory-usage documentation states the legacy prompt-length and completion-length "
            "parameters have been removed, and that DPO truncation is governed by max_length over "
            "the combined prompt+completion sequence, with overlong examples filtered or "
            "pre-truncated in the dataset.",
        ],
        "inference_from_sources": [
            "The slot's absence from the 150 accepted parameter names is the intended end state, so "
            "the probe's DPOConfig UNION DPOTrainer scope did not miss a relocated home.",
        ],
        "limits": [
            "NO source consulted names trl 1.9.1 specifically. The ONLY evidence about the installed "
            "version is probe_receipt_15388122.json.",
            "The stated removal target and the installed version are consistent with removal having "
            "landed before the 1.x line, but that consistency is an inference, not an observation.",
        ],
        "corroborates": {
            "receipt_sha256_prefix": "153881224761e3",
            "addendum_sha256_prefix": "e4f6e0fd0287",
        },
        "remedy_options_unranked": ["R-I", "R-II", "R-III"],
        "does_not": [
            "does not close training.library.name",
            "does not close training.library.version",
            "does not pin docs/specs/r3_train_addendum_01.json",
            "does not amend docs/specs/r3_train_contract_01.json",
            "does not select a remedy",
            "does not measure anything about the 183 admitted pairs",
        ],
    }


def serialise(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, indent=2) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="write the D108 upstream-removal evidence artifact")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"default {DEFAULT_OUT}")
    args = ap.parse_args(argv)

    require_d108()
    blob = serialise(build())

    out = Path(args.out)
    if out.exists():
        if out.read_bytes() == blob.encode("utf-8"):
            print(f"NO-OP — {out} already holds exactly these bytes.")
            return 0
        raise SystemExit(
            f"REFUSING TO OVERWRITE {out}: it exists and DIFFERS from what this writer builds. "
            "Evidence that can be re-emitted with a better answer after the first one was read is "
            "not evidence (D106's idempotency rule, one artifact class later). Nothing written.")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(blob)
    print(f"UPSTREAM EVIDENCE WRITTEN — {out}. SECONDARY and NON-OBSERVATIONAL: it corroborates the "
          "refusal and closes NEITHER library field. Nothing is ratified, nothing is pinned, no "
          "remedy is selected (D108).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
