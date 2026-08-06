#!/usr/bin/env python3
"""R3-2y STEP 1 — the ACCELERATOR ATTESTATION LEDGER. Offline, no GPU, no network.

WHAT THIS IS NOT. It is not a check. Nothing in the repo can read which accelerator a Kaggle session
ran on: the frozen 12-key env block (sft/kaggle/cand_rows.CAND_ENV_KEYS_ALL) does not contain a GPU
model or driver field, so the merge's cross-shard parity cannot compare one (scripts/r3_cand_merge
says exactly that in its `gpu_model` parity line). The accelerator is therefore the ONE piece of the
candidate run's provenance that exists only in the operator's memory of the Kaggle UI — and memory of
a session that may already be closed is PERISHABLE. This module writes it down before it is lost.

EVERY ENTRY IS SELF-LABELLED `OPERATOR_ATTESTED_UNVERIFIED`. The label travels with the datum, in the
file, so no later reader can quote an accelerator out of this ledger and present it as measured. The
word this module refuses to print about an accelerator is the bare claim "v-e-r-i-f-i-e-d" — a claim
it has no evidence for. `--strict` asserts only that the operator's own two statements EXIST, are
KNOWN, and AGREE with each other; agreement between two attestations is still two attestations.

UNKNOWN IS A RECORDED GAP, NOT A DEFAULT. If an accelerator cannot be recalled, record the literal
string UNKNOWN and let --strict fail on it. A run whose hardware nobody can name has a real hole in
its provenance; papering that over with a plausible default would manufacture evidence.

NOT IMPORTED BY ANY FROZEN SCRIPT. The candidate ingest, the merge and the kernel are byte-frozen
(scripts/r3_cand_protocol.FROZEN_SHAS); this ledger is written AFTER the artifacts exist, so making
it a dependency of any of them would put a post-hoc record inside a pre-registered path. It is a
leaf. tests/test_r3_cand_attest.py pins that.

    python scripts/r3_cand_attest.py --shard 0 --accelerator "GPU T4 x2"   # record
    python scripts/r3_cand_attest.py --strict                              # exit 0 iff all attested
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "sft/runs/r3_cand/accelerator_attestation.json"

LABEL = "OPERATOR_ATTESTED_UNVERIFIED"
UNKNOWN = "UNKNOWN"
N_SHARDS = 2


class AttestError(SystemExit):
    """Hard fail. str(e) names the violated assertion first."""


def _fail(what: str, msg: str):
    raise AttestError(f"R3 CAND ATTEST FAILED [{what}] — {msg}")


def load(path: Path = LEDGER) -> dict:
    if not path.exists():
        return {"unit": "R3-2y", "label": LABEL, "n_shards": N_SHARDS, "entries": [],
                "what_this_is": "OPERATOR-ATTESTED accelerator per shard. No check in this repo can "
                                "read the accelerator; the frozen 12-key env block has no GPU field. "
                                "Never cite an entry here as a measurement.",
                "not_evaluated_by_p1p4": True}
    return json.loads(path.read_text(encoding="utf-8"))


def _write(rec: dict, path: Path = LEDGER) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")


def append(shard: int, accelerator: str, *, path: Path = LEDGER, timestamp: str | None = None
           ) -> dict:
    """APPEND-ONLY, like RESULTS.md. A shard re-attested with a DIFFERENT accelerator keeps both
    entries and --strict then fails on the contradiction — an operator changing their mind is
    exactly the kind of thing this ledger must not silently absorb."""
    if not (0 <= shard < N_SHARDS):
        _fail("shard", f"shard {shard} out of range [0,{N_SHARDS})")
    accelerator = accelerator.strip()
    if not accelerator:
        _fail("accelerator", f"shard {shard}: empty accelerator. Record the literal {UNKNOWN} if it "
                             "cannot be recalled; an empty string is not a record.")
    rec = load(path)
    rec["entries"].append({
        "shard": shard,
        "accelerator": accelerator,
        "timestamp": timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": LABEL,
    })
    _write(rec, path)
    return rec


def check(path: Path = LEDGER) -> dict:
    """--strict. HARD-FAILS on absence, on contradiction, and on UNKNOWN."""
    if not path.exists():
        _fail("absent", f"{path} does not exist — neither shard's accelerator has been attested. "
                        "The Kaggle sessions may already be closed; record what the operator "
                        "remembers now, or record UNKNOWN and carry it as an open risk.")
    rec = load(path)
    by_shard: dict[int, list[str]] = {}
    for e in rec.get("entries", []):
        if e.get("label") != LABEL:
            _fail("label", f"an entry for shard {e.get('shard')} is labelled {e.get('label')!r}, "
                           f"expected {LABEL} — every datum here carries its own provenance label")
        by_shard.setdefault(e["shard"], []).append(e["accelerator"])

    missing = [i for i in range(N_SHARDS) if i not in by_shard]
    if missing:
        _fail("absent", f"shard(s) {missing} have no attestation. An unattested shard is an "
                        "unrecorded accelerator, not an assumed-matching one.")

    unknown = sorted(i for i, v in by_shard.items() if UNKNOWN in {a.upper() for a in v})
    if unknown:
        _fail("unknown", f"shard(s) {unknown} attest {UNKNOWN}. This is a REAL GAP in the run's "
                         "provenance — the accelerator cannot be recovered from any artifact — and "
                         "it must be carried in docs/STATE.md Open risks, never defaulted.")

    contradicted = sorted(i for i, v in by_shard.items() if len(set(v)) != 1)
    if contradicted:
        _fail("contradiction", "shard(s) " + ", ".join(
            f"{i}: {sorted(set(by_shard[i]))}" for i in contradicted)
            + " carry conflicting attestations — the ledger is append-only, so both statements "
              "stand and neither can be preferred without evidence.")

    values = {i: by_shard[i][0] for i in sorted(by_shard)}
    if len(set(values.values())) != 1:
        _fail("mismatch", "the shards attest DIFFERENT accelerators — "
              + ", ".join(f"shard{i}={v!r}" for i, v in values.items())
              + ". docs/STATE.md '## HUMAN ACTION' step 1 required the SAME accelerator for both "
                "sessions; different hardware across the halves of one pool is a FINDING, not a "
                "thing to merge past.")
    return {"n_shards": N_SHARDS, "accelerator": next(iter(values.values())),
            "per_shard": values, "label": LABEL, "n_entries": len(rec["entries"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3 candidate accelerator attestation ledger")
    ap.add_argument("--shard", type=int, help="record an attestation for this shard")
    ap.add_argument("--accelerator", help=f"what the operator selected, or the literal {UNKNOWN}")
    ap.add_argument("--strict", action="store_true",
                    help="assert both shards are attested, KNOWN, and agree")
    ap.add_argument("--path", default=str(LEDGER))
    args = ap.parse_args(argv)
    path = Path(args.path)

    if args.shard is not None or args.accelerator is not None:
        if args.shard is None or args.accelerator is None:
            _fail("args", "--shard and --accelerator are recorded together")
        append(args.shard, args.accelerator, path=path)
        print(f"RECORDED shard {args.shard}: {args.accelerator}  [{LABEL}]")

    if args.strict:
        rep = check(path)
        print(f"CAND ATTEST OK — {rep['n_shards']}/{rep['n_shards']} shards attested, both "
              f"{rep['accelerator']!r}, {rep['n_entries']} ledger entries")
        print(f"  status  : {LABEL}. No artifact in this repo records the accelerator, so this is "
              "the operator's statement and nothing stronger.")
        print("  parity  : scripts/r3_cand_merge.py cannot compare accelerators; this ledger is "
              "the only place the two sessions' hardware is written down.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
