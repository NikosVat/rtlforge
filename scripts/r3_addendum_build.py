#!/usr/bin/env python3
"""R3-3q — build the ADDENDUM that closes the frozen contract's empty dpo-library field (D106).

D105 (a) left `training.library` null on purpose and named what was owed: the name and version are an
OBSERVATION of the run environment, so they are closed by an ADDENDUM written FROM A PROBE RECEIPT,
never by editing docs/specs/r3_train_contract_01.json. This is that builder, and it is written and
tested BEFORE any receipt exists so the schema cannot be shaped by the observation it receives.

IT CLOSES TWO FIELDS AND NOTHING ELSE. `training.library.name` and `training.library.version`, copied
verbatim off a validator-green receipt. Everything else the receipt carries is either compared to the
frozen contract (and a disagreement REFUSES, naming the key) or copied as DISCLOSURE beside a literal
`"recipe_changed": false` — a bf16-capable card is a disclosure, not a licence (D78).

THE RESOLUTION LOGIC IS NOT RE-IMPLEMENTED HERE. scripts/r3_pref_probe.py's `validate` is IMPORTED and
its file sha is asserted by test: two copies of the routing rules is precisely the divergence the probe
session exists to catch, so there is exactly one copy and this file is not it.

    uv run --frozen python scripts/r3_addendum_build.py sft/runs/r3_train/probe_receipt.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_pref_probe as PROBE  # noqa: E402
from sft.kaggle import kernel_r3_pref as KP  # noqa: E402

DECISIONS = ROOT / "docs/DECISIONS.md"
CONTRACT = PROBE.CONTRACT
DEFAULT_OUT = ROOT / "docs/specs/r3_train_addendum_01.json"
CONTRACT_SHA_PREFIX = "d7b48c46e1da"


def require_d106(path: Path = DECISIONS) -> str:
    """Refuse outright unless D106 is already ruled — same gate shape as PROBE.require_d105. The
    CLOSED FIELD SET is what this builder enforces, and a field set written down afterwards is a
    field set that could have been widened to fit whatever the receipt said."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise SystemExit(f"REFUSING — cannot read {path}: {e}")
    if "D106" not in text:
        raise SystemExit(
            f"REFUSING — {path.name} carries no D106 entry. The two-field CLOSED SET, the two "
            "mutually exclusive forms and the disclosure-only rule are what this builder enforces; "
            "without D106 on disk it would be enforcing a schema that could still be widened to "
            "admit whatever the probe happened to observe. Nothing written.")
    return "D106"


def divergent_key(receipt: dict, contract: dict):
    """The anti-post-hoc-tuning check: does the receipt's resolved call carry the values the FROZEN
    contract mandates? Returns (slot, contract_value, receipt_value) for the FIRST slot that differs,
    or None. Values are read through the kernel's OWN CONFIG_SLOTS — no hyperparameter literal
    appears here either."""
    got = ((receipt.get("resolved_call") or {}).get("config_kwargs")) or {}
    for slot, candidates, value_of in KP.CONFIG_SLOTS:
        name = next((n for n in candidates if n in got), None)
        if name is None:
            continue                       # absent slots are the validator's business, not this one
        try:
            want = value_of(contract)
        except KP.ContractUnsatisfiable:
            continue
        if got[name] != want:
            return slot, want, got[name]
    return None


def build(receipt: dict, contract: dict, contract_sha: str) -> dict:
    """CLOSE or REFUSE — the receipt decides which, not the operator (D106 b)."""
    if not contract_sha.startswith(CONTRACT_SHA_PREFIX):
        raise SystemExit(
            f"REPO CONTRACT MOVED: {contract_sha[:12]}.. is not {CONTRACT_SHA_PREFIX}.. The contract "
            "is byte-frozen (D105 a); an addendum to different bytes is not this addendum.")

    got = (receipt.get("contract") or {}).get("text_sha256") or ""
    if not str(got).startswith(CONTRACT_SHA_PREFIX):
        raise SystemExit(
            f"RECEIPT CONTRACT SHA MISMATCH: the receipt names {str(got)[:12]}.., the repo holds "
            f"{contract_sha[:12]}.. The probe observed an environment against DIFFERENT contract "
            "bytes. Nothing written.")

    env = receipt.get("env") or {}
    disclosure = {
        "device_name": env.get("cuda_device_name"),
        "is_bf16_supported": bool(env.get("bf16_supported")),
        # LITERAL, both forms, always. The contract fixes fp16 BECAUSE the accelerator is Turing; a
        # bf16-capable card means the recorded REASON no longer describes the hardware, which is a
        # disclosure and never a repair (D78, D106 c).
        "recipe_changed": False,
    }
    base = {
        "closed_fields": ["training.library.name", "training.library.version"],
        "closes": "docs/specs/r3_train_contract_01.json",
        "contract_text_sha256": contract_sha,
        "decision": "D106",
        "disclosure": disclosure,
        "receipt": {
            "kaggle_kernel_slug": receipt.get("kaggle_kernel_slug"),
            "run_id": receipt.get("run_id"),
            "run_started_utc": receipt.get("run_started_utc"),
            "unit": receipt.get("unit"),
        },
        "what": ("the ADDENDUM that closes the frozen contract's empty dpo-library field FROM a "
                 "probe receipt. It closes those two fields and NOTHING else; the contract itself "
                 "is never edited and never re-pinned (D105 a, D106 a)."),
    }

    try:
        rep = PROBE.validate(receipt, contract, contract_sha)
    except SystemExit as e:
        if receipt.get("unsatisfiable") and "THE PROBE ALREADY REFUSED" in str(e):
            u = receipt["unsatisfiable"] or {}
            return {**base,
                    "blocks": ("the TRAIN session. The environment cannot execute the frozen "
                               "recipe; the remedy is a NEW pre-registration and a separately "
                               "disclosed contrast, never a patched call (D103, D105 d, D106 b)."),
                    "satisfied": False,
                    "training": {"library": {"name": None, "version": None}},
                    "unsatisfiable_key": u.get("key"),
                    "unsatisfiable_message": u.get("message")}
        d = divergent_key(receipt, contract)
        if d is not None:
            slot, want, mine = d
            raise SystemExit(
                f"RECEIPT DIVERGES FROM THE FROZEN CONTRACT AT {slot!r}: the contract mandates "
                f"{want!r}, the receipt resolved {mine!r}. An addendum may close the two library "
                "fields and nothing else (D106 a) — a receipt carrying a different recipe is a "
                "different pre-registration. Nothing written.")
        raise SystemExit(f"{e} — no addendum may be built from a receipt the probe validator "
                         "rejects (D106 b). Nothing written.")

    d = divergent_key(receipt, contract)
    if d is not None:                       # belt: a green validator already implies no divergence
        slot, want, mine = d
        raise SystemExit(
            f"RECEIPT DIVERGES FROM THE FROZEN CONTRACT AT {slot!r}: contract {want!r} vs receipt "
            f"{mine!r}. Nothing written.")

    return {**base,
            "config_class": rep["config_class"],
            "resolved_call": {"config_kwargs": rep["resolved_config_kwargs"],
                              "trainer_kwarg_names": rep["resolved_trainer_kwarg_names"]},
            "satisfied": True,
            "trainer_class": rep["trainer_class"],
            "training": {"library": dict(rep["library"])},
            "unsatisfiable_key": None,
            "versions": rep["versions"]}


def serialise(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, indent=2) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="build the D106 addendum from a PROBE receipt")
    ap.add_argument("receipt_path", help="path to the probe_receipt.json copied back from Kaggle")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"default {DEFAULT_OUT}")
    args = ap.parse_args(argv)

    require_d106()

    receipt_path = Path(args.receipt_path)
    if not receipt_path.exists():
        raise SystemExit(
            f"NO RECEIPT AT {receipt_path}: the addendum is built FROM an observation and there is "
            "none. Run the PROBE session first (D105 c). Nothing written.")

    contract_sha = PROBE._sha_text(CONTRACT)
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    obj = build(receipt, contract, contract_sha)
    blob = serialise(obj)

    out = Path(args.out)
    if out.exists():
        if out.read_bytes() == blob.encode("utf-8"):
            print(f"NO-OP — {out} already holds exactly these bytes.")
            return 0
        raise SystemExit(
            f"REFUSING TO OVERWRITE {out}: it exists and DIFFERS from what this receipt builds. An "
            "addendum that can be re-emitted with a better answer after the first one was read is "
            "not frozen (D106). Nothing written.")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(blob)
    if obj["satisfied"]:
        lib = obj["training"]["library"]
        print(f"ADDENDUM CLOSED — {lib['name']} {lib['version']} -> {out}. The contract stays "
              f"byte-frozen at {contract_sha[:12]}..; this artifact is pinned FIFTH by the unit that "
              "wrote it, and the two library fields are the ONLY fields it closes (D106 a).")
    else:
        print(f"ADDENDUM REFUSAL — slot {obj['unsatisfiable_key']!r} has no home on the installed "
              f"DPO API -> {out}. THE TRAIN SESSION IS BLOCKED (D106 b).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
