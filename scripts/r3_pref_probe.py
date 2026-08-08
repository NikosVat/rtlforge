#!/usr/bin/env python3
"""R3-3p — validate a pulled-back PROBE receipt against the frozen training contract (D105).

The PROBE session (sft/kaggle/kernel_r3_pref.py with PROBE=True) OBSERVES the run environment and
trains nothing. This is the host-side half of that: it takes the receipt the operator copies back
and decides, offline and with no GPU in the loop, whether a TRAIN session may be staged at all.

IT CANNOT INVENT VALUES. Every check is a comparison between the receipt and something already
frozen in the repo:

  * D105 must already be on disk, or this refuses outright — the three-session split and the
    introspection rule are what this script enforces, and enforcing an unwritten rule is not a rule.
  * the contract is the repo copy, asserted at its frozen text sha, and the receipt must name the
    SAME sha (the probe ran against the same bytes that the train run will).
  * the call is RE-RESOLVED here, by running the kernel's OWN `build_call` over the receipt's
    observed parameter names, and must agree with what the kernel resolved in the session. A
    disagreement means the two sides are not running the same routing logic, which is exactly the
    condition that would surface inside the unrecoverable session.
  * the library name and version must be PRESENT. They are what a LATER unit pins as the fifth
    P1-P4 registry entry via an ADDENDUM spec; this script does not write them anywhere, and it
    never edits docs/specs/r3_train_contract_01.json (D105 a).

    uv run --frozen python scripts/r3_pref_probe.py sft/runs/r3_train/probe_receipt.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sft.kaggle import kernel_r3_pref as KP  # noqa: E402 — stdlib-only at module level, by design

DECISIONS = ROOT / "docs/DECISIONS.md"
CONTRACT = ROOT / "docs/specs/r3_train_contract_01.json"


def require_d105(path: Path = DECISIONS) -> str:
    """Refuse to run at all unless D105 is already ruled. Same shape as r3_train_preflight's D103
    gate: a rule that can be applied and THEN written down is not a pre-registration."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise SystemExit(f"REFUSING — cannot read {path}: {e}")
    if "D105" not in text:
        raise SystemExit(
            f"REFUSING — {path.name} carries no D105 entry. The three-session split (PROBE -> TRAIN "
            "-> ARM), the introspection rule and the safe-side PROBE default are what this validator "
            "enforces; without D105 on disk it would be enforcing a rule that could still be "
            "revised to fit whatever the receipt happens to say. Nothing validated.")
    return "D105"


def _sha_text(path) -> str:
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def validate(receipt: dict, contract: dict, contract_sha: str) -> dict:
    """Every check, in order. Raises SystemExit on the first failure — there is no warning path."""
    if receipt.get("trained") is not False or receipt.get("path") != "probe":
        raise SystemExit(
            f"NOT A PROBE RECEIPT: path={receipt.get('path')!r} trained={receipt.get('trained')!r}. "
            "Only a PROBE receipt licenses a TRAIN session (D105 c).")

    got = (receipt.get("contract") or {}).get("text_sha256")
    if got != contract_sha:
        raise SystemExit(
            f"CONTRACT SHA MISMATCH: the receipt names {str(got)[:12]}.., the repo holds "
            f"{contract_sha[:12]}.. The probe observed an environment against DIFFERENT contract "
            "bytes than the ones a train run would execute. Do not stage a training run.")

    if receipt.get("unsatisfiable"):
        u = receipt["unsatisfiable"]
        raise SystemExit(
            f"THE PROBE ALREADY REFUSED: slot {u.get('key')!r} has no home on the installed DPO API. "
            f"{u.get('message')} — the environment cannot execute the frozen recipe, and dropping "
            "the key would be a NEW pre-registration (D103). Do not stage a training run.")

    env = receipt.get("env") or {}
    lib = env.get("library") or {}
    if not lib.get("name") or not lib.get("version"):
        raise SystemExit(
            f"LIBRARY UNOBSERVED: name={lib.get('name')!r} version={lib.get('version')!r}. The "
            "contract's empty library field is closed FROM THE PROBE (D105 a); a receipt that did "
            "not observe it closes nothing and this script may not guess it.")

    trainer_params, config_params = env.get("trainer_params"), env.get("config_params")
    if not trainer_params or not config_params:
        raise SystemExit(
            "THE RECEIPT CARRIES NO OBSERVED PARAMETER SETS — there is nothing to validate the "
            "pre-registered slots against, and this script cannot supply them.")

    # RE-RESOLVE with the kernel's own routing, then require the session's answer to match.
    try:
        config_kwargs, trainer_names = KP.build_call(contract, trainer_params, config_params)
    except KP.ContractUnsatisfiable as e:
        raise SystemExit(
            f"UNSATISFIABLE ON RE-RESOLUTION: {e} The receipt did not record this, so the kernel "
            "that ran and the kernel in this repo do not resolve the call the same way — that "
            "divergence is the failure mode the probe exists to catch. Do not stage a training run.")

    resolved = receipt.get("resolved_call") or {}
    mine = {"config_kwargs": dict(sorted(config_kwargs.items())),
            "trainer_kwarg_names": trainer_names}
    if resolved != mine:
        raise SystemExit(
            f"RESOLUTION DIVERGENCE — the session resolved {json.dumps(resolved, sort_keys=True)}, "
            f"this repo resolves {json.dumps(mine, sort_keys=True)} over the SAME observed names. "
            "The staged kernel and the committed kernel are not the same routing logic. Do not "
            "stage a training run.")

    # RECORDED, not enforced: the contract already fixes fp16 BECAUSE the accelerator is Turing.
    # A bf16-capable card would not void anything — it would mean the recorded REASON no longer
    # describes the hardware, which is a disclosure, not a repair.
    bf16_note = None
    if env.get("bf16_supported"):
        bf16_note = (f"the accelerator ({env.get('cuda_device_name')}) reports bf16 SUPPORTED, but "
                     "the contract fixes fp16 and the recipe is not a tuning surface (D103). "
                     "Recorded as a disclosure; the recipe does NOT change.")

    return {
        "library": lib,
        "trainer_class": env.get("trainer_class"),
        "config_class": env.get("config_class"),
        "resolved_config_kwargs": mine["config_kwargs"],
        "resolved_trainer_kwarg_names": mine["trainer_kwarg_names"],
        "versions": env.get("versions"),
        "accelerator": env.get("cuda_device_name"),
        "bf16_supported": bool(env.get("bf16_supported")),
        "bf16_note": bf16_note,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="validate a PROBE receipt against the frozen contract")
    ap.add_argument("receipt", help="path to the probe_receipt.json copied back from the session")
    args = ap.parse_args(argv)

    require_d105()
    contract_sha = _sha_text(CONTRACT)
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    receipt = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
    rep = validate(receipt, contract, contract_sha)

    print(f"PROBE RECEIPT OK — {rep['library']['name']} {rep['library']['version']} "
          f"({rep['trainer_class']} / {rep['config_class']}) satisfies the frozen contract "
          f"{contract_sha[:12]}..")
    print(f"  config kwargs  {json.dumps(rep['resolved_config_kwargs'], sort_keys=True)}")
    print(f"  trainer names  {json.dumps(rep['resolved_trainer_kwarg_names'], sort_keys=True)}")
    print(f"  stack          {json.dumps(rep['versions'], sort_keys=True)}")
    print(f"  accelerator    {rep['accelerator']}  bf16_supported={rep['bf16_supported']}")
    if rep["bf16_note"]:
        print(f"  DISCLOSURE     {rep['bf16_note']}")
    print("  NOTHING WRITTEN. The library/version are closed by an ADDENDUM spec pinned as the "
          "FIFTH P1-P4 registry entry in a LATER unit (D105 a); this script does not pin them and "
          "docs/specs/r3_train_contract_01.json stays byte-frozen.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
