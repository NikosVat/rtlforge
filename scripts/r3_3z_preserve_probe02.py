"""R3-3z S2 -- PRESERVE THE PULLED PROBE-02 RECEIPT, THEN VALIDATE IT. OFFLINE, REFUSAL-FIRST.

    python scripts/r3_3z_preserve_probe02.py <pulled_receipt_path>

The operator runs the pushed kernel on the T4 (PREF=1 PROBE=1: OBSERVE, train nothing) and pulls the
receipt back. This tool is what touches those bytes FIRST.

PRESERVE BEFORE READ (D79/D120 e). The pulled bytes are copied VERBATIM to
docs/evidence/r3/probe_receipt_02_<sha12>.json, where <sha12> is the first 12 hex of the sha256 of
those exact bytes, BEFORE anything reads them for a decision. It REFUSES (exit 2, writing nothing)
when the destination already exists with DIFFERENT bytes, when the sha is the R3-3r receipt's (a
re-pull of the old run -- probe_receipt_15388122.json stays byte-immutable), or when the input is
unreadable or not JSON.

THEN validate the preserved copy with the EXISTING scripts/r3_pref_probe.py::validate, IMPORTED and
UNMODIFIED, against the contract the kernel is addressed at (contract 02). Prints `VALIDATE: GREEN`
or `VALIDATE: RED` + the exact failing check.

Additionally REPORT (never repair, never gate on a new rule, D120 d): is the receipt's kernel-side
contract address contract 02 by sha? is resolved_call non-null? are the library name and version
present? A refusal at any slot is a legitimate RESULT to record -- this tool does not "fix" it and
writes, pins or amends NOTHING beyond the one preserved copy, which it never mutates afterwards.
"""
import argparse
import hashlib
import importlib.util
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
STAGE_PROBE02 = HERE / "r3_3x_stage_probe02.py"
PREF_PROBE = HERE / "r3_pref_probe.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Reuse the R3-3x pre-flight (paths + contract-02 accessors) and the EXISTING probe validator BY
# IMPORT. No contract-02 sha, no receipt sha and no validation logic is re-spelled here.
X = _load("r3_3x_stage_probe02", STAGE_PROBE02)
RP = _load("r3_pref_probe", PREF_PROBE)   # scripts/r3_pref_probe.py -- validate() used UNMODIFIED

ROOT = X.ROOT
CONTRACT_02 = X.CONTRACT_02
EVID = ROOT / "docs" / "evidence" / "r3"
IMMUTABLE_RECEIPT = X.PROBE_RECEIPT       # probe_receipt_15388122.json -- the R3-3r run


class Refusal(SystemExit):
    def __init__(self, message):
        super().__init__(2)
        self.message = message

    def __str__(self):
        return self.message


def _refuse(msg):
    message = f"R3-3z PRESERVE REFUSED: {msg} Nothing written."
    print(message, file=sys.stderr, flush=True)
    raise Refusal(message)


def preserve(pulled_path, evid=EVID, immutable_receipt=IMMUTABLE_RECEIPT):
    """Copy the pulled bytes VERBATIM to docs/evidence/r3/probe_receipt_02_<sha12>.json and return the
    destination Path. Refuses on the R3-3r sha, a differing-bytes collision, or non-JSON input. The
    write is idempotent: identical bytes already on disk are a NO-OP, not a rewrite."""
    pulled_path = pathlib.Path(pulled_path)
    try:
        raw = pulled_path.read_bytes()
    except OSError as e:
        _refuse(f"the pulled receipt at {pulled_path} is unreadable: {e}")
    try:
        json.loads(raw)
    except (ValueError, UnicodeDecodeError) as e:
        _refuse(f"the pulled receipt at {pulled_path} is not JSON: {e}")

    sha = hashlib.sha256(raw).hexdigest()
    if sha == hashlib.sha256(pathlib.Path(immutable_receipt).read_bytes()).hexdigest():
        _refuse("the pulled bytes ARE the byte-immutable R3-3r receipt (probe_receipt_15388122.json) "
                "-- this is a re-pull of the OLD run, not a new contract-02 probe.")

    dest = pathlib.Path(evid) / f"probe_receipt_02_{sha[:12]}.json"
    if dest.is_file() and dest.read_bytes() != raw:
        _refuse(f"{dest.name} already exists with DIFFERENT bytes -- refusing to overwrite a "
                "preserved receipt.")
    if not (dest.is_file() and dest.read_bytes() == raw):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    return dest


def _report_line(label, ok, detail):
    print(f"  [{'ok' if ok else '--'}] {label}: {detail}")


def validate_and_report(dest):
    """Validate the preserved copy with the existing validator (UNMODIFIED), against contract 02.
    Then REPORT the three additional slots without gating on them."""
    receipt = json.loads(dest.read_text(encoding="utf-8"))
    contract = json.loads(CONTRACT_02.read_text(encoding="utf-8"))
    contract_sha = X._sha_text(CONTRACT_02)
    try:
        RP.validate(receipt, contract, contract_sha)
        green = True
        print("VALIDATE: GREEN -- the preserved receipt satisfies contract 02 by the existing validator.")
    except SystemExit as e:
        green = False
        print(f"VALIDATE: RED -- {e}")

    # additional REPORT (never gated on): contract address, resolved_call, library fields.
    accessor_text = X.default_ctx().accessor_text
    got_addr = (receipt.get("contract") or {}).get("text_sha256")
    _report_line("kernel-side contract address == contract 02 by sha", got_addr == accessor_text,
                 f"receipt names {str(got_addr)[:12]}.., contract 02 is {accessor_text[:12]}..")
    resolved = receipt.get("resolved_call")
    _report_line("resolved_call non-null", resolved is not None,
                 "present" if resolved is not None else "null (the probe refused at a slot -- a result, not a defect)")
    lib = ((receipt.get("env") or {}).get("library")) or {}
    have_lib = bool(lib.get("name")) and bool(lib.get("version"))
    _report_line("library name + version present", have_lib,
                 f"name={lib.get('name')!r} version={lib.get('version')!r}")
    print(f"[preserved] {dest} (never mutated after this write).")
    return green


def main(argv=None):
    ap = argparse.ArgumentParser(description="preserve then validate a pulled probe-02 receipt")
    ap.add_argument("pulled_receipt_path", help="path to the receipt copied back from the T4 session")
    args = ap.parse_args(argv)
    dest = preserve(args.pulled_receipt_path)
    validate_and_report(dest)
    # exit 0 regardless of GREEN/RED: a RED validation is a RESULT to record (D120 d), not an error
    # in this tool. The refusal paths above are the only non-zero exits.
    return 0


if __name__ == "__main__":
    sys.exit(main())
