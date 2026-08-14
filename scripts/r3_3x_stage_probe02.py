"""R3-3x -- STAGE THE CONTRACT-02 PROBE, OFFLINE. PRE-REGISTRATION + REFUSAL. NO GPU, NO PUSH, NO TRAIN.

D120 pre-registers the probe-02 session. This script is its offline pre-flight: before a GPU is ever
booked, it proves that the payload an operator would push can REACH the contract the committed kernel
is addressed at. It OBSERVES nothing about any DPO API and closes NO library field.

THE FINDING (recorded, not repaired). R3-3w (D119) retargeted sft/kaggle/kernel_r3_pref.py to
contract 02, which read_contract reads BY NAME from the pushed payload. The payload manifest and
payload.py FILES still ship r3_train_contract_01.json ONLY, so the payload cannot reach the contract
the kernel now reads and a probe pushed today would die on the GPU at read_contract. This pre-flight
clears every provenance guard and THEN REFUSES on that unreachability, writing NOTHING and exiting 2 --
the R3-3e/D93 refuse-by-pre-flight precedent. Shipping contract 02 in the payload is a DEDICATED
FOLLOW-UP unit; R3-3x keeps to pre-registration and surfaces the gap.

GUARDS FIRST, all READ rather than assumed: D120 on disk; contract 02's text and raw shas agree with
the P1-P4 freeze registry (via the existing frozen_shas() / frozen_raw_shas() accessors -- no sha is
re-spelled here) AND with the bytes on disk; the LIVE kernel's ast-located CONTRACT_NAME /
CONTRACT_TEXT_SHA256 equal contract 02's name and sha as READ from the accessors; the frozen probe
receipt carries its committed sha prefix; both contracts, the rehearsal script and both receipts are
st_mtime_ns-identical before and after. Any mismatch REFUSES, writes nothing, exits 2.

NO sha, NO hyperparameter value and NO library name is spelled here (asserted over the parse tree by
the tests). Module imports are stdlib only; the kernel, the rehearsal module and r3_p1_protocol are
imported lazily so the D105 stdlib-only property stays a guard the tests can prove.
"""
import dataclasses
import hashlib
import importlib.util
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REHEARSE = HERE / "r3_3u_sat_rehearse.py"


def _load(name, path):
    """Load a module from a file path -- neither the rehearsal module nor the kernel is on sys.path
    when this runs from the repo root, and both keep their module-level imports stdlib only."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Reuse the rehearsal module's paths, its ast contract-address locator and its receipt-prefix / key
# constants BY IMPORT, so this file re-derives none of them (and never re-spells a pin or a sha).
U = _load("r3_3u_sat_rehearse", REHEARSE)
ROOT = U.ROOT
CONTRACT_01 = U.CONTRACT_01
CONTRACT_02 = U.CONTRACT_02
PROBE_RECEIPT = U.PROBE_RECEIPT
KERNEL = U.KERNEL
REHEARSAL_RECEIPT = U.OUT
DECISIONS = ROOT / "docs" / "DECISIONS.md"
MANIFEST = ROOT / "sft" / "kaggle" / "payload_manifest.json"

CONTRACT_01_KEY = "docs/specs/r3_train_contract_01.json@R3-3o"
CONTRACT_02_KEY = U.CONTRACT_02_KEY
RECEIPT_SHA_PREFIX = U.RECEIPT_SHA_PREFIX
D120_MARKER = "| D120 "
# The payload filename the kernel reaches its contract through -- DERIVED from the registry key
# (its basename), never typed as a bare literal so it cannot drift from the pin.
CONTRACT_02_PAYLOAD_NAME = CONTRACT_02_KEY.split("@", 1)[0].rsplit("/", 1)[-1]


class Refusal(SystemExit):
    """Exit 2 AND keep the reason -- a guard refusal owes the operator both a code and a message."""

    def __init__(self, message):
        super().__init__(2)
        self.message = message

    def __str__(self):
        return self.message


def _refuse(msg):
    message = f"R3-3x REFUSED: {msg} Nothing written; no probe is staged and no GPU is licensed."
    print(message, file=sys.stderr, flush=True)
    raise Refusal(message)


def _sha_text(path):
    """Universal-newline decoded -- the rule both freeze registries pin text artifacts with."""
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _sha_raw(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _kernel_address(kernel_path):
    """The live kernel's contract address, ast-located (reusing the rehearsal module's locator so the
    'never quote a sha' rule is enforced once). Returns {constant: value} for the two address lines."""
    found = U.kernel_contract_path_finding(kernel_path)
    if not isinstance(found, list):
        _refuse("the kernel declares no module-level contract address -- it is not addressed at any "
                "contract by ast, so the retarget cannot be verified.")
    return {f["constant"]: f["value"] for f in found}


def contract_reachable(manifest_obj, contract_name, expected_raw_sha):
    """Can the assembled payload reach `contract_name`? PURE. Reachable iff the manifest declares a
    file whose dst is that name AND whose frozen sha256 equals the contract's raw sha. Returns
    (bool, reason). A payload that cannot reach its contract is a REFUSAL, not a warning (D120)."""
    entries = [e for e in manifest_obj.get("files", []) if e.get("dst") == contract_name]
    if not entries:
        shipped = sorted(e.get("dst") for e in manifest_obj.get("files", [])
                         if str(e.get("dst", "")).startswith("r3_train_contract_"))
        return False, (f"the manifest ships no {contract_name} (contract files present: "
                       f"{shipped or 'none'}) -- the retarget moved the kernel but not the payload")
    got = entries[0].get("sha256")
    if got != expected_raw_sha:
        return False, (f"the manifest ships {contract_name} at sha {str(got)[:12]}.. but contract 02 "
                       f"is {expected_raw_sha[:12]}.. -- a different contract than the kernel pins")
    return True, "reachable"


@dataclasses.dataclass
class Ctx:
    decisions: pathlib.Path
    contract_01: pathlib.Path
    contract_02: pathlib.Path
    kernel: pathlib.Path
    probe_receipt: pathlib.Path
    rehearsal_receipt: pathlib.Path
    rehearsal_script: pathlib.Path
    manifest: pathlib.Path
    # contract 02's registry claim, as four strings so a test can stand one in: PIN vs accessor, text
    # and raw. accessor_raw is what the manifest reachability check compares against.
    pin_text: str
    accessor_text: str
    pin_raw: str
    accessor_raw: str
    receipt_sha_prefix: str = RECEIPT_SHA_PREFIX
    contract_02_name: str = CONTRACT_02_PAYLOAD_NAME


def default_ctx():
    """The real wiring. The sft import is LOCAL -- the module top level stays stdlib only."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sft.eval import r3_p1_protocol as P
    return Ctx(decisions=DECISIONS, contract_01=CONTRACT_01, contract_02=CONTRACT_02, kernel=KERNEL,
               probe_receipt=PROBE_RECEIPT, rehearsal_receipt=REHEARSAL_RECEIPT,
               rehearsal_script=REHEARSE, manifest=MANIFEST,
               pin_text=P.FROZEN_SHAS[CONTRACT_02_KEY],
               accessor_text=P.frozen_shas()[CONTRACT_02_KEY],
               pin_raw=P.FROZEN_RAW_SHAS[CONTRACT_02_KEY],
               accessor_raw=P.frozen_raw_shas()[CONTRACT_02_KEY])


def preflight(ctx):
    """Guards, then the reachability finding. Returns 0 on a reachable payload (green); REFUSES (exit
    2, writing nothing) on any guard mismatch OR on an unreachable contract 02."""
    # ---- provenance guards: READ, never assumed --------------------------------------------------
    if D120_MARKER not in ctx.decisions.read_text(encoding="utf-8"):
        _refuse("D120 is not on disk in docs/DECISIONS.md -- the pre-registration this stages does "
                "not exist yet.")
    for path in (ctx.contract_01, ctx.contract_02, ctx.kernel, ctx.probe_receipt,
                 ctx.rehearsal_receipt, ctx.rehearsal_script, ctx.manifest):
        if not path.is_file():
            _refuse(f"{path} is absent.")
    if ctx.accessor_text != ctx.pin_text or ctx.accessor_raw != ctx.pin_raw:
        _refuse(f"contract 02 has DRIFTED from the P1-P4 registry: text {ctx.accessor_text[:12]}.. "
                f"vs pin {ctx.pin_text[:12]}.., raw {ctx.accessor_raw[:12]}.. vs pin "
                f"{ctx.pin_raw[:12]}..")
    c02_text, c02_raw = _sha_text(ctx.contract_02), _sha_raw(ctx.contract_02)
    if c02_text != ctx.accessor_text or c02_raw != ctx.accessor_raw:
        _refuse(f"the contract 02 bytes on disk ({c02_text[:12]}../{c02_raw[:12]}..) are not the "
                "bytes the registry accessors hashed.")
    receipt_sha = _sha_raw(ctx.probe_receipt)
    if not receipt_sha.startswith(ctx.receipt_sha_prefix):
        _refuse(f"probe receipt sha {receipt_sha[:14]}.. does not carry the frozen prefix "
                f"{ctx.receipt_sha_prefix} -- this is not the byte-immutable receipt R3-3r froze.")
    # The kernel must be addressed at contract 02 -- name AND sha, both READ (accessor / registry key
    # basename), neither typed. A kernel still addressed at contract 01 is a stale retarget.
    addr = _kernel_address(ctx.kernel)
    if addr.get("CONTRACT_NAME") != ctx.contract_02_name:
        _refuse(f"the kernel's CONTRACT_NAME is {addr.get('CONTRACT_NAME')!r}, not "
                f"{ctx.contract_02_name!r} -- it is not addressed at contract 02.")
    if addr.get("CONTRACT_TEXT_SHA256") != ctx.accessor_text:
        _refuse("the kernel's CONTRACT_TEXT_SHA256 does not equal contract 02's text sha from the "
                "registry accessor -- the address and the pin disagree.")

    # ---- the finding: is the payload able to reach the contract the kernel reads? -----------------
    mtimed = (ctx.contract_01, ctx.contract_02, ctx.rehearsal_script, ctx.rehearsal_receipt,
              ctx.probe_receipt)
    before = {p: p.stat().st_mtime_ns for p in mtimed}
    manifest_obj = json.loads(ctx.manifest.read_text(encoding="utf-8"))
    reachable, reason = contract_reachable(manifest_obj, ctx.contract_02_name, ctx.accessor_raw)
    for p, ns in before.items():
        if p.stat().st_mtime_ns != ns:
            _refuse(f"{p.name} was opened for writing during the pre-flight (st_mtime_ns moved).")

    if not reachable:
        _refuse(f"the payload cannot reach contract 02: {reason}. A probe pushed now would die on "
                "the GPU at read_contract. Shipping contract 02 in the payload (payload.py FILES + a "
                "manifest re-freeze + the PREF presence check) is a DEDICATED FOLLOW-UP unit (D120).")
    return 0


def main():
    code = preflight(default_ctx())
    print("R3-3x GREEN: the payload reaches contract 02 and the committed kernel is addressed at it. "
          "A probe session may be STAGED -- and it, not this pre-flight, is what may close the "
          "contract's library fields (D106 b). Nothing here licenses a GPU.")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
