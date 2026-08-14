"""R3-3u -- CONTRACT-02 SATISFIABILITY REHEARSAL. OFFLINE, NON-OBSERVATIONAL, NOTHING TRAINED.

R3-3l TRAIN is blocked on a NEW probe against contract 02 (D106 b), and a probe costs a Kaggle T4
session. This asks the cheaper question first, with NO GPU and NO network: does contract 02's
mandated hyperparameter set route onto the 150 parameter names ALREADY FROZEN in the probe receipt?

WHAT THIS IS NOT (D117 a). It OBSERVES NOTHING about any DPO API installed in THIS environment: the
accepted names are READ off docs/evidence/r3/probe_receipt_15388122.json, a frozen artifact of the
one real Kaggle run, and no signature here is inspected for them. It closes NO library field --
training.library.{name,version} stay null in both contracts and only a validator-GREEN receipt from a
real run may fill them (D106 b). Its receipt is pinned in NEITHER registry (FIVE / ELEVEN unmoved).

WHAT IT DOES.
  - GUARDS FIRST, all READ rather than assumed: contract 02's text and raw shas agree with the P1-P4
    freeze registry (via the existing frozen_shas() / frozen_raw_shas() accessors -- the pin is not
    re-spelled here) AND with the bytes actually replayed; the probe receipt's sha carries the frozen
    prefix; both contracts' st_mtime_ns are identical before and after. Any mismatch REFUSES, writes
    NOTHING and exits 2.
  - REPLAYS the frozen name set through sft.kaggle.kernel_r3_pref.build_call UNMODIFIED (D117 b),
    once with contract 02 and once with contract 01 as a POSITIVE CONTROL (D117 d). The caller is
    adapted to build_call's real signature via `inspect.signature`; build_call, its validator and
    every other kernel line are untouched.
  - RECORDS the outcome. A mandated slot with no home is THE RESULT, not a bug to repair: it is
    named in `unresolved`, the receipt is still written, and the run exits 2. A GREEN rehearsal
    LICENSES a probe session; a RED one BLOCKS it (D117 c).

NO HYPERPARAMETER VALUE IS SPELLED HERE. Every value build_call routes comes out of the contract
bytes it is handed; this script never names one (asserted over its parse tree by the tests). Module
imports are stdlib only; kernel_r3_pref is imported lazily inside `_k()` so the D105 stdlib-only
property stays a guard the tests can prove rather than a comment.
"""
import ast
import dataclasses
import hashlib
import importlib.util
import inspect
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
RESOLVER = HERE / "r3_3t_resolve_open_items.py"


def _load(name, path):
    """Load a module from a file path. Used for the resolver (whose module imports are stdlib only)
    and, lazily, for the kernel -- neither is on sys.path when this runs from the repo root."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("r3_3t_resolve_open_items", RESOLVER)   # reuse the paths BY IMPORT, re-deriving none
ROOT = R.ROOT
CONTRACT_01 = R.CONTRACT_01
CONTRACT_02 = R.CONTRACT_02
PROBE_RECEIPT = R.PROBE_RECEIPT
KERNEL = ROOT / "sft" / "kaggle" / "kernel_r3_pref.py"
OUT = R.EVID / "contract_02_satisfiability_rehearsal_01.json"

# Registry KEYS, not shas: the sha is READ through the accessors so this file never carries a second
# copy of a pin that could drift away from the registry (D117 a).
CONTRACT_02_KEY = "docs/specs/r3_train_contract_02.json@R3-3s"
RECEIPT_SHA_PREFIX = "153881224761e3"

# WHERE THE ACCEPTED NAMES LIVE IN THE RECEIPT. Found by walking the parsed JSON of
# docs/evidence/r3/probe_receipt_15388122.json: NO single key holds all 150. The accepted set is the
# UNION of two sibling lists under `env` -- config_params (138 names, trl.DPOConfig.__init__) and
# trainer_params (13 names, trl.DPOTrainer.__init__) -- 138 + 13 = 150, exactly the count
# ContractUnsatisfiable.observed_names reported when the real probe refused. Those two key paths are
# pinned here; either one absent is a refusal, because a name set assembled from a receipt that does
# not carry it would be a name set this script invented.
NAME_SET_KEY_PATHS = {"config_params": ("env", "config_params"),
                      "trainer_params": ("env", "trainer_params")}
# The slot the frozen receipt records the real probe refusing at. READ, never hardcoded -- it is what
# the contract-01 positive control must reproduce (D117 d).
UNSAT_KEY_PATH = ("unsatisfiable", "key")


class Refusal(SystemExit):
    """Exit 2 AND keep the reason. A bare SystemExit(<str>) prints its message but exits 1, and a
    SystemExit(2) exits 2 but prints nothing; a guard refusal owes the operator both."""

    def __init__(self, message):
        super().__init__(2)
        self.message = message

    def __str__(self):
        return self.message


def _refuse(msg):
    message = f"R3-3u REFUSED: {msg} Nothing written; no rehearsal number exists."
    print(message, file=sys.stderr, flush=True)
    raise Refusal(message)


def _sha_text(path):
    """Universal-newline decoded -- the rule both freeze registries pin text artifacts with."""
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _sha_raw(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dig(obj, key_path):
    """Walk a parsed receipt to a pinned key path. Returns None when any hop is absent."""
    for hop in key_path:
        if not isinstance(obj, dict) or hop not in obj:
            return None
        obj = obj[hop]
    return obj


def _k(kernel_path=None):
    """The kernel, imported LAZILY. Nothing at this module's top level pulls it, and the kernel's own
    module-level imports are stdlib only, so this brings in no trl and no torch (D105)."""
    return _load("kernel_r3_pref", kernel_path or KERNEL)


@dataclasses.dataclass
class Ctx:
    contract_01: pathlib.Path
    contract_02: pathlib.Path
    receipt: pathlib.Path
    kernel: pathlib.Path
    out: pathlib.Path
    # The registry claim, as four strings so a test can stand one in: the PIN and what the accessor
    # computes, for text and for raw bytes.
    pin_text: str
    accessor_text: str
    pin_raw: str
    accessor_raw: str
    # A field rather than a bare constant only so the tests can stand in a receipt of their own; the
    # real run takes the frozen prefix below and never overrides it.
    receipt_sha_prefix: str = RECEIPT_SHA_PREFIX


def default_ctx():
    """The real wiring. The sft import is LOCAL — the top level stays stdlib only."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sft.eval import r3_p1_protocol as P
    return Ctx(contract_01=CONTRACT_01, contract_02=CONTRACT_02, receipt=PROBE_RECEIPT,
               kernel=KERNEL, out=OUT,
               pin_text=P.FROZEN_SHAS[CONTRACT_02_KEY],
               accessor_text=P.frozen_shas()[CONTRACT_02_KEY],
               pin_raw=P.FROZEN_RAW_SHAS[CONTRACT_02_KEY],
               accessor_raw=P.frozen_raw_shas()[CONTRACT_02_KEY])


def kernel_contract_path_finding(kernel_path):
    """D117 (e): locate BY `ast` -- never by quotation -- the literal the kernel reaches a contract
    through. Module-level string assignments whose target or value names a contract. A FINDING for a
    later disclosed retarget unit; nothing here repairs it."""
    tree = ast.parse(kernel_path.read_text(encoding="utf-8"))
    found = []
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Constant):
            continue
        value = node.value.value
        if not isinstance(value, str):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and (
                    "contract" in target.id.lower() or "contract" in value.lower()):
                found.append({"constant": target.id, "lineno": node.lineno, "value": value})
    return found or "not hardcoded"


def _replay(kernel, contract, trainer_params, config_params):
    """Call build_call UNMODIFIED, adapting the CALLER to its real signature. Returns
    (routed_map, unresolved_slot_or_None)."""
    sig = inspect.signature(kernel.build_call)
    available = {"contract": contract, "trainer_params": trainer_params,
                 "config_params": config_params}
    missing = [n for n in sig.parameters if n not in available]
    if missing:
        _refuse(f"build_call's signature asks for {missing}, which this caller cannot supply -- the "
                "kernel moved and the HARNESS, not the API, is what is wrong.")
    try:
        config_kwargs, trainer_names = kernel.build_call(
            **{n: available[n] for n in sig.parameters})
    except kernel.ContractUnsatisfiable as e:
        return {}, e.key
    slots = [slot for slot, _cands, _value_of in kernel.CONFIG_SLOTS]
    if len(slots) != len(config_kwargs):
        _refuse(f"build_call routed {len(config_kwargs)} config kwargs for {len(slots)} mandated "
                "slots -- the slot->name map cannot be read off the return value.")
    routed = dict(zip(slots, config_kwargs))
    routed.update(trainer_names)
    return routed, None


def rehearse(ctx):
    """Guards, then the two replays, then the receipt body. Returns (exit_code, receipt)."""
    # ---- provenance guards: READ, never assumed --------------------------------------------------
    for path in (ctx.contract_01, ctx.contract_02, ctx.receipt, ctx.kernel):
        if not path.is_file():
            _refuse(f"{path} is absent.")
    if ctx.accessor_text != ctx.pin_text or ctx.accessor_raw != ctx.pin_raw:
        _refuse(f"contract 02 has DRIFTED from the P1-P4 registry: text {ctx.accessor_text[:12]}.. "
                f"vs pin {ctx.pin_text[:12]}.., raw {ctx.accessor_raw[:12]}.. vs pin "
                f"{ctx.pin_raw[:12]}..")
    c02_text, c02_raw = _sha_text(ctx.contract_02), _sha_raw(ctx.contract_02)
    if c02_text != ctx.accessor_text or c02_raw != ctx.accessor_raw:
        _refuse(f"the contract 02 bytes about to be replayed ({c02_text[:12]}../{c02_raw[:12]}..) "
                "are not the bytes the registry accessors hashed.")
    receipt_sha = _sha_raw(ctx.receipt)
    if not receipt_sha.startswith(ctx.receipt_sha_prefix):
        _refuse(f"probe receipt sha {receipt_sha[:14]}.. does not carry the frozen prefix "
                f"{ctx.receipt_sha_prefix} -- this is not the receipt R3-3r froze.")

    mtimes_before = {p: p.stat().st_mtime_ns for p in (ctx.contract_01, ctx.contract_02)}

    receipt = json.loads(ctx.receipt.read_text(encoding="utf-8"))
    names = {}
    for label, key_path in NAME_SET_KEY_PATHS.items():
        value = _dig(receipt, key_path)
        if not isinstance(value, list):
            _refuse(f"the probe receipt has no list at {'.'.join(key_path)} -- the accepted "
                    f"{label} cannot be read and will not be invented.")
        names[label] = value
    expected_slot = _dig(receipt, UNSAT_KEY_PATH)
    name_set = sorted(set(names["config_params"]) | set(names["trainer_params"]))
    # SIZE and SHA only -- the names themselves are never embedded here (D117 a).
    name_set_sha = hashlib.sha256(("\n".join(name_set) + "\n").encode("utf-8")).hexdigest()

    # ---- the two replays, build_call UNMODIFIED --------------------------------------------------
    kernel = _k(ctx.kernel)
    c02 = json.loads(ctx.contract_02.read_text(encoding="utf-8"))
    c01 = json.loads(ctx.contract_01.read_text(encoding="utf-8"))
    routed, unresolved = _replay(kernel, c02, names["trainer_params"], names["config_params"])
    _control_routed, control_slot = _replay(
        kernel, c01, names["trainer_params"], names["config_params"])

    for path, before in mtimes_before.items():
        if path.stat().st_mtime_ns != before:
            _refuse(f"{path.name} was opened for writing during the rehearsal (st_mtime_ns moved).")

    # ---- the control decides whether any of this may be believed (D117 d) ------------------------
    if control_slot is None or control_slot != expected_slot:
        _refuse("the contract 01 POSITIVE CONTROL did not reproduce the frozen refusal (got "
                f"{control_slot!r}, expected {expected_slot!r}) -- the HARNESS is wrong, not the "
                "API.")

    out = {
        "applies_no_bound": True,
        "contract_01_text_sha": _sha_text(ctx.contract_01),
        "contract_02_text_sha": c02_text,
        "control": {"expected_slot": expected_slot, "refused": True, "slot": control_slot},
        "counts_nothing": True,
        "decision": "D117",
        "kernel_contract_path_finding": kernel_contract_path_finding(ctx.kernel),
        "library_fields_closed": False,
        "name_set_sha": name_set_sha,
        "name_set_size": len(name_set),
        "note": ("SECONDARY AND NON-OBSERVATIONAL (D117 a). The accepted parameter names were READ "
                 "off the frozen probe receipt, not observed on any API installed here. This is not "
                 "a probe result and not a P1-P4 number; it licenses or blocks a probe session and "
                 "closes nothing."),
        "observes_no_api": True,
        "pins_nothing": True,
        "receipt_sha": receipt_sha,
        "result": "RESOLVED" if unresolved is None else "UNSATISFIED",
        "routed": routed,
        "unit": "R3-3u",
        "unresolved": [] if unresolved is None else [unresolved],
    }
    return (0 if unresolved is None else 2), out


def write_receipt(path, obj):
    """LF, sort_keys, trailing newline, IDEMPOTENT: identical bytes are a NO-OP, not a rewrite."""
    blob = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    if path.is_file() and path.read_bytes() == blob.encode("utf-8"):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(blob)
    return True


def main():
    ctx = default_ctx()
    code, out = rehearse(ctx)
    wrote = write_receipt(ctx.out, out)
    print(json.dumps(out, indent=2, sort_keys=True))
    print(f"[receipt] {ctx.out} {'WRITTEN' if wrote else 'NO-OP (byte-identical)'}")
    if code:
        print(f"R3-3u {out['result']}: the mandated slot(s) {out['unresolved']} have no home among "
              f"the {out['name_set_size']} frozen names. The receipt is written. STOP -- do NOT "
              "repair build_call, do NOT edit either contract, and do NOT spend a GPU session on a "
              "call already known to refuse (D117 b/c). The next unit is a NEW pre-registration.",
              file=sys.stderr, flush=True)
        raise SystemExit(code)
    print(f"R3-3u RESOLVED: every mandated slot routes onto the {out['name_set_size']} frozen names "
          "and the contract-01 control refused as recorded. A probe session is LICENSED -- and it, "
          "not this rehearsal, is what may close the contract's library fields (D106 b).")


if __name__ == "__main__":
    main()
