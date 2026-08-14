#!/usr/bin/env python3
"""R3-3v -- PRE-REGISTER the kernel retarget (D118). WRITES ONE SPEC AND TOUCHES NO CODE.

R3-3u proved OFFLINE that contract 02 is UNSATISFIED at the prompt-bound slot because build_call's
CONFIG_SLOTS mandates that slot in CODE -- a static tuple that is not derived from the contract it is
handed -- and that the kernel is still ADDRESSED at contract 01. THIS UNIT REPAIRS NONE OF THAT. It
freezes ONE spec saying exactly how a LATER unit may, BEFORE anyone can see whether the rule works.

WHAT IT READS, NEVER ASSUMES.
  - both contracts' bytes, and their TEXT/RAW shas through the EXISTING frozen_shas() /
    frozen_raw_shas() accessors -- compared against the bytes actually read. No sha is re-spelled as
    a literal anywhere in this file;
  - the CURRENT static CONFIG_SLOTS out of sft/kaggle/kernel_r3_pref.py by `ast`: each slot is
    resolved to the `training` LEAF it reads (a bare function reference is followed into its body),
    so the comparison is over contract leaves and never over a quoted tuple;
  - build_call's current signature by `inspect.signature`;
  - the leaf names directly under `training` in EACH contract.

THE EQUIVALENCE CONTROL IS THE LOAD-BEARING PART (D118 c). The derivation rule, applied to CONTRACT
01, must reproduce the static tuple's mandated leaves EXACTLY. If it does not, this writer REFUSES,
emits NO artifact and exits 2, recording both set differences. The rule is NEVER adjusted to fit the
tuple: a derivation tuned until it matches is a second spelling of the tuple.

IT PREDICTS NO OUTCOME. The acceptance pair is written down here precisely because neither half of
it is known yet: contract 02 refusing at a DIFFERENT slot after the retarget is a legitimate result
to be RECORDED, not repaired (D118 f). Nothing here counts, bounds, observes an API, edits code,
closes a library field or licenses a GPU session.

NO HYPERPARAMETER LITERAL IS SPELLED HERE -- asserted over this file's OWN parse tree against both
contracts' `training` leaf values, by the same function the test calls. Module-level imports are
stdlib only; the P1-P4 registry and the kernel are both loaded lazily.

    uv run --frozen python scripts/r3_3v_retarget_spec_write.py
"""
import argparse
import ast
import dataclasses
import hashlib
import importlib.util
import inspect
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DECISIONS = ROOT / "docs/DECISIONS.md"
CONTRACT_01 = ROOT / "docs/specs/r3_train_contract_01.json"
CONTRACT_02 = ROOT / "docs/specs/r3_train_contract_02.json"
KERNEL = ROOT / "sft/kaggle/kernel_r3_pref.py"
DEFAULT_OUT = ROOT / "docs/specs/r3_kernel_retarget_01.json"

DECISION = "D118"
UNIT = "R3-3v"

# The derivation root, and the name of the static tuple it replaces. Both are KEY/IDENTIFIER names,
# not values -- no recipe information travels in either.
ROOT_KEY = "training"
SLOTS_CONST = "CONFIG_SLOTS"
KERNEL_ADDRESS_CONSTS = ("CONTRACT_NAME", "CONTRACT_TEXT_SHA256")
# The slot the move must remove, and the only one. Asserted against the computed delta rather than
# trusted: if it is not REMOVED, the two contracts are not the pair this spec was written over.
REMOVED_SLOT_EXPECTED = "max_prompt_length"

# Registry KEYS, not shas (D118 d): every sha in the artifact is READ through the accessors, so this
# file never carries a second copy of a pin that could drift away from the registry.
C01_KEY = "docs/specs/r3_train_contract_01.json@R3-3o"
C02_KEY = "docs/specs/r3_train_contract_02.json@R3-3s"

REHEARSAL_SCRIPT = "scripts/r3_3u_sat_rehearse.py"
NEW_RECEIPT = "docs/evidence/r3/contract_02_satisfiability_rehearsal_02.json"

# ---- THE EXCLUSION LIST (D118 b) -------------------------------------------------------------
# Every leaf under `training` that is NOT a mandated trainer slot, BY NAME WITH A REASON. This is the
# only hand-authored half of the derivation, which is why (c) makes it prove itself against the
# static tuple rather than against its author's intent.
EXCLUDED = (
    ("adapter",
     "LoRA geometry, realised as a peft LoraConfig and passed as the peft_config TRAINER kwarg. It "
     "never reaches the config object, so it is not a config slot"),
    ("base_model_locked",
     "model IDENTITY, consumed by the loader (kernel_r3._load_base) before a trainer exists. "
     "Routing it would make the base model a trainer kwarg, which it is not"),
    ("checkpoint_selection",
     "a POLICY narrated in prose. It is spelled to the trainer as non-contract plumbing "
     "(EXTRA_CONFIG save_strategy), which is filtered against the observed names and is not a "
     "mandated slot"),
    ("early_stopping",
     "a POLICY ASSERTION, not a value: no callback is constructed, so there is nothing to route. "
     "Its content is that the trainer is left at its default"),
    ("effective_batch_size",
     "a DERIVED PRODUCT of per_device_train_batch_size and gradient_accumulation_steps, both of "
     "which ARE mandated. Routing it as well would double-specify the batch and could contradict "
     "its own factors"),
    ("epochs_fixed",
     "a POLICY FLAG over `epochs` (the recipe is not a tuning surface), not an independent trainer "
     "input"),
    ("library",
     "an OBSERVATION slot (D105 a). Both fields are null in both contracts and only a "
     "validator-GREEN receipt from a real run may fill them (D106 b); it is filled FROM the "
     "environment and is never routed INTO the call"),
    ("n_runs",
     "run-count policy, executed by the OPERATOR across sessions. A trainer has no parameter for "
     "how many times it will be invoked"),
    ("n_runs_rule",
     "prose stating which run IS the arm (D103). Not a value"),
    ("objective",
     "names WHICH trainer/config class the kernel resolves (TRAINER_ATTR / CONFIG_ATTR). It SELECTS "
     "the API rather than parameterising it, so it is consumed before any slot is routed"),
    ("reference_model",
     "a CONSTRUCTION rule realised as ref_model=None plus peft_config. It is routed as a TRAINER "
     "kwarg by REFERENCE_NAMES and asserted there; it is not a config slot"),
)


class Refusal(SystemExit):
    """Exit 2 AND keep the reason. A bare SystemExit(<str>) prints but exits 1; a SystemExit(2)
    exits 2 but prints nothing. A refusal owes the operator both."""

    def __init__(self, message):
        super().__init__(2)
        self.message = message

    def __str__(self):
        return self.message


def _refuse(msg):
    message = f"{UNIT} REFUSED: {msg} No spec written; nothing is pre-registered."
    print(message, file=sys.stderr, flush=True)
    raise Refusal(message)


# ---------------------------------------------------------------- readers
def require_d118(path=DECISIONS):
    """Refuse outright unless D118 is already ruled -- the gate shape require_d105/d106/d108/d109
    all use. A pre-registration written before its decision is a spec the decision could be shaped
    to fit."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        _refuse(f"cannot read {path}: {e}.")
    if DECISION not in text:
        _refuse(f"{path.name} carries no {DECISION} entry. The derivation rule, the equivalence "
                "control, the acceptance pair and the forbidden list are what these bytes assert; "
                "without the decision on disk they would assert a plan that could still be "
                "re-chosen after the spec was read.")
    return DECISION


def _sha_text(path):
    """Universal-newline decoded -- the rule both freeze registries pin text artifacts with."""
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _sha_raw(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def name_list_sha(names):
    """sha256 of the SORTED name list, one per line. Records the set without embedding it twice."""
    return hashlib.sha256(("\n".join(sorted(names)) + "\n").encode("utf-8")).hexdigest()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def training_leaves(contract):
    """The leaf names DIRECTLY under the derivation root. Refuses a contract with no root."""
    block = contract.get(ROOT_KEY)
    if not isinstance(block, dict):
        _refuse(f"a contract carries no `{ROOT_KEY}` object -- the derivation root does not exist "
                "in it and a slot set will not be invented.")
    return sorted(block)


# ---------------------------------------------------------------- the ast side
def _leaf_reads_under(node, funcs):
    """Every `<x>["training"][<name>]` read anywhere under `node`. A bare Name is resolved to its
    module-level function and THAT body is walked instead, so a slot whose reader is a named
    function (the seed) is located rather than guessed."""
    if isinstance(node, ast.Name) and node.id in funcs:
        node = funcs[node.id]
    found = []
    for sub in ast.walk(node):
        if (isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant)
                and isinstance(sub.value, ast.Subscript)
                and isinstance(sub.value.slice, ast.Constant)
                and sub.value.slice.value == ROOT_KEY
                and isinstance(sub.slice.value, str)):
            found.append(sub.slice.value)
    return found


def static_mandated_leaves(kernel_path):
    """{slot name -> the `training` leaf it reads}, LOCATED by `ast` in the kernel, never quoted.

    This is the object the equivalence control compares against: the static tuple's slot NAMES are
    the kernel's own vocabulary, but what it MANDATES is a set of contract leaves, and those are
    what a contract-derived rule can be equal to."""
    tree = ast.parse(kernel_path.read_text(encoding="utf-8"))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    slots = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == SLOTS_CONST for t in node.targets):
            slots = node.value
    if not isinstance(slots, (ast.Tuple, ast.List)):
        _refuse(f"{kernel_path.name} has no module-level {SLOTS_CONST} sequence to locate -- the "
                "kernel moved and the equivalence control has nothing to compare against.")
    mapping = {}
    for elt in slots.elts:
        if not isinstance(elt, (ast.Tuple, ast.List)) or len(elt.elts) < 3:
            _refuse(f"a {SLOTS_CONST} entry is not the (slot, candidates, reader) triple this "
                    "reader knows how to resolve.")
        slot = elt.elts[0]
        if not (isinstance(slot, ast.Constant) and isinstance(slot.value, str)):
            _refuse(f"a {SLOTS_CONST} entry does not name its slot with a string literal.")
        leaves = sorted(set(_leaf_reads_under(elt.elts[2], funcs)))
        if len(leaves) != 1:
            _refuse(f"slot {slot.value!r} reads {leaves} under `{ROOT_KEY}` -- exactly one leaf per "
                    "slot is what makes the two sets comparable, so this is not resolvable.")
        mapping[slot.value] = leaves[0]
    if not mapping:
        _refuse(f"{SLOTS_CONST} is empty.")
    return mapping


def kernel_address(kernel_path):
    """{constant -> (value, lineno)} for the module-level literals the kernel reaches a contract
    through. READ, never quoted -- (d) moves them by reading, and a test must be able to find
    them."""
    tree = ast.parse(kernel_path.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Constant):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in KERNEL_ADDRESS_CONSTS:
                out[target.id] = (node.value.value, node.lineno)
    missing = [n for n in KERNEL_ADDRESS_CONSTS if n not in out]
    if missing:
        _refuse(f"{kernel_path.name} carries no module-level {missing} -- the address this spec "
                "re-points does not exist where it was located.")
    return out


def build_call_signature(kernel_path):
    """The CURRENT signature, by introspection. The kernel is imported LAZILY and its own module
    imports are stdlib only, so this pulls in no trl and no torch."""
    kernel = _load("kernel_r3_pref_r3_3v", kernel_path)
    if not hasattr(kernel, "build_call"):
        _refuse(f"{kernel_path.name} exports no build_call to introspect.")
    return str(inspect.signature(kernel.build_call))


# ---------------------------------------------------------------- the derivation itself
def derive_mandated(contract, excluded=EXCLUDED):
    """(b): the mandated slot set, DERIVED from the contract handed in, rooted at `training` and
    nothing else, minus the exclusion list. No alias table, no prefix matching, no drop-on-miss."""
    leaves = training_leaves(contract)
    names = {n for n, _reason in excluded}
    unknown = sorted(names - set(leaves))
    if unknown:
        _refuse(f"the exclusion list names {unknown}, which are not leaves under `{ROOT_KEY}` in a "
                "contract it is applied to -- a stale exclusion silently widens the mandated set.")
    return sorted(set(leaves) - names)


def never_routed(c02):
    """(e): the DATASET-SIDE budget, derived out of contract 02 rather than typed. A top-level
    section declaring itself dataset-side lies OUTSIDE the derivation root by construction; it is
    enumerated anyway so no later reader mistakes the transplanted bound for a trainer kwarg."""
    out = []
    for key, section in c02.items():
        if not isinstance(section, dict) or section.get("side") != "DATASET":
            continue
        out.append(key)
        out += [f"{key}.{k}" for k, v in section.items()
                if isinstance(v, int) and not isinstance(v, bool)]
    if not out:
        _refuse("contract 02 declares no dataset-side section -- the bound D109 moved out of the "
                "trainer cannot be located, and it will not be named from memory.")
    return sorted(out)


def hyperparameter_literals(script_path, contracts):
    """Every banned literal spelled in `script_path`, compared over its PARSE TREE rather than by
    substring so an exit code or a slice index cannot false-fire. 0/1/2 are excluded: they are
    shared with ordinary control flow and carry no recipe information."""
    def leaves(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                yield from leaves(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from leaves(v)
        elif not isinstance(obj, bool) and obj is not None:
            yield obj

    banned = set()
    for contract in contracts:
        banned |= {v for v in leaves(contract[ROOT_KEY])
                   if not (isinstance(v, (int, float)) and abs(v) in (0, 1, 2))}
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    return sorted({repr(node.value) for node in ast.walk(tree)
                   if isinstance(node, ast.Constant) and type(node.value) is not bool
                   and node.value in banned})


# ---------------------------------------------------------------- wiring
@dataclasses.dataclass
class Ctx:
    contract_01: pathlib.Path
    contract_02: pathlib.Path
    kernel: pathlib.Path
    out: pathlib.Path
    decisions: pathlib.Path
    # The registry claim as six strings, so a test can stand one in: the PIN and what the accessor
    # computes, for contract 01's text and for contract 02's text and raw bytes.
    c01_text_pin: str
    c01_text_accessor: str
    c02_text_pin: str
    c02_text_accessor: str
    c02_raw_pin: str
    c02_raw_accessor: str
    script: pathlib.Path = pathlib.Path(__file__).resolve()


def default_ctx(out=None):
    """The real wiring. The sft import is LOCAL -- this module's top level stays stdlib only."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sft.eval import r3_p1_protocol as P
    return Ctx(contract_01=CONTRACT_01, contract_02=CONTRACT_02, kernel=KERNEL,
               out=pathlib.Path(out or DEFAULT_OUT), decisions=DECISIONS,
               c01_text_pin=P.FROZEN_SHAS[C01_KEY], c01_text_accessor=P.frozen_shas()[C01_KEY],
               c02_text_pin=P.FROZEN_SHAS[C02_KEY], c02_text_accessor=P.frozen_shas()[C02_KEY],
               c02_raw_pin=P.FROZEN_RAW_SHAS[C02_KEY],
               c02_raw_accessor=P.frozen_raw_shas()[C02_KEY])


def build_spec(ctx):
    """Guards, the derivation, the equivalence control, then the spec body. Returns the dict."""
    require_d118(ctx.decisions)
    for path in (ctx.contract_01, ctx.contract_02, ctx.kernel):
        if not path.is_file():
            _refuse(f"{path} is absent.")

    # ---- provenance: the pins, the accessors and the BYTES all agree -------------------------
    if ctx.c01_text_pin != ctx.c01_text_accessor:
        _refuse(f"contract 01 has DRIFTED from the P1-P4 registry: accessor "
                f"{ctx.c01_text_accessor[:12]}.. vs pin {ctx.c01_text_pin[:12]}..")
    if ctx.c02_text_pin != ctx.c02_text_accessor or ctx.c02_raw_pin != ctx.c02_raw_accessor:
        _refuse(f"contract 02 has DRIFTED from the P1-P4 registry: text "
                f"{ctx.c02_text_accessor[:12]}.. vs pin {ctx.c02_text_pin[:12]}.., raw "
                f"{ctx.c02_raw_accessor[:12]}.. vs pin {ctx.c02_raw_pin[:12]}..")
    read = {"c01_text": _sha_text(ctx.contract_01), "c02_text": _sha_text(ctx.contract_02),
            "c02_raw": _sha_raw(ctx.contract_02)}
    if (read["c01_text"] != ctx.c01_text_accessor or read["c02_text"] != ctx.c02_text_accessor
            or read["c02_raw"] != ctx.c02_raw_accessor):
        _refuse(f"the contract bytes this spec is being written over ({read['c01_text'][:12]}../"
                f"{read['c02_text'][:12]}..) are not the bytes the registry accessors hashed.")

    mtimes_before = {p: p.stat().st_mtime_ns for p in (ctx.contract_01, ctx.contract_02)}
    c01 = json.loads(ctx.contract_01.read_text(encoding="utf-8"))
    c02 = json.loads(ctx.contract_02.read_text(encoding="utf-8"))

    # ---- the derivation, and the control that decides whether it may be used (D118 c) ---------
    static = static_mandated_leaves(ctx.kernel)
    static_leaves = set(static.values())
    derived_01 = derive_mandated(c01)
    derived_02 = derive_mandated(c02)
    control = {
        "compared_as": f"the set of `{ROOT_KEY}` leaves each side MANDATES",
        "derived_minus_static": sorted(set(derived_01) - static_leaves),
        "identical": set(derived_01) == static_leaves,
        "located_by": "ast",
        "rule_adjusted_to_fit": False,
        "static_minus_derived": sorted(static_leaves - set(derived_01)),
        "static_slot_to_leaf": dict(sorted(static.items())),
        "static_source": f"sft/kaggle/kernel_r3_pref.py::{SLOTS_CONST}",
    }
    if not control["identical"]:
        _refuse("EQUIVALENCE CONTROL FAILED (D118 c) -- the derivation over contract 01 does not "
                f"reproduce the static {SLOTS_CONST}. derived-not-static="
                f"{control['derived_minus_static']}, static-not-derived="
                f"{control['static_minus_derived']}. The rule is NOT adjusted to fit the tuple: "
                "either the exclusion list is wrong or the kernel is not what this spec describes.")

    delta = {"added": sorted(set(derived_02) - set(derived_01)),
             "removed": sorted(set(derived_01) - set(derived_02)),
             "unchanged": sorted(set(derived_01) & set(derived_02))}
    if REMOVED_SLOT_EXPECTED not in delta["removed"]:
        _refuse(f"{REMOVED_SLOT_EXPECTED!r} is not REMOVED by the derivation across the two "
                f"contracts (removed={delta['removed']}) -- these are not the contract pair R3-3u "
                "refused over, and a retarget spec written over the wrong pair pre-registers "
                "nothing.")

    address = kernel_address(ctx.kernel)
    if address[KERNEL_ADDRESS_CONSTS[0]][0] != ctx.contract_01.name:
        _refuse(f"the kernel is addressed at {address[KERNEL_ADDRESS_CONSTS[0]][0]!r}, not "
                f"{ctx.contract_01.name!r} -- the move this spec pre-registers does not start "
                "where it says it does.")

    spelled = hyperparameter_literals(ctx.script, (c01, c02))
    if spelled:
        _refuse(f"this writer spells hyperparameter literal(s) {spelled} in its own parse tree. A "
                "spec that re-types a recipe value is a second declaration of it.")

    for path, before in mtimes_before.items():
        if path.stat().st_mtime_ns != before:
            _refuse(f"{path.name} was opened for writing while the spec was built (st_mtime_ns "
                    "moved).")

    return {
        "acceptance": {
            "conditions": [
                f"{REHEARSAL_SCRIPT}, re-run UNMODIFIED, returns RESOLVED for contract 02",
                f"AND the contract-01 control is STILL-UNSATISFIED at `{REMOVED_SLOT_EXPECTED}`",
            ],
            "different_slot_is_legitimate": (
                "contract 02 refusing at a DIFFERENT slot after the retarget is a LEGITIMATE "
                "outcome: it is RECORDED, not repaired, and it means the retarget was necessary "
                "but not sufficient (D118 f)"),
            "fills_library_fields": False,
            "licenses_gpu": (
                "only RESOLVED-with-a-refusing-control licenses the probe (D117 c). Neither "
                "outcome fills training.library.{name,version} -- only a validator-GREEN receipt "
                "from a real run may (D106 b)"),
            "new_receipt_path": NEW_RECEIPT,
            "predicts_outcome": False,
            "receipt_01_never_overwritten": True,
            "rehearsal_must_be": "byte-unchanged",
            "rehearsal_script": REHEARSAL_SCRIPT,
        },
        "build_call_signature": {
            "adaptation": ("caller adapts by inspect.signature "
                           f"({REHEARSAL_SCRIPT} already does)"),
            "changes": False,
            "current": build_call_signature(ctx.kernel),
        },
        "contract_address": {
            "constants": {name: {"lineno": lineno, "value": value}
                          for name, (value, lineno) in sorted(address.items())},
            "from": address[KERNEL_ADDRESS_CONSTS[0]][0],
            "sha_kind": "text_sha256",
            "sha_source": "sft/eval/r3_p1_protocol.py::frozen_shas()",
            "sha_value": ctx.c02_text_accessor,
            "test_owed": ("a repo test must `ast`-locate BOTH kernel literals and compare them to "
                          "that accessor, so a kernel that drifts away from the registry fails on "
                          "the host and not inside a GPU session (D118 d)"),
            "to": ctx.contract_02.name,
        },
        "contracts": {
            "contract_01": {"path": ctx.contract_01.name, "registry_key": C01_KEY,
                            "text_sha256": read["c01_text"],
                            f"{ROOT_KEY}_leaf_names": training_leaves(c01)},
            "contract_02": {"path": ctx.contract_02.name, "registry_key": C02_KEY,
                            "raw_sha256": read["c02_raw"], "text_sha256": read["c02_text"],
                            f"{ROOT_KEY}_leaf_names": training_leaves(c02)},
            "shas_read_through": ("the EXISTING frozen_shas() / frozen_raw_shas() accessors, never "
                                  "re-spelled as literals"),
        },
        "decision": DECISION,
        "delta_01_to_02": delta,
        "derivation": {
            "excluded": [{"name": n, "reason": r} for n, r in EXCLUDED],
            "never_routed": never_routed(c02),
            "never_routed_rule": (
                "derived out of contract 02: a top-level section declaring itself dataset-side "
                "lies OUTSIDE the derivation root by construction, and is enumerated anyway "
                "(D118 e)"),
            "root_key_path": ROOT_KEY,
            "rule": (
                "AT CALL TIME, from the contract object build_call is handed: the leaf names "
                f"directly under `{ROOT_KEY}` and nothing else, minus the exclusion list below. NO "
                "alias table, NO fuzzy or prefix matching, NO drop-on-miss, NO skip-unknown"),
        },
        "equivalence_control": control,
        "flags": {
            "applies_no_bound": True,
            "closes_library_fields": False,
            "counts_nothing": True,
            "edits_no_code": True,
            "licenses_gpu_session": False,
            "observes_no_api": True,
            "predicts_no_outcome": True,
        },
        "forbidden": [
            f"dropping or renaming `{REMOVED_SLOT_EXPECTED}`",
            "relaxing the router",
            "editing either contract",
            "moving any hyperparameter VALUE",
            "pinning the addendum (D109 f)",
            "staging PREF=1 PROBE=0",
            "booking a T4",
        ],
        "mandated_slots_contract_01": {"names": derived_01, "sha256": name_list_sha(derived_01),
                                       "size": len(derived_01)},
        "mandated_slots_contract_02": {"names": derived_02, "sha256": name_list_sha(derived_02),
                                       "size": len(derived_02)},
        "note": (
            "PRE-REGISTRATION ONLY (D118 a). This unit performs NONE of the retarget: the kernel, "
            "both contracts, the rehearsal script and its first receipt are all byte-unchanged. "
            "Nothing here is a probe result, a retention count or a P1-P4 number."),
        "refusal_semantics": (
            "UNCHANGED: a mandated slot with no home among the observed parameter names still "
            "raises ContractUnsatisfiable before any weight loads. Deriving the slot list removes "
            "a hardcoded MEMBERSHIP, never the REFUSAL (D118 b)"),
        "unit": UNIT,
        "what": (
            "the PRE-REGISTERED spec for retargeting sft/kaggle/kernel_r3_pref.py from contract 01 "
            "to contract 02 and for replacing the static mandated-slot tuple with a derivation "
            "over the contract build_call is handed, frozen BEFORE any of it is performed"),
    }


def serialise(obj):
    """LF, sort_keys, trailing newline, ASCII."""
    blob = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    if not blob.isascii():
        _refuse("the spec body is not ASCII.")
    return blob


def emit(out, blob):
    """IDEMPOTENT. First run WRITES. Every later run rebuilds into a SEPARATE temp path, compares
    byte for byte, and is a NO-OP when they agree; a DIFFERING rebuild HARD-FAILS rather than
    overwriting -- a pre-registration that can be re-emitted with a better answer is not frozen."""
    if out.exists():
        tmp = out.with_name(out.name + ".rebuild.tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(blob)
        same = tmp.read_bytes() == out.read_bytes()
        tmp.unlink()
        if not same:
            _refuse(f"{out.name} exists and DIFFERS from what this writer rebuilds. Refusing to "
                    "overwrite a frozen pre-registration.")
        return "NO-OP"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(blob)
    return "WRITTEN"


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=f"{UNIT} pre-register the kernel retarget ({DECISION})")
    ap.add_argument("--out", default=None, help=f"default {DEFAULT_OUT}")
    args = ap.parse_args(argv)

    ctx = default_ctx(args.out)
    spec = build_spec(ctx)
    blob = serialise(spec)
    what = emit(ctx.out, blob)

    ec = spec["equivalence_control"]
    print(f"{UNIT} {DECISION} | derivation root `{ROOT_KEY}` minus {len(EXCLUDED)} excluded leaves")
    print(f"  equivalence control vs {ec['static_source']} (ast): identical={ec['identical']}")
    print(f"  mandated slots: contract 01 = {spec['mandated_slots_contract_01']['size']} "
          f"({spec['mandated_slots_contract_01']['sha256'][:12]}..), contract 02 = "
          f"{spec['mandated_slots_contract_02']['size']} "
          f"({spec['mandated_slots_contract_02']['sha256'][:12]}..)")
    print(f"  delta 01->02: removed={spec['delta_01_to_02']['removed']}, "
          f"added={spec['delta_01_to_02']['added']}")
    print(f"  address: {spec['contract_address']['from']} -> {spec['contract_address']['to']}, "
          f"{spec['contract_address']['sha_kind']} {spec['contract_address']['sha_value'][:12]}.. "
          f"READ from {spec['contract_address']['sha_source']}")
    print(f"  never_routed: {spec['derivation']['never_routed']}")
    print(f"[spec] {ctx.out} {what}")
    print(f"{UNIT} PRE-REGISTERED ONLY: the kernel is NOT edited, no contract is opened, no "
          "rehearsal is re-run and no GPU session is licensed. The retarget is a LATER unit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
