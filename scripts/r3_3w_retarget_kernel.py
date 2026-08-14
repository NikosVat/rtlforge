#!/usr/bin/env python3
"""R3-3w -- PERFORM the pre-registered kernel retarget (D118 / docs/specs/r3_kernel_retarget_01.json).

Idempotent, ast-located, refusal-first. It makes EXACTLY the two changes the frozen spec pre-registers
to sft/kaggle/kernel_r3_pref.py and NOTHING else:

  (a) build_call stops treating CONFIG_SLOTS as the mandated MEMBERSHIP. The mandated `training`
      leaves are DERIVED AT CALL TIME from the contract build_call is handed -- the leaf names directly
      under `training`, minus the spec's eleven reasoned exclusions -- so a contract that drops a slot
      from its BYTES (contract 02 moved max_prompt_length dataset-side) drops it from the call with NO
      code change. REFUSAL SEMANTICS ARE UNCHANGED (D118 b): a mandated leaf whose candidate parameter
      is absent, or which no slot reads at all, still raises ContractUnsatisfiable before any weight
      loads. NO alias table, NO prefix or fuzzy matching, NO drop-on-miss, NO skip-unknown. CONFIG_SLOTS
      itself is NOT touched -- it stays the routing registry (slot -> observed-name candidates + value
      reader) that the R3-3v equivalence control was frozen over.
  (b) CONTRACT_NAME and CONTRACT_TEXT_SHA256 are re-pointed from contract 01 to contract 02, the name
      and sha READ through sft.eval.r3_p1_protocol.frozen_shas() -- never typed.

NO CONTRACT SHA AND NO HYPERPARAMETER VALUE IS SPELLED HERE (asserted over this file's parse tree by
the tests). The exclusion list with its reasons, the slot->leaf resolution and the derivation rule are
all READ from the R3-3v checker (scripts.r3_3v_retarget_spec_write) rather than re-implemented; the
address values are read from the frozen registry. Module imports are stdlib + the R3-3v checker (which
imports sft.eval.r3_p1_protocol lazily) only.

    uv run --frozen python scripts/r3_3w_retarget_kernel.py     # run 1 EDITED, runs 2/3 NO-OP, exit 0
"""
import ast
import hashlib
import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
KERNEL = ROOT / "sft/kaggle/kernel_r3_pref.py"
SPEC = ROOT / "docs/specs/r3_kernel_retarget_01.json"

# Registry KEYS, not shas (D118 d / step 0c): the sha and the contract filename are READ through the
# accessors keyed by these identifiers, so this file never carries a second copy of a pin or a name.
SPEC_KEY = "docs/specs/r3_kernel_retarget_01.json@R3-3v"
C01_KEY = "docs/specs/r3_train_contract_01.json@R3-3o"
C02_KEY = "docs/specs/r3_train_contract_02.json@R3-3s"

ADDRESS_CONSTS = ("CONTRACT_NAME", "CONTRACT_TEXT_SHA256")
EXCLUSIONS_CONST = "_MANDATED_EXCLUSIONS"
BUILD_CALL = "build_call"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# reuse the R3-3v checker BY IMPORT -- EXCLUDED (the eleven name+reason exclusions) and
# static_mandated_leaves (the slot->leaf resolution its equivalence control was frozen over) live
# there; re-implementing either would be a second, drift-prone spelling of the frozen spec.
W = _load("r3_3v_retarget_spec_write", ROOT / "scripts/r3_3v_retarget_spec_write.py")


class Refusal(SystemExit):
    """Exit 2 AND keep the reason. A bare SystemExit(<str>) prints but exits 1; SystemExit(2) exits 2
    but prints nothing. A refusal owes the operator both."""

    def __init__(self, message):
        super().__init__(2)
        self.message = message

    def __str__(self):
        return self.message


def _refuse(msg):
    message = f"R3-3w REFUSED: {msg} The kernel is not edited."
    print(message, file=sys.stderr, flush=True)
    raise Refusal(message)


def _sha_text(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _sha_raw(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _name_from_key(key):
    """The contract filename carried by a registry key -- READ, never spelled independently."""
    return key.split("@")[0].split("/")[-1]


def _P():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sft.eval import r3_p1_protocol as P
    return P


# ---------------------------------------------------------------- step 0a: the spec must not drift
def require_spec(P):
    """Refuse unless the frozen retarget spec's TEXT and RAW shas both equal the SIXTH P1-P4 pins,
    read through the existing accessors. Any drift between the unit that WROTE the spec (R3-3v) and
    this unit means they disagree about what is being applied -- exit 2, write nothing (step 0a)."""
    if not SPEC.is_file():
        _refuse(f"{SPEC} is absent -- there is no pre-registration to perform.")
    text_now, raw_now = P.frozen_shas().get(SPEC_KEY), P.frozen_raw_shas().get(SPEC_KEY)
    text_pin, raw_pin = P.FROZEN_SHAS.get(SPEC_KEY), P.FROZEN_RAW_SHAS.get(SPEC_KEY)
    if text_now != text_pin or raw_now != raw_pin:
        _refuse(f"the retarget spec has DRIFTED from its P1-P4 pins (text {str(text_now)[:12]}.. vs "
                f"{str(text_pin)[:12]}.., raw {str(raw_now)[:12]}.. vs {str(raw_pin)[:12]}..).")


# ---------------------------------------------------------------- the derivation block, generated
_MANDATED_LEAVES_FN = '''\
def _mandated_leaves(contract):
    """The mandated `training` leaves DERIVED from the contract handed in (D118): every leaf directly
    under `training`, minus the excluded names. EXACT set difference -- no alias table, no prefix or
    fuzzy matching, no drop-on-miss. A contract that drops a slot from its BYTES (contract 02 moved
    max_prompt_length dataset-side) drops it from the mandated set with NO code change."""
    training = contract["training"]
    excluded = {name for name, _reason in _MANDATED_EXCLUSIONS}
    return sorted(set(training) - excluded)'''

_BUILD_CALL_FN = '''\
def build_call(contract: dict, trainer_params, config_params):
    """Route the pre-registered recipe onto the OBSERVED parameter names. PURE -- no trl import, no
    filesystem, no model. Returns (config_kwargs, trainer_kwarg_names); raises
    ContractUnsatisfiable(key, observed_names) for the FIRST mandated slot that has no home.

    The mandated slot set is DERIVED from `contract` at call time (D118): only the `training` leaves
    THIS contract mandates are routed. CONFIG_SLOTS stays the routing registry (slot -> observed-name
    candidates + value reader); _SLOT_LEAF names the single leaf each slot reads, so the leaf-keyed
    derivation and the slot-keyed router meet. REFUSAL SEMANTICS ARE UNCHANGED: a mandated leaf whose
    candidate name is absent, or which no slot reads at all, raises before any weight loads."""
    trainer_params, config_params = set(trainer_params), set(config_params)
    mandated = set(_mandated_leaves(contract))
    config_kwargs = {}
    routed = set()
    for slot, candidates, value_of in CONFIG_SLOTS:
        if _SLOT_LEAF[slot] not in mandated:
            continue
        name = next((n for n in candidates if n in config_params), None)
        if name is None:
            raise ContractUnsatisfiable(slot, config_params | trainer_params)
        config_kwargs[name] = value_of(contract)
        routed.add(_SLOT_LEAF[slot])
    orphan = sorted(mandated - routed)
    if orphan:
        raise ContractUnsatisfiable(orphan[0], config_params | trainer_params)

    tokenizer_name = next((n for n in TOKENIZER_CANDIDATES if n in trainer_params), None)
    if tokenizer_name is None:
        raise ContractUnsatisfiable("tokenizer", trainer_params)
    for name in REFERENCE_NAMES:
        if name not in trainer_params:
            raise ContractUnsatisfiable(name, trainer_params)

    return config_kwargs, {"tokenizer": tokenizer_name,
                           "ref_model": "ref_model", "peft_config": "peft_config"}'''


def canonical_block():
    """The derivation machinery, GENERATED so no exclusion, reason, slot or leaf is hand-typed here:
    _MANDATED_EXCLUSIONS from W.EXCLUDED, _SLOT_LEAF from W.static_mandated_leaves (the invariant
    CONFIG_SLOTS slot->leaf map its equivalence control froze), and the two derivation functions."""
    excl = [f"{EXCLUSIONS_CONST} = ("]
    for name, reason in W.EXCLUDED:
        excl.append(f"    ({json.dumps(name)}, {json.dumps(reason)}),")
    excl.append(")")

    mapping = W.static_mandated_leaves(KERNEL)   # slot -> the one `training` leaf it reads
    slot_leaf = ["_SLOT_LEAF = {"]
    for slot in sorted(mapping):
        slot_leaf.append(f"    {json.dumps(slot)}: {json.dumps(mapping[slot])},")
    slot_leaf.append("}")

    return ("\n".join(excl) + "\n\n" + "\n".join(slot_leaf)
            + "\n\n\n" + _MANDATED_LEAVES_FN + "\n\n\n" + _BUILD_CALL_FN)


# ---------------------------------------------------------------- ast location + the pure transform
def _address_and_flags(tree):
    """{const -> (value, lineno)} for the address literals, plus whether _MANDATED_EXCLUSIONS exists.
    Each address literal must be a module-level string assignment found EXACTLY once."""
    addr, has_excl = {}, False
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            continue
        name = node.targets[0].id
        if name in ADDRESS_CONSTS:
            if not (isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
                _refuse(f"{name} is not a plain string assignment.")
            addr.setdefault(name, []).append((node.value.value, node.lineno))
        if name == EXCLUSIONS_CONST:
            has_excl = True
    for name in ADDRESS_CONSTS:
        if len(addr.get(name, [])) != 1:
            _refuse(f"{name} found {len(addr.get(name, []))} time(s) at module level, expected 1.")
    return {name: addr[name][0] for name in ADDRESS_CONSTS}, has_excl


def _region(tree):
    """The (start_lineno, end_lineno) to replace with the derivation block: from _MANDATED_EXCLUSIONS
    (post-state) or build_call (pre-state), through the end of build_call. build_call must be found
    EXACTLY once."""
    build = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == BUILD_CALL]
    if len(build) != 1:
        _refuse(f"{BUILD_CALL} found {len(build)} time(s) at module level, expected 1.")
    excl = [n for n in tree.body
            if isinstance(n, ast.Assign) and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name) and n.targets[0].id == EXCLUSIONS_CONST]
    start = min([build[0].lineno] + [n.lineno for n in excl])
    return start, build[0].end_lineno


def retarget_text(src, P):
    """PURE: given the kernel source, return the retargeted source. Address literals re-pointed at
    contract 02 (READ from frozen_shas), and the build_call region replaced by the derivation block.
    Applying it to its own output is a no-op (a fixed point), which is what makes the run idempotent."""
    tree = ast.parse(src)
    addr, _has_excl = _address_and_flags(tree)
    region_start, region_end = _region(tree)
    block = canonical_block()
    name, sha = _name_from_key(C02_KEY), P.frozen_shas()[C02_KEY]

    lines = src.split("\n")
    edits = [
        (addr["CONTRACT_NAME"][1], addr["CONTRACT_NAME"][1], f"CONTRACT_NAME = {json.dumps(name)}"),
        (addr["CONTRACT_TEXT_SHA256"][1], addr["CONTRACT_TEXT_SHA256"][1],
         f"CONTRACT_TEXT_SHA256 = {json.dumps(sha)}"),
        (region_start, region_end, block),
    ]
    for start, end, text in sorted(edits, key=lambda e: -e[0]):   # bottom-up: earlier linenos stay valid
        lines[start - 1:end] = text.split("\n")
    return "\n".join(lines)


def classify(src, P):
    """PRE (addressed at contract 01, no derivation), POST (contract 02, derivation present) or OTHER
    (a partial/foreign state this unit refuses to touch). Names and shas READ through frozen_shas."""
    addr, has_excl = _address_and_flags(ast.parse(src))
    name = {k: v[0] for k, v in addr.items()}
    c01n, c01s = _name_from_key(C01_KEY), P.frozen_shas()[C01_KEY]
    c02n, c02s = _name_from_key(C02_KEY), P.frozen_shas()[C02_KEY]
    at01 = name["CONTRACT_NAME"] == c01n and name["CONTRACT_TEXT_SHA256"] == c01s
    at02 = name["CONTRACT_NAME"] == c02n and name["CONTRACT_TEXT_SHA256"] == c02s
    if at01 and not has_excl:
        return "PRE"
    if at02 and has_excl:
        return "POST"
    return "OTHER"


def apply(write=True):
    """Read the kernel, compute the retargeted target, and act: identical -> NO-OP; a clean PRE state
    -> EDITED (written LF); anything else -> refuse rather than apply a partial edit (step 0b)."""
    P = _P()
    require_spec(P)
    src = KERNEL.read_text(encoding="utf-8")
    target = retarget_text(src, P)
    if src == target:
        return "NO-OP"
    if classify(src, P) != "PRE":
        _refuse("the kernel is in neither the pre- nor the post-retarget state recorded by the spec; "
                "refusing to apply a partial edit.")
    if write:
        with open(KERNEL, "w", encoding="utf-8", newline="\n") as f:
            f.write(target)
    return "EDITED"


def main():
    status = apply()
    print(f"R3-3w {status}: sft/kaggle/kernel_r3_pref.py "
          + ("re-pointed at contract 02 and its mandated slot set derived from the contract (D118)."
             if status == "EDITED" else
             "is already at the post-retarget state; nothing written."))
    print("  NOTHING probed, trained or licensed. The rehearsal re-run is a SEPARATE step (spec 4).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
