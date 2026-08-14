"""Kaggle T4 entrypoint for RTLForge R3-3l PREFERENCE TRAINING (DPO). Human-triggered.

CONTRACT: docs/specs/r3_train_contract_01.json, text sha256 d7b48c46e1da.. — pre-registered at
R3-3o (D103) and BYTE-FROZEN. This kernel EXECUTES that contract; it does not decide anything in it.
Every hyperparameter is READ from the contract shipped in the payload, and the contract's sha is
asserted against the payload copy before a single weight moves.

THIS KERNEL HAS TWO PATHS AND THE SAFE ONE IS THE DEFAULT (D105 d).

  PROBE = True   (committed default)  resolve the DPO environment, write probe_receipt.json, RETURN.
                                      NOTHING in the training branch runs. An UNSTAGED kernel
                                      CANNOT TRAIN — the same rule as kernel_r3_cand's CAND=False,
                                      with the sign that makes the harmless path the default one.
  PROBE = False  (BAKED by build_and_push.sh, PREF=1)  train the adapter, save it, write
                                      train_receipt.json. Arm generation is a LATER unit (D105 c).

WHY A PROBE SESSION EXISTS AT ALL (D105 b). The DPO call is built BY INTROSPECTION, never from
memory: `resolve_dpo_env()` reads the INSTALLED trainer's and config's `__init__` parameter names
via `inspect.signature`, and `build_call()` routes every contract-mandated hyperparameter to a name
that is IN those observed sets or RAISES ContractUnsatisfiable BEFORE ANY WEIGHT LOADS. TRL has
crossed a major (v1.x shipped; `tokenizer` -> `processing_class` landed at ~0.12; `keep_end` is
deprecated for removal in v2.0.0), so a hand-written call is a known way to lose an unrecoverable
GPU session — and the cheapest possible discovery of that is a session that trains nothing.

MODULE-LEVEL IMPORTS ARE STDLIB ONLY, and that is load-bearing rather than tidy: torch,
transformers, trl, peft and datasets are imported INSIDE the functions that need them, so this
module imports on the host and in the hermetic R0 image (neither has them), the PROBE path can
return before anything heavy loads, and tests/test_r3_pref_kernel.py can exercise `build_call` and
`assert_no_leakage` as ordinary pure functions. The payload bootstrap is called from main() for the
same reason — importing this module must not glob /kaggle/input or mutate sys.path.

REUSED, never forked:
  kernel_r2f._preflight / _hw_check / _pip_install_lock / _dump_pip_freeze  (hash-pinned payload)
  kernel_r3._load_base / assert_arm_load_config / _render                   (the SAME renderer the
      referent's 197 rows were built through — a second renderer is a confound on top of the arm)
  sft/configs/qlora_t4.yaml lora_target_modules                             (the attention + MLP
      projections the contract names in prose; read, not re-spelled)

DETERMINISM IS NOT CLAIMED for the weights. The seed is a code literal (D40) and the recipe is
fixed, but a T4 training run is not byte-reproducible; the contract's n_runs rule governs instead —
the FIRST run whose artifacts pass the pre-registered checks IS the arm.
"""
# ---- RUN MODE (line rewritten by build_and_push.sh — do not reformat) ----
PROBE = True   # PROBE_FLAG_LINE
PINNED_MANIFEST_SHA = ""   # PINNED_MANIFEST_SHA_LINE
import datetime  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import uuid  # noqa: E402

KERNEL_SCRIPT = "kernel_r3_pref.py"
KERNEL_UNIT = "R3-3p"
KERNEL_IDENTITY = f"[kernel] unit={KERNEL_UNIT} script=kernel_r3_pref.py"
# The kernel slug build_and_push.sh DERIVES from (KERNEL_UNIT, script stem) — recomputed here by the
# same rule so a run can NAME the Kaggle page it ran on without a push-time rewrite (R3-2q-a).
KERNEL_SLUG = re.sub(r"[^a-z0-9]+", "-",
                     f"rtlforge-{KERNEL_UNIT}-{KERNEL_SCRIPT[len('kernel_'):-3]}".lower()).strip("-")
# ---- RUN MODE, RESOLVED --------------------------------------------------------------------
# BAKED by build_and_push.sh and env-overridable locally, exactly like SMOKE/CAND/SHARD: a Kaggle
# session inherits no operator environment, so an env-only flag would silently never arrive
# (R3-2q-b). The default is the SAFE side — see the module docstring and D105(d).
PROBE = os.environ.get("PROBE", "1" if PROBE else "0") not in ("", "0", "false", "False")
RUN_ID = str(uuid.uuid4())
RUN_STARTED_UTC = (datetime.datetime.now(datetime.timezone.utc)
                   .replace(microsecond=0).isoformat().replace("+00:00", "Z"))
RUN_PATH = "probe" if PROBE else "pref_train"
# Same banner SHAPE the arm, the screen and the candidate kernel use, so one reader parses all four.
MODE_BANNER = (f"[mode] SCREEN_N=0 path={RUN_PATH} kernel_script={KERNEL_SCRIPT} "
               f"run_id={RUN_ID}")

# FIRST EXECUTABLE STATEMENTS — ahead of the bootstrap and every sft import, so even an import-time
# crash is attributable to a NAMED kernel (R3-2f). __main__-guarded so IMPORTING this module is
# silent, which is what lets the host tests import it at all.
if __name__ == "__main__":
    print(MODE_BANNER, flush=True)
    print(KERNEL_IDENTITY, flush=True)

# ---- WHAT THE PAYLOAD MUST CARRY -------------------------------------------------------------
PAYLOAD_SLUG = "rtlforge-sft-r2e"   # dataset slug, from sft/kaggle/dataset-metadata.json
MANIFEST_NAME = "payload_manifest.json"   # a root is valid only if THIS sits directly under it

CONTRACT_NAME = "r3_train_contract_02.json"
# The contract's text sha256, spelled here as a LITERAL on purpose: the payload copy is asserted
# against it before any weight loads, so a stale or edited contract in an attached dataset version
# cannot become the recipe a GPU session executes. This is the ONLY sha this kernel pins.
CONTRACT_TEXT_SHA256 = "b40db0a1f5692e5ab9c153260ab3839aa8a3495601f7d0193169a9cb3237c78e"
PAIRS_NAME = "pairs.union_None_pool_growth_01.jsonl"
N_PAIRS = 183          # the ADMITTED set (dc4a6d928e6f.., "admitted": true). An INPUT, never a result.
N_PROBLEMS = 67
# The LEG_A id list, read from the referent PREDS rows exactly as scripts/r3_cand_overlap.eval_ids
# reads them — never a hardcoded id list, which is a second declaration of the eval split that can
# drift away from the artifact P1-P4 actually scores.
LEG_A_PREDS_NAME = "r3_baseline_preds.jsonl"
LEG_A_LEG = "A_4bit_nf4"
LEG_A_N = 197
LORA_YAML_NAME = "sft/configs/qlora_t4.yaml"   # lora_target_modules lives here, and only here

PROBE_RECEIPT_NAME = "probe_receipt.json"
TRAIN_RECEIPT_NAME = "train_receipt.json"
ADAPTER_DIRNAME = "r3_pref_adapter"

# The seed, BY CODE (D40) — a seed passed by hand is a seed that can be re-passed after seeing a
# loss. The contract carries the POLICY, not the number, which is why the number lives here.
TRAIN_SEED = 20260808

LOGGING_STEPS = 10

# ---- THE INTROSPECTED CALL (D105 b) ----------------------------------------------------------
# The library is an OBSERVATION, not a decision (D105 a): the NAME is looked for here, the VERSION
# is read off the installed distribution, and neither is pinned in the frozen contract.
DPO_LIB_CANDIDATES = ("trl",)
TRAINER_ATTR = "DPOTrainer"
CONFIG_ATTR = "DPOConfig"
ENV_PACKAGES = ("torch", "transformers", "peft", "bitsandbytes", "datasets", "accelerate")


class ContractUnsatisfiable(Exception):
    """A pre-registered slot has no accepted parameter on the INSTALLED DPO API.

    Raised BEFORE any weight loads. Never downgraded to a warning and never resolved by dropping the
    key: a dropped beta or a dropped max_prompt_length trains a DIFFERENT recipe than the one D103
    pre-registered, and D103's own terms make a changed recipe a NEW pre-registration rather than a
    swap-in. Carries the observed parameter names so the failure is diagnosable from the receipt."""

    def __init__(self, key: str, observed_names):
        self.key = key
        self.observed_names = sorted(observed_names)
        super().__init__(
            f"CONTRACT UNSATISFIABLE: the pre-registered slot {key!r} has no accepted parameter on "
            f"the installed DPO trainer/config. Observed: {self.observed_names}. Refusing before any "
            "weight loads — dropping a mandated hyperparameter would train a recipe nobody "
            "pre-registered (D103/D105).")


def _seed_by_code(contract: dict) -> int:
    """The contract fixes the seed POLICY; the number is code (D40). A changed policy stops here."""
    policy = contract["training"]["seed"]["policy"]
    if not str(policy).startswith("BY CODE"):
        raise ContractUnsatisfiable("seed", [f"contract seed policy={policy!r}"])
    return TRAIN_SEED


# slot -> (candidate parameter names IN PREFERENCE ORDER, how the VALUE is read off the contract).
# NO hyperparameter literal appears anywhere below or at the call site: every value is a lookup into
# the frozen contract, so the recipe that runs is the recipe that was pre-registered, by construction.
CONFIG_SLOTS = (
    ("beta", ("beta",), lambda c: c["training"]["beta"]),
    ("loss_type", ("loss_type",), lambda c: c["training"]["loss"]),
    ("max_length", ("max_length",), lambda c: c["training"]["max_length"]),
    ("max_prompt_length", ("max_prompt_length",), lambda c: c["training"]["max_prompt_length"]),
    ("epochs", ("num_train_epochs",), lambda c: c["training"]["epochs"]),
    ("learning_rate", ("learning_rate",), lambda c: c["training"]["learning_rate"]),
    ("lr_schedule", ("lr_scheduler_type",), lambda c: c["training"]["lr_scheduler_type"]),
    ("warmup", ("warmup_ratio",), lambda c: c["training"]["warmup_ratio"]),
    ("batch", ("per_device_train_batch_size",),
     lambda c: c["training"]["per_device_train_batch_size"]),
    ("grad_accum", ("gradient_accumulation_steps",),
     lambda c: c["training"]["gradient_accumulation_steps"]),
    ("grad_checkpointing", ("gradient_checkpointing",),
     lambda c: c["training"]["gradient_checkpointing"]),
    # fp16 is a HARDWARE CONSTRAINT recorded as a reason, not a knob: the accelerator is Turing and
    # bf16 is unavailable on it. Read as a predicate over the contract's precision block.
    ("fp16", ("fp16",), lambda c: c["training"]["precision"]["compute"] == "fp16"),
    ("seed", ("seed",), _seed_by_code),
)

# The tokenizer slot is the one that has actually MOVED: `tokenizer` -> `processing_class` at ~TRL
# 0.12. First match wins, so a modern install resolves to processing_class and a legacy one to
# tokenizer without either name being written at the call site.
TOKENIZER_CANDIDATES = ("processing_class", "tokenizer")
# The reference model the contract mandates is the SAME 4-bit base with the ADAPTER DISABLED, which
# is what ref_model=None + peft_config MEANS to a DPO trainer. Both names must be accepted or this
# kernel would have to build a second set of reference weights — i.e. a second load config waiting
# to happen (D38/D39/D56). "Accepts None" is exercised by PASSING None; the probe receipt carries
# the full parameter list so the host validator can see both names before a TRAIN session is booked.
REFERENCE_NAMES = ("ref_model", "peft_config")
# Non-contract call plumbing. Filtered against the observed config parameters so a renamed HF field
# cannot turn into a TypeError hours into a session; none of these is a hyperparameter, and
# save_strategy="no" is the contract's "final, no selection" spelled to the trainer.
EXTRA_CONFIG = (("save_strategy", "no"), ("report_to", []), ("logging_steps", LOGGING_STEPS))


_MANDATED_EXCLUSIONS = (
    ("adapter", "LoRA geometry, realised as a peft LoraConfig and passed as the peft_config TRAINER kwarg. It never reaches the config object, so it is not a config slot"),
    ("base_model_locked", "model IDENTITY, consumed by the loader (kernel_r3._load_base) before a trainer exists. Routing it would make the base model a trainer kwarg, which it is not"),
    ("checkpoint_selection", "a POLICY narrated in prose. It is spelled to the trainer as non-contract plumbing (EXTRA_CONFIG save_strategy), which is filtered against the observed names and is not a mandated slot"),
    ("early_stopping", "a POLICY ASSERTION, not a value: no callback is constructed, so there is nothing to route. Its content is that the trainer is left at its default"),
    ("effective_batch_size", "a DERIVED PRODUCT of per_device_train_batch_size and gradient_accumulation_steps, both of which ARE mandated. Routing it as well would double-specify the batch and could contradict its own factors"),
    ("epochs_fixed", "a POLICY FLAG over `epochs` (the recipe is not a tuning surface), not an independent trainer input"),
    ("library", "an OBSERVATION slot (D105 a). Both fields are null in both contracts and only a validator-GREEN receipt from a real run may fill them (D106 b); it is filled FROM the environment and is never routed INTO the call"),
    ("n_runs", "run-count policy, executed by the OPERATOR across sessions. A trainer has no parameter for how many times it will be invoked"),
    ("n_runs_rule", "prose stating which run IS the arm (D103). Not a value"),
    ("objective", "names WHICH trainer/config class the kernel resolves (TRAINER_ATTR / CONFIG_ATTR). It SELECTS the API rather than parameterising it, so it is consumed before any slot is routed"),
    ("reference_model", "a CONSTRUCTION rule realised as ref_model=None plus peft_config. It is routed as a TRAINER kwarg by REFERENCE_NAMES and asserted there; it is not a config slot"),
)

_SLOT_LEAF = {
    "batch": "per_device_train_batch_size",
    "beta": "beta",
    "epochs": "epochs",
    "fp16": "precision",
    "grad_accum": "gradient_accumulation_steps",
    "grad_checkpointing": "gradient_checkpointing",
    "learning_rate": "learning_rate",
    "loss_type": "loss",
    "lr_schedule": "lr_scheduler_type",
    "max_length": "max_length",
    "max_prompt_length": "max_prompt_length",
    "seed": "seed",
    "warmup": "warmup_ratio",
}


def _mandated_leaves(contract):
    """The mandated `training` leaves DERIVED from the contract handed in (D118): every leaf directly
    under `training`, minus the excluded names. EXACT set difference -- no alias table, no prefix or
    fuzzy matching, no drop-on-miss. A contract that drops a slot from its BYTES (contract 02 moved
    max_prompt_length dataset-side) drops it from the mandated set with NO code change."""
    training = contract["training"]
    excluded = {name for name, _reason in _MANDATED_EXCLUSIONS}
    return sorted(set(training) - excluded)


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
                           "ref_model": "ref_model", "peft_config": "peft_config"}


def resolve_dpo_env() -> dict:
    """OBSERVE the run environment. Reads only — it never constructs a trainer, a config or a model.

    This is the whole product of the PROBE session: the library and its version, the two `__init__`
    parameter sets that `build_call` routes onto, the stack versions around them, and what the
    accelerator actually is."""
    import inspect
    from importlib.metadata import PackageNotFoundError, version

    import torch

    def _v(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    failures = {}
    module = lib_name = None
    for name in DPO_LIB_CANDIDATES:
        try:
            module = importlib.import_module(name)
        except Exception as e:                                    # noqa: BLE001 — reported verbatim
            failures[name] = f"{type(e).__name__}: {e}"
            continue
        lib_name = name
        break
    if module is None:
        raise SystemExit(
            f"NO DPO LIBRARY IMPORTABLE from {list(DPO_LIB_CANDIDATES)}: {failures}. The contract's "
            "library field is filled FROM THIS ENVIRONMENT (D105 a) and there is nothing to fill it "
            "with. Nothing trained.")

    trainer_cls = getattr(module, TRAINER_ATTR, None)
    config_cls = getattr(module, CONFIG_ATTR, None)
    missing = [n for n, c in ((TRAINER_ATTR, trainer_cls), (CONFIG_ATTR, config_cls)) if c is None]
    if missing:
        raise SystemExit(
            f"{lib_name} {_v(lib_name)} does not export {missing} — the DPO API moved further than "
            "a kwarg rename and this kernel cannot resolve a call against it. Nothing trained.")

    def _params(cls):
        return sorted(inspect.signature(cls.__init__).parameters)

    cuda = torch.cuda.is_available()
    return {
        "library": {"name": lib_name, "version": _v(lib_name)},
        "trainer_class": f"{lib_name}.{TRAINER_ATTR}",
        "config_class": f"{lib_name}.{CONFIG_ATTR}",
        "trainer_params": _params(trainer_cls),
        "config_params": _params(config_cls),
        "versions": {p: _v(p) for p in ENV_PACKAGES},
        "cuda_available": cuda,
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda else None,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if cuda else False,
        "import_failures": failures,
    }


def assert_no_leakage(pairs, leg_a_ids) -> int:
    """HARD FAIL, no warning path — this is what makes P1-P4 mean anything (contract disjointness).
    PURE: takes the rows and the ids, names the offenders, returns the count checked."""
    offenders = sorted({p["problem_id"] for p in pairs} & set(leg_a_ids))
    if offenders:
        raise SystemExit(
            f"LEAKAGE — {len(offenders)} training problem id(s) are in LEG_A_SPLITS: "
            f"{offenders[:10]}{' ...' if len(offenders) > 10 else ''}. Preference training would "
            "train on the rows P1-P4 scores and every R3 number downstream would be contaminated. "
            "There is NO warning path (contract void_conditions). Nothing trained.")
    return len(pairs)


# ---- BOOTSTRAP: put the payload on sys.path BEFORE any sft.* import (R3-2f) ------------------
# Called from main(), NOT at module level: importing this kernel must not glob /kaggle/input or
# mutate sys.path (2.2 — the module has to be importable on the host and in the R0 image).
# Duplicated verbatim from kernel_r3_cand.py because, by construction, neither kernel can import the
# other before this has run.


def _list_input_tree(root, maxdepth=3):
    """`root` walked to maxdepth as printable lines, so a 0-match bootstrap diagnoses itself."""
    if not os.path.isdir(root):
        return f"{root} MISSING"
    out = []
    for dp, dns, fns in os.walk(root):
        rel = os.path.relpath(dp, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        out.append(f"{'  ' * depth}{os.path.basename(dp) or dp}/ files={sorted(fns)}")
        dns.sort()
        if depth >= maxdepth:
            dns[:] = []
    return "\n".join(out)


def _bootstrap_payload(input_root="/kaggle/input"):
    if importlib.util.find_spec("sft") is not None:
        return None       # already importable (repo checkout, or bootstrapped) — nothing to do
    cands = (glob.glob(os.path.join(input_root, "datasets", "*", PAYLOAD_SLUG))
             + glob.glob(os.path.join(input_root, PAYLOAD_SLUG)))
    valid, seen = [], set()
    for p in cands:
        rp = os.path.realpath(p)
        if os.path.isfile(os.path.join(p, MANIFEST_NAME)) and rp not in seen:
            seen.add(rp)
            valid.append(p)
    if not valid:
        raise RuntimeError(
            f"[bootstrap] payload root not found for slug={PAYLOAD_SLUG} (no dir with "
            f"{MANIFEST_NAME}). {input_root} to depth 3:\n{_list_input_tree(input_root)}")
    if len(valid) > 1:
        raise RuntimeError(
            f"[bootstrap] >1 distinct payload root for slug={PAYLOAD_SLUG}: {valid} — attach "
            "exactly one current dataset version (sft/kaggle/R3_RUN.md).")
    print(f"[bootstrap] payload root={valid[0]}", flush=True)
    sys.path.insert(0, valid[0])
    return valid[0]


# ---- payload readers ---------------------------------------------------------------------------

def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _sha_text(path) -> str:
    """Universal-newline decoded — the rule both freeze registries pin text artifacts with."""
    return hashlib.sha256(
        pathlib.Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def read_contract(dataset) -> dict:
    """The frozen contract, from the PAYLOAD copy, asserted BY SHA. One flipped byte stops the run
    before it costs anything — an attached dataset version is not evidence of what it holds."""
    path = pathlib.Path(dataset) / CONTRACT_NAME
    if not path.is_file():
        raise SystemExit(
            f"{CONTRACT_NAME} is not in the payload at {dataset} — this kernel executes a frozen "
            "contract and cannot proceed without it. Add it to sft/kaggle/payload.py FILES, "
            "re-freeze the manifest and re-push. Nothing trained.")
    got = _sha_text(path)
    if got != CONTRACT_TEXT_SHA256:
        raise SystemExit(
            f"CONTRACT SHA MISMATCH: payload {CONTRACT_NAME} is {got[:12]}.., expected "
            f"{CONTRACT_TEXT_SHA256[:12]}.. The recipe this session would execute is NOT the one "
            "pre-registered at R3-3o (D103). Nothing trained.")
    return json.loads(path.read_text(encoding="utf-8"))


def read_leg_a_ids(dataset) -> list:
    """The 197 referent ids off the PREDS rows — the same rule scripts/r3_cand_overlap.eval_ids
    uses. Refuses a short read: a partial referent makes an intersection look clean for the wrong
    reason."""
    rows = _read_jsonl(pathlib.Path(dataset) / LEG_A_PREDS_NAME)
    ids = [r["id"] for r in rows if r.get("leg") == LEG_A_LEG]
    if len(ids) != LEG_A_N:
        raise SystemExit(
            f"{LEG_A_PREDS_NAME} holds {len(ids)} leg-{LEG_A_LEG} rows, expected {LEG_A_N}. "
            "Refusing to check disjointness against a partial referent. Nothing trained.")
    return ids


def read_pairs(dataset) -> list:
    """The ADMITTED pair set, asserted at its recorded shape. 183 is an INPUT to training — never an
    accuracy, never an R3 number, never placed beside base@4bit."""
    pairs = _read_jsonl(pathlib.Path(dataset) / PAIRS_NAME)
    n_problems = len({p["problem_id"] for p in pairs})
    if len(pairs) != N_PAIRS or n_problems != N_PROBLEMS:
        raise SystemExit(
            f"PAIR SET SHAPE: {len(pairs)} pairs over {n_problems} problems, expected {N_PAIRS} "
            f"over {N_PROBLEMS}. The payload carries a pair set this contract was not written over. "
            "Nothing trained.")
    return pairs


def _write(path, obj) -> str:
    blob = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    pathlib.Path(path).write_text(blob, encoding="utf-8")
    return blob


# ---- the two paths ------------------------------------------------------------------------------

def main():
    print(MODE_BANNER, flush=True)   # re-stated here; also the FIRST line of the run (module top)
    _bootstrap_payload()
    from sft.kaggle.kernel_r2f import (
        WORKING, _dump_pip_freeze, _hw_check, _pip_install_lock, _preflight,
    )

    DATASET, _pf = _preflight(pinned_manifest_sha=PINNED_MANIFEST_SHA)
    _hw_check()
    _pip_install_lock(DATASET)
    print("[pip] lock install done", flush=True)
    os.makedirs(WORKING, exist_ok=True)
    contract = read_contract(DATASET)
    print(f"[contract] {CONTRACT_NAME} sha256={CONTRACT_TEXT_SHA256[:12]}.. OK "
          f"(unit={contract['unit']}, decision={contract['decision']})", flush=True)

    if PROBE:
        env = resolve_dpo_env()
        try:
            config_kwargs, trainer_names = build_call(
                contract, env["trainer_params"], env["config_params"])
        except ContractUnsatisfiable as e:
            resolved, unsatisfiable = None, {"key": e.key, "message": str(e)}
        else:
            resolved = {"config_kwargs": dict(sorted(config_kwargs.items())),
                        "trainer_kwarg_names": trainer_names}
            unsatisfiable = None
        receipt = {
            "unit": KERNEL_UNIT, "kernel_script": KERNEL_SCRIPT, "path": RUN_PATH,
            "run_id": RUN_ID, "run_started_utc": RUN_STARTED_UTC,
            "kaggle_kernel_slug": KERNEL_SLUG,
            "contract": {"name": CONTRACT_NAME, "text_sha256": CONTRACT_TEXT_SHA256},
            "env": env,
            "resolved_call": resolved,
            "unsatisfiable": unsatisfiable,
            "trained": False,
            "note": ("PROBE — the environment was OBSERVED and NOTHING was trained. The library "
                     "name/version here are what close the contract's empty field, via an ADDENDUM "
                     "spec in a LATER unit (D105 a). This receipt is not a result."),
        }
        blob = _write(f"{WORKING}/{PROBE_RECEIPT_NAME}", receipt)
        print(blob, flush=True)
        _dump_pip_freeze()
        if unsatisfiable is not None:
            raise SystemExit(
                f"PROBE: the installed DPO API cannot satisfy the frozen contract "
                f"({unsatisfiable['key']}). The receipt is written — copy it back; do NOT stage a "
                "training run against this environment.")
        print(f"R3-3p PROBE done: {env['library']['name']} {env['library']['version']} resolved, "
              f"{PROBE_RECEIPT_NAME} written. NOTHING trained, no adapter, no arm, no R3 number.")
        return

    # ---- TRAIN. Nothing below runs when PROBE is true. -----------------------------------------
    import yaml
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training

    from sft.kaggle.kernel_r3 import _load_base, _render, assert_arm_load_config

    lib = importlib.import_module(DPO_LIB_CANDIDATES[0])
    env = resolve_dpo_env()
    config_kwargs, trainer_names = build_call(
        contract, env["trainer_params"], env["config_params"])
    print(f"[call] {env['library']['name']} {env['library']['version']} -> config "
          f"{sorted(config_kwargs)} + trainer {trainer_names}", flush=True)

    pairs = read_pairs(DATASET)
    assert_no_leakage(pairs, read_leg_a_ids(DATASET))
    print(f"[input] {len(pairs)} admitted pairs over {N_PROBLEMS} problems, "
          f"INTERSECT {LEG_A_N} LEG_A ids = 0", flush=True)

    model, tok, load_cfg = _load_base()
    assert_arm_load_config(load_cfg)          # the D39/D56 confound, re-asserted at the model
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=contract["training"]["gradient_checkpointing"])
    model.config.use_cache = False

    adapter = contract["training"]["adapter"]
    targets = yaml.safe_load(
        pathlib.Path(f"{DATASET}/{LORA_YAML_NAME}").read_text(encoding="utf-8")
    )["lora_target_modules"]
    peft_config = LoraConfig(r=adapter["r"], lora_alpha=adapter["alpha"],
                             lora_dropout=adapter["dropout"], bias="none",
                             task_type="CAUSAL_LM", target_modules=list(targets))

    # The SAME renderer the referent's 197 rows were built through (contract arm_eval), so the
    # prompt a pair trains on and the prompt the arm decodes from are one string.
    ds = Dataset.from_list([{"prompt": _render(tok, p["prompt"]),
                             "chosen": p["chosen"], "rejected": p["rejected"]} for p in pairs])

    out_dir = f"{WORKING}/{ADAPTER_DIRNAME}"
    extras = {k: v for k, v in (("output_dir", out_dir), *EXTRA_CONFIG)
              if k in set(env["config_params"])}
    cfg = getattr(lib, CONFIG_ATTR)(**extras, **config_kwargs)
    trainer = getattr(lib, TRAINER_ATTR)(
        model=model, args=cfg, train_dataset=ds,
        **{trainer_names["tokenizer"]: tok,
           trainer_names["ref_model"]: None,
           trainer_names["peft_config"]: peft_config})

    result = trainer.train()
    loss = float(result.training_loss)
    # PRESERVE BEFORE VERIFYING (D79): the adapter is on disk before anything reads the loss.
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)

    receipt = {
        "unit": KERNEL_UNIT, "kernel_script": KERNEL_SCRIPT, "path": RUN_PATH,
        "run_id": RUN_ID, "run_started_utc": RUN_STARTED_UTC,
        "kaggle_kernel_slug": KERNEL_SLUG,
        "contract": {"name": CONTRACT_NAME, "text_sha256": CONTRACT_TEXT_SHA256},
        "env": env,
        "resolved_call": {"config_kwargs": dict(sorted(config_kwargs.items())),
                          "trainer_kwarg_names": trainer_names},
        "inputs": {"pairs": PAIRS_NAME, "n_pairs": len(pairs), "n_problems": N_PROBLEMS,
                   "leg_a_ids_n": LEG_A_N, "intersection_n": 0},
        "load_config": dict(load_cfg),
        "training_loss": loss,
        "loss_finite": bool(math.isfinite(loss)),
        "global_step": int(trainer.state.global_step),
        "adapter_dir": ADAPTER_DIRNAME,
        "trained": True,
        "note": ("TRAIN — adapter only. The arm does not exist yet: generation over LEG_A_SPLITS is "
                 "a LATER unit and reuses sft.kaggle.kernel_r3._render (D105 c). No R3 number here."),
    }
    blob = _write(f"{WORKING}/{TRAIN_RECEIPT_NAME}", receipt)
    print(blob, flush=True)
    _dump_pip_freeze()
    if not math.isfinite(loss):
        raise SystemExit(
            "NON-FINITE LOSS — this run is VOID by the contract's void_conditions and is NOT "
            "repairable in place. The adapter and the receipt are preserved as a record (D79); "
            "re-run under the SAME contract, never patch this into an arm.")
    print(f"R3-3p TRAIN done: loss={loss:.6f} over {trainer.state.global_step} steps, adapter -> "
          f"{ADAPTER_DIRNAME}, receipt -> {TRAIN_RECEIPT_NAME}. NO arm, no grading, no R3 number.")


if __name__ == "__main__":
    main()
