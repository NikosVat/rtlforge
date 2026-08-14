"""R3-3w — the kernel retarget PERFORMED (D118), exercised over the real kernel/contracts/spec.

Every sha and every contract name is READ through the existing accessors (frozen_shas /
frozen_raw_shas / the registry keys the editor and the R3-3v checker carry); none is spelled here.
The retargeted kernel is imported UNMODIFIED and build_call is run as an ordinary pure function.
"""
import ast
import copy
import importlib.util
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sft.kaggle import kernel_r3_pref as KP  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ED = _load("r3_3w_retarget_kernel", "scripts/r3_3w_retarget_kernel.py")
W = ED.W                                   # the R3-3v checker, reused by the editor
SCRIPT = ROOT / "scripts/r3_3w_retarget_kernel.py"
SPEC = ROOT / "docs/specs/r3_kernel_retarget_01.json"


def _P():
    from sft.eval import r3_p1_protocol as P
    return P


def _spec():
    return json.loads(SPEC.read_text(encoding="utf-8"))


def _c01():
    return json.loads(W.CONTRACT_01.read_text(encoding="utf-8"))


def _c02():
    return json.loads(W.CONTRACT_02.read_text(encoding="utf-8"))


# The candidate parameter names build_call routes onto (a modern DPO shape), plus padding. The
# version WITHOUT max_prompt_length is the frozen-150 shape the real probe observed.
CONFIG = ["beta", "loss_type", "max_length", "max_prompt_length", "num_train_epochs",
          "learning_rate", "lr_scheduler_type", "warmup_ratio", "per_device_train_batch_size",
          "gradient_accumulation_steps", "gradient_checkpointing", "fp16", "seed",
          "output_dir", "report_to"]
CONFIG_NO_MPL = [n for n in CONFIG if n != "max_prompt_length"]
TRAINER = ["model", "args", "train_dataset", "processing_class", "ref_model", "peft_config"]


# ---- (a) the address moves by READING (D118 d), test_owed by the spec -----------------------------

def test_kernel_address_literals_point_at_contract_02_via_the_accessor():
    """ast-locate BOTH kernel literals and compare them to the registry accessor, so a kernel that
    drifts away from the registry fails on the host and not inside a GPU session (spec test_owed)."""
    P = _P()
    addr, _has_excl = ED._address_and_flags(
        ast.parse(pathlib.Path(KP.__file__).read_text(encoding="utf-8")))
    assert addr["CONTRACT_NAME"][0] == ED._name_from_key(ED.C02_KEY)
    assert addr["CONTRACT_TEXT_SHA256"][0] == P.frozen_shas()[ED.C02_KEY]
    # and the kernel's own module constants agree with what ast located
    assert KP.CONTRACT_NAME == ED._name_from_key(ED.C02_KEY)
    assert KP.CONTRACT_TEXT_SHA256 == P.frozen_shas()[ED.C02_KEY]


# ---- (b) the exclusion list matches the spec, names AND reasons -----------------------------------

def test_kernel_exclusions_equal_the_spec_exclusions_both_directions():
    spec_excl = {e["name"]: e["reason"] for e in _spec()["derivation"]["excluded"]}
    kernel_excl = {name: reason for name, reason in KP._MANDATED_EXCLUSIONS}
    assert kernel_excl == spec_excl                    # == is both directions at once
    assert len(kernel_excl) == 11


# ---- (c) the equivalence control, RE-RUN post-edit against the spec's recorded set shas -----------

def test_derivation_matches_the_spec_mandated_sets_by_their_recorded_shas():
    """The derivation over contract 01 reproduces the spec's 13-set and over contract 02 its 12-set,
    compared against the SET SHAS READ OUT OF THE SPEC (never a retyped tuple). Delta removed exactly
    max_prompt_length; nothing added."""
    spec = _spec()
    d01, d02 = KP._mandated_leaves(_c01()), KP._mandated_leaves(_c02())
    assert W.name_list_sha(d01) == spec["mandated_slots_contract_01"]["sha256"]
    assert W.name_list_sha(d02) == spec["mandated_slots_contract_02"]["sha256"]
    assert len(d01) == spec["mandated_slots_contract_01"]["size"] == 13
    assert len(d02) == spec["mandated_slots_contract_02"]["size"] == 12
    assert sorted(set(d01) - set(d02)) == spec["delta_01_to_02"]["removed"]
    assert sorted(set(d02) - set(d01)) == spec["delta_01_to_02"]["added"] == []


# ---- (d) teeth: no fuzzy match, no drop-on-miss, no silent routing --------------------------------

def test_a_near_miss_leaf_does_not_satisfy_the_real_slot():
    """A planted `max_prompt_len` is a mandated leaf no slot reads — it REFUSES naming itself, and is
    never routed onto the real `max_prompt_length` slot."""
    c = copy.deepcopy(_c01())
    c["training"]["max_prompt_len"] = "<near-miss>"
    with pytest.raises(KP.ContractUnsatisfiable) as e:
        KP.build_call(c, TRAINER, CONFIG)
    assert e.value.key == "max_prompt_len"


def test_a_mandated_leaf_absent_from_the_config_names_refuses_naming_that_slot():
    with pytest.raises(KP.ContractUnsatisfiable) as e:
        KP.build_call(_c01(), TRAINER, [n for n in CONFIG if n != "beta"])
    assert e.value.key == "beta"


def test_an_unknown_accepted_name_is_never_routed_or_dropped():
    cfg, names = KP.build_call(_c01(), TRAINER, CONFIG + ["some_unrelated_param"])
    assert "some_unrelated_param" not in cfg and "some_unrelated_param" not in names.values()
    assert len(cfg) == 13                     # every mandated slot still routed, none dropped


# ---- (e) the dataset-side budget is in NEITHER mandated set and is never routed -------------------

def test_dataset_prompt_budget_is_in_no_mandated_set_and_is_never_routed():
    c02 = _c02()
    assert "dataset_prompt_budget" in c02                       # it IS in the contract, top-level
    for leaves in (KP._mandated_leaves(_c01()), KP._mandated_leaves(c02)):
        assert not any(n.startswith("dataset_prompt_budget") for n in leaves)
    cfg, _names = KP.build_call(c02, TRAINER, CONFIG)
    assert not any("budget" in k for k in cfg)


# ---- (f) the acceptance-equivalent, proven directly (the rehearsal re-run is blocked, see below) --

def test_build_call_resolves_contract_02_and_the_control_refuses_at_the_bound():
    """The acceptance pair the rehearsal would record: over the frozen-150 shape (no max_prompt_length
    name), contract 02 RESOLVES to 12 kwargs and the contract-01 control STILL refuses at
    max_prompt_length."""
    cfg, _names = KP.build_call(_c02(), TRAINER, CONFIG_NO_MPL)
    assert len(cfg) == 12 and "max_prompt_length" not in cfg
    with pytest.raises(KP.ContractUnsatisfiable) as e:
        KP.build_call(_c01(), TRAINER, CONFIG_NO_MPL)
    assert e.value.key == "max_prompt_length"


# ---- (g) idempotence, classification and the refusal branches ------------------------------------

def test_retarget_text_is_a_fixed_point_and_the_kernel_is_post_state():
    P = _P()
    src = ED.KERNEL.read_text(encoding="utf-8")
    assert ED.classify(src, P) == "POST"
    once = ED.retarget_text(src, P)
    assert once == src                        # already applied -> no change
    assert ED.retarget_text(once, P) == once  # fixed point


def test_classify_flags_a_partial_state_as_other():
    P = _P()
    partial = ED.KERNEL.read_text(encoding="utf-8").replace(
        ED._name_from_key(ED.C02_KEY), ED._name_from_key(ED.C01_KEY))  # c01 name, c02 sha, derivation
    assert ED.classify(partial, P) == "OTHER"


def test_apply_is_a_noop_now_and_touches_no_guard_file():
    """The idempotent re-run: the kernel is already POST, so apply writes nothing and every guard file
    keeps its bytes AND its st_mtime_ns."""
    guards = [ROOT / "scripts/r3_3u_sat_rehearse.py",
              ROOT / "docs/evidence/r3/contract_02_satisfiability_rehearsal_01.json",
              W.CONTRACT_01, W.CONTRACT_02, SPEC]
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in guards}
    assert ED.apply() == "NO-OP"
    for p, (b, m) in before.items():
        assert p.read_bytes() == b and p.stat().st_mtime_ns == m


def test_require_spec_refuses_when_the_spec_is_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(ED, "SPEC", tmp_path / "absent.json")
    with pytest.raises(SystemExit) as e:
        ED.require_spec(_P())
    assert e.value.code == 2


# ---- (h) the registry, and the two purity guards -------------------------------------------------

def test_registry_counts_hold_and_the_kernel_is_pinned_in_neither():
    import check_state as CS
    import r3_cand_protocol as C
    P = _P()
    assert len(P.FROZEN_SHAS) == 6 and len(C.FROZEN_SHAS) == 11
    assert CS.EXPECTED_P1_PINS == 6 and CS.EXPECTED_CAND_PINS == 11
    assert P.frozen_drift() == [] and C.frozen_drift() == []
    assert not any("kernel_r3_pref" in k for k in P.FROZEN_SHAS)
    assert not any("kernel_r3_pref" in k for k in C.FROZEN_SHAS)


def test_no_contract_sha_is_spelled_in_the_editor_or_this_test():
    P = _P()
    shas = [P.frozen_shas()[ED.C01_KEY], P.frozen_shas()[ED.C02_KEY],
            P.frozen_raw_shas()[ED.C02_KEY]]
    for path in (SCRIPT, pathlib.Path(__file__)):
        text = path.read_text(encoding="utf-8")
        for sha in shas:
            assert sha and sha not in text, f"{sha[:12]}.. is spelled in {path.name}"


def test_no_hyperparameter_literal_appears_in_the_editor():
    contracts = [_c01(), _c02()]
    assert W.hyperparameter_literals(SCRIPT, contracts) == []


def test_editor_toplevel_imports_are_stdlib_only():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    allowed = {"ast", "hashlib", "importlib", "json", "pathlib", "sys"}
    roots = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= allowed, f"non-stdlib top-level import(s): {sorted(roots - allowed)}"
