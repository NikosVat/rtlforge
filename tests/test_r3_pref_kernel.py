"""R3-3p — the PREFERENCE-TRAINING kernel, tested BEFORE it has ever run (D105).

PURE PYTHON. No GPU, no network, no trl, no torch, no subprocess, no bash — bash is unresolvable in
the hermetic R0 image (D62), so the staging contract is asserted by READING
sft/kaggle/build_and_push.sh and applying the rewrite it declares, rather than by invoking it. Zero
new skips.

What these assert is that the kernel CANNOT do the two things that would cost an unrecoverable GPU
session: it cannot train by accident (PROBE is the committed default and only a baked flag changes
that), and it cannot execute a call written from memory (every contract-mandated hyperparameter is
routed onto an OBSERVED parameter name or the call raises before any weight loads).
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import r3_cand_overlap as OV  # noqa: E402
from sft.kaggle import kernel_r3_pref as KP  # noqa: E402
from sft.kaggle import payload as PAYLOAD  # noqa: E402

KERNEL = REPO / "sft/kaggle/kernel_r3_pref.py"
SH = REPO / "sft/kaggle/build_and_push.sh"
CONTRACT = REPO / "docs/specs/r3_train_contract_01.json"
PAIRS = REPO / "sft/runs/r3_pairs/pairs.union_None_pool_growth_01.jsonl"

# The frozen contract's text sha, spelled here as a LITERAL: the payload copy must hash to it, or a
# GPU session would execute a recipe nobody pre-registered. CONTRACT/CONTRACT_TEXT_SHA256 stay on
# contract 01 — the build_call routing tests want a contract that mandates EVERY slot, and the addendum
# suites import both names to assert contract 01 is byte-frozen (D106 a).
CONTRACT_TEXT_SHA256 = "d7b48c46e1da439d59ea52b4c0e77a764546a0b8151adb87058da37ef9dbac38"
# The contract the KERNEL is addressed at: R3-3w (D118) retargeted it from contract 01 to contract 02,
# so the reader tests below follow the kernel's own pointer (KP.CONTRACT_NAME) rather than CONTRACT.
ADDR_CONTRACT = REPO / "docs/specs" / KP.CONTRACT_NAME

# The three payload files the PREF branch of build_and_push.sh must find in the ASSEMBLED payload;
# with the staged kernel itself that is the four files this unit's staging has to carry.
PREF_PAYLOAD_DSTS = ("r3_train_contract_01.json", "pairs.union_None_pool_growth_01.jsonl",
                     "r3_baseline_preds.jsonl")

# Every parameter name the contract's recipe may land on. NONE of these may appear as a literal
# keyword at any call site in the kernel — if one does, the call was written from memory.
FORBIDDEN_LITERAL_KWARGS = frozenset(
    n for _slot, names, _get in KP.CONFIG_SLOTS for n in names) | frozenset(KP.TOKENIZER_CANDIDATES)


@pytest.fixture(scope="module")
def tree() -> ast.Module:
    return ast.parse(KERNEL.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def contract() -> dict:
    return json.loads(CONTRACT.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ (a) the flag and the imports
def test_probe_flag_line_occurs_exactly_once_and_defaults_to_true():
    """The CAND/SEGMENT precedent with the sign flipped: an UNSTAGED kernel cannot train (D105 d).
    Exactly one marker, because 0 makes the staging rewrite a silent no-op and >1 makes the last
    copy silently win — the failure assert_one_marker exists for."""
    lines = [ln for ln in KERNEL.read_text(encoding="utf-8").splitlines()
             if re.match(r"^PROBE = (True|False)\s*# PROBE_FLAG_LINE\s*$", ln)]
    assert len(lines) == 1, f"expected EXACTLY 1 PROBE_FLAG_LINE, found {len(lines)}: {lines}"
    assert lines[0].startswith("PROBE = True"), (
        "the committed default must be PROBE = True — PROBE = False would make the destructive "
        "path the one an unstaged kernel takes (D105 d)")


def _toplevel_imports(tree: ast.Module):
    """Import statements at MODULE level, including inside a top-level `if` (the __main__ guard)."""
    out = []
    for node in tree.body:
        bodies = [[node]]
        if isinstance(node, ast.If):
            bodies = [node.body, node.orelse]
        for body in bodies:
            out += [n for n in body if isinstance(n, (ast.Import, ast.ImportFrom))]
    return out


def test_module_level_imports_are_stdlib_only(tree):
    """torch/transformers/trl/peft/datasets are imported INSIDE functions, so the module imports on
    the host and in the R0 image (neither has them) and the PROBE path returns before anything heavy
    loads. This test is the reason the tests here can import the kernel at all."""
    roots = set()
    for node in _toplevel_imports(tree):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    non_stdlib = sorted(roots - set(sys.stdlib_module_names))
    assert not non_stdlib, f"module-level imports must be stdlib only, found {non_stdlib}"


# ---------------------------------------------------- (b) the construction site carries no memory
def _getattr_call_sites(tree: ast.Module, attr_const: str):
    """Calls of the form `getattr(lib, <attr_const>)(...)` — the trainer/config construction sites.
    `attr_const` is the NAME of the module constant (e.g. "TRAINER_ATTR"), not its value: the source
    never spells "DPOTrainer" at the call site, which is the point."""
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Call)):
            continue
        inner = node.func
        if (isinstance(inner.func, ast.Name) and inner.func.id == "getattr"
                and len(inner.args) == 2 and isinstance(inner.args[1], ast.Name)
                and inner.args[1].id == attr_const):
            out.append(node)
    return out


def test_no_contract_hyperparameter_is_ever_a_literal_keyword(tree):
    """A call written from memory MUST fail this. `tokenizer=` and `processing_class=` are included
    on purpose: that is the kwarg TRL actually moved (~0.12), and hardcoding either is the exact
    mistake the introspection exists to prevent."""
    offenders = sorted({kw.arg for node in ast.walk(tree) if isinstance(node, ast.Call)
                        for kw in node.keywords
                        if kw.arg in FORBIDDEN_LITERAL_KWARGS})
    assert not offenders, (
        f"{offenders} appear as literal keyword arguments in {KERNEL.name}. Every contract "
        "hyperparameter must be routed through build_call onto an OBSERVED parameter name (D105 b).")


def test_the_trainer_is_constructed_from_build_calls_kwargs(tree):
    sites = _getattr_call_sites(tree, "TRAINER_ATTR")
    assert len(sites) == 1, f"expected exactly ONE trainer construction site, found {len(sites)}"
    star = [kw for kw in sites[0].keywords if kw.arg is None]
    assert len(star) == 1, "the trainer must be constructed with exactly one ** mapping"
    keys = star[0].value
    assert isinstance(keys, ast.Dict), "the ** mapping must be built inline from build_call's names"
    named = {ast.unparse(k) for k in keys.keys}
    assert named == {"trainer_names['tokenizer']", "trainer_names['ref_model']",
                     "trainer_names['peft_config']"}, (
        f"the trainer kwargs must be keyed by build_call's resolved names, got {sorted(named)}")


def test_the_config_is_constructed_from_build_calls_kwargs(tree):
    sites = _getattr_call_sites(tree, "CONFIG_ATTR")
    assert len(sites) == 1, f"expected exactly ONE config construction site, found {len(sites)}"
    starred = {ast.unparse(kw.value) for kw in sites[0].keywords if kw.arg is None}
    assert "config_kwargs" in starred, (
        f"the config must be constructed from build_call's config_kwargs, got {sorted(starred)}")


# --------------------------------------------- (c) build_call against REAL classes, via signature
class ModernConfig:
    """The shape a current TRL ships: the DPO hyperparameters live on the CONFIG."""

    def __init__(self, output_dir=None, beta=0.1, loss_type="sigmoid", max_length=None,
                 max_prompt_length=None, num_train_epochs=3.0, learning_rate=5e-5,
                 lr_scheduler_type="linear", warmup_ratio=0.0, per_device_train_batch_size=8,
                 gradient_accumulation_steps=1, gradient_checkpointing=False, fp16=False,
                 seed=42, save_strategy="steps", report_to=None, logging_steps=500):
        pass


class ConfigWithoutPromptLength:
    """max_prompt_length dropped — the kernel must RAISE, never silently train without it."""

    def __init__(self, output_dir=None, beta=0.1, loss_type="sigmoid", max_length=None,
                 num_train_epochs=3.0, learning_rate=5e-5, lr_scheduler_type="linear",
                 warmup_ratio=0.0, per_device_train_batch_size=8, gradient_accumulation_steps=1,
                 gradient_checkpointing=False, fp16=False, seed=42):
        pass


class ModernTrainer:
    def __init__(self, model=None, ref_model=None, args=None, train_dataset=None,
                 processing_class=None, peft_config=None):
        pass


class LegacyTrainer:
    """Pre-0.12: the tokenizer slot is spelled `tokenizer`."""

    def __init__(self, model=None, ref_model=None, args=None, train_dataset=None,
                 tokenizer=None, peft_config=None):
        pass


class TrainerWithoutRefModel:
    def __init__(self, model=None, args=None, train_dataset=None, processing_class=None,
                 peft_config=None):
        pass


def _params(cls):
    """Exercise inspect.signature rather than hand-passing a set — the kernel's own mechanism."""
    return sorted(inspect.signature(cls.__init__).parameters)


def test_build_call_resolves_the_modern_shape(contract):
    cfg, names = KP.build_call(contract, _params(ModernTrainer), _params(ModernConfig))
    assert names == {"tokenizer": "processing_class", "ref_model": "ref_model",
                     "peft_config": "peft_config"}
    t = contract["training"]
    assert cfg == {"beta": t["beta"], "loss_type": t["loss"], "max_length": t["max_length"],
                   "max_prompt_length": t["max_prompt_length"], "num_train_epochs": t["epochs"],
                   "learning_rate": t["learning_rate"],
                   "lr_scheduler_type": t["lr_scheduler_type"],
                   "warmup_ratio": t["warmup_ratio"],
                   "per_device_train_batch_size": t["per_device_train_batch_size"],
                   "gradient_accumulation_steps": t["gradient_accumulation_steps"],
                   "gradient_checkpointing": t["gradient_checkpointing"],
                   "fp16": True, "seed": KP.TRAIN_SEED}


def test_build_call_resolves_the_legacy_tokenizer_slot(contract):
    """First match wins over ('processing_class', 'tokenizer'), so a legacy install resolves without
    either name being written at the call site."""
    _cfg, names = KP.build_call(contract, _params(LegacyTrainer), _params(ModernConfig))
    assert names["tokenizer"] == "tokenizer"


def test_build_call_raises_and_names_the_missing_hyperparameter(contract):
    with pytest.raises(KP.ContractUnsatisfiable) as e:
        KP.build_call(contract, _params(ModernTrainer), _params(ConfigWithoutPromptLength))
    assert e.value.key == "max_prompt_length"
    assert "max_prompt_length" in str(e.value)


def test_build_call_raises_when_the_reference_slot_has_no_home(contract):
    """ref_model=None + peft_config IS the adapter-disabled reference the contract mandates. Without
    ref_model the kernel would have to build a SECOND set of reference weights — a second load
    config waiting to happen (D38/D39/D56) — so it refuses instead."""
    with pytest.raises(KP.ContractUnsatisfiable) as e:
        KP.build_call(contract, _params(TrainerWithoutRefModel), _params(ModernConfig))
    assert e.value.key == "ref_model"
    assert "ref_model" in str(e.value)


def test_build_call_never_routes_to_an_unobserved_name(contract):
    cfg, names = KP.build_call(contract, _params(ModernTrainer), _params(ModernConfig))
    assert set(cfg) <= set(_params(ModernConfig))
    assert set(names.values()) <= set(_params(ModernTrainer))


def test_the_seed_is_by_code_and_a_changed_policy_stops_the_call(contract):
    """D40: a seed passed by hand is a seed that can be re-passed after seeing a loss."""
    assert contract["training"]["seed"]["policy"].startswith("BY CODE")
    hand_passed = json.loads(json.dumps(contract))
    hand_passed["training"]["seed"]["policy"] = "from the command line"
    with pytest.raises(KP.ContractUnsatisfiable) as e:
        KP.build_call(hand_passed, _params(ModernTrainer), _params(ModernConfig))
    assert e.value.key == "seed"


# ---------------------------------------------------------------------------- (d) the leakage gate
@pytest.fixture(scope="module")
def pairs() -> list:
    return [json.loads(ln) for ln in PAIRS.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_the_real_pairs_do_not_touch_leg_a(pairs):
    """The ids are read through r3_cand_overlap.eval_ids — the 197 referent PREDS rows, not a
    re-spelled list. HARD FAIL with no warning path is what makes P1-P4 mean anything."""
    ids = OV.eval_ids()
    assert len(ids) == KP.LEG_A_N
    assert KP.assert_no_leakage(pairs, ids) == KP.N_PAIRS
    assert len({p["problem_id"] for p in pairs}) == KP.N_PROBLEMS
    assert not ({p["problem_id"] for p in pairs} & set(ids))


def test_a_poisoned_pair_set_raises_and_names_the_offender(pairs):
    ids = OV.eval_ids()
    poisoned = pairs + [{"problem_id": sorted(ids)[0]}]
    with pytest.raises(SystemExit) as e:
        KP.assert_no_leakage(poisoned, ids)
    assert sorted(ids)[0] in str(e.value)
    assert "LEAKAGE" in str(e.value)


# --------------------------------------------------------------- (e) the contract reader, by bytes
def test_the_contract_reader_accepts_the_frozen_bytes(tmp_path):
    """The kernel accepts ITS frozen contract (R3-3w points it at contract 02). Decision is read from
    the addressed contract's own bytes, and the pinned sha is compared to the registry accessor."""
    from sft.eval import r3_p1_protocol as P
    shutil.copyfile(ADDR_CONTRACT, tmp_path / KP.CONTRACT_NAME)
    got = KP.read_contract(tmp_path)
    assert got["decision"] == json.loads(ADDR_CONTRACT.read_text(encoding="utf-8"))["decision"]
    assert KP.CONTRACT_TEXT_SHA256 == P.frozen_shas()["docs/specs/r3_train_contract_02.json@R3-3s"]


def test_the_contract_reader_refuses_one_flipped_byte(tmp_path):
    raw = ADDR_CONTRACT.read_text(encoding="utf-8")
    i = raw.index('"beta"')
    flipped = raw[:i + 1] + "B" + raw[i + 2:]      # "beta" -> "Beta": one byte, still valid JSON
    assert flipped != raw and len(flipped) == len(raw)
    (tmp_path / KP.CONTRACT_NAME).write_text(flipped, encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        KP.read_contract(tmp_path)
    assert "CONTRACT SHA MISMATCH" in str(e.value)


def test_the_contract_reader_refuses_an_absent_contract(tmp_path):
    with pytest.raises(SystemExit) as e:
        KP.read_contract(tmp_path)
    assert KP.CONTRACT_NAME in str(e.value)


# ------------------------------------- (f) the staging rehearsal, READ out of build_and_push.sh
def _sh_text() -> str:
    return SH.read_text(encoding="utf-8")


def _declared_rewrite(marker: str):
    """The sed pattern, the sed replacement and the readback literal build_and_push.sh DECLARES for
    `marker`. Read out of the script rather than re-spelled, so a drift in the script goes red here
    instead of silently diverging from what these tests rehearse (D62: bash cannot run in R0)."""
    text = _sh_text()
    sed = re.search(rf'^\s*sed -i -E "s/(?P<pat>[^/]*{marker}[^/]*)/(?P<rep>[^/]*)/" '
                    r'"\$STAGE/\$CODE_FILE"\s*$', text, re.M)
    assert sed, f"build_and_push.sh declares no sed rewrite for {marker}"
    back = re.search(rf'^\s*assert_readback {marker} "(?P<line>[^"]*)"\s*$', text, re.M)
    assert back, f"build_and_push.sh declares no readback for {marker}"
    return sed.group("pat"), sed.group("rep"), back.group("line")


def _stage(tmp_dir: Path, probe: bool) -> Path:
    """Apply the DECLARED rewrite to a staged copy, exactly as the script does: LF-normalize first,
    assert the marker appears EXACTLY once, rewrite, then read back."""
    staged = tmp_dir / KERNEL.name
    staged.write_bytes(KERNEL.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
    text = staged.read_text(encoding="utf-8")
    assert len(re.findall(r"# PROBE_FLAG_LINE[ \t]*$", text, re.M)) == 1

    pat, rep, back = _declared_rewrite("PROBE_FLAG_LINE")
    flag = "True" if probe else "False"
    rewritten = re.sub(pat, rep.replace("${PROBEFLAG}", flag), text, flags=re.M)
    staged.write_text(rewritten, encoding="utf-8")
    assert back.replace("${PROBEFLAG}", flag) in staged.read_text(encoding="utf-8").splitlines()
    return staged


def _assemble(tmp_dir: Path) -> Path:
    """The three payload files the PREF push must carry, assembled from payload.FILES' src->dst
    map — the same declaration build_and_push.sh's presence check points at."""
    out = tmp_dir / "payload"
    out.mkdir()
    dsts = {dst: src for src, dst in PAYLOAD.FILES}
    for dst in PREF_PAYLOAD_DSTS:
        shutil.copyfile(REPO / dsts[dst], out / dst)
    return out


def test_probe_and_train_stage_into_two_dirs_and_read_back(tmp_path):
    """TWO temp dirs, never one shared stage — every assertion below is on the STAGED bytes."""
    probe_dir, train_dir = tmp_path / "stage_probe", tmp_path / "stage_train"
    probe_dir.mkdir()
    train_dir.mkdir()

    probe = _stage(probe_dir, probe=True).read_text(encoding="utf-8")
    train = _stage(train_dir, probe=False).read_text(encoding="utf-8")
    assert "PROBE = True   # PROBE_FLAG_LINE" in probe.splitlines()
    assert "PROBE = False   # PROBE_FLAG_LINE" in train.splitlines()
    # The rewrite touched EXACTLY the flag line and nothing else.
    diff = [(a, b) for a, b in zip(probe.splitlines(), train.splitlines()) if a != b]
    assert len(diff) == 1 and diff[0][0].startswith("PROBE = ")


def test_the_staged_payload_carries_all_four_files_and_the_frozen_contract(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    staged_kernel = _stage(stage, probe=True)
    out = _assemble(tmp_path)

    assert staged_kernel.is_file()                                   # 1. the kernel
    for dst in PREF_PAYLOAD_DSTS:                                    # 2-4. contract, pairs, LEG_A
        assert (out / dst).is_file(), f"{dst} missing from the assembled payload"

    got = hashlib.sha256(
        (out / "r3_train_contract_01.json").read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    assert got == CONTRACT_TEXT_SHA256, "the payload's contract is not the frozen one"


def test_build_and_push_asserts_the_pref_payload_presence_and_never_overwrites_a_stage():
    """The staging CONTRACT, read out of the script — the SEGMENT precedent applied to three files."""
    text = _sh_text()
    for dst in PREF_PAYLOAD_DSTS:
        assert dst in text, f"build_and_push.sh does not check the payload for {dst}"
    assert 'PREF="${PREF:-0}"' in text
    assert 'PROBE="${PROBE:-1}"' in text, "PROBE must default to the SAFE side in the staging path"
    assert "refusing to overwrite a staged" in text
    assert text.count("assert_one_marker PROBE_FLAG_LINE") == 1


def test_the_pref_payload_files_are_declared_in_payload_files():
    """A dst the script checks for but payload.py never ships would fail on the GPU, not here."""
    dsts = {dst for _src, dst in PAYLOAD.FILES}
    assert set(PREF_PAYLOAD_DSTS) <= dsts


def test_the_pinned_candidate_registry_is_untouched():
    """R3-3p writes a NEW kernel and re-pins NOTHING. The eleven stay eleven, at their bytes."""
    import r3_cand_protocol as C

    assert C.frozen_drift() == []
    assert len(C.FROZEN_SHAS) == 11


# ------------------------------ the host-side validator: it refuses without D105 and invents nothing
import r3_pref_probe as PP  # noqa: E402


def _receipt(trainer_cls=ModernTrainer, config_cls=ModernConfig, **over) -> dict:
    """A PROBE receipt in the shape the kernel writes, over REAL signatures. Synthetic values only —
    no real session has run, and nothing here is evidence of one."""
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    cfg, names = KP.build_call(contract, _params(trainer_cls), _params(config_cls))
    rec = {
        "path": "probe", "trained": False,
        "contract": {"name": KP.CONTRACT_NAME, "text_sha256": CONTRACT_TEXT_SHA256},
        "env": {"library": {"name": "trl", "version": "0.0.0-synthetic"},
                "trainer_class": "trl.DPOTrainer", "config_class": "trl.DPOConfig",
                "trainer_params": _params(trainer_cls), "config_params": _params(config_cls),
                "versions": {"torch": "0.0.0"}, "cuda_device_name": "synthetic",
                "bf16_supported": False},
        "resolved_call": {"config_kwargs": dict(sorted(cfg.items())), "trainer_kwarg_names": names},
        "unsatisfiable": None,
    }
    rec.update(over)
    return rec


def test_the_probe_validator_refuses_without_d105(tmp_path):
    """STEP 1's refusal: a rule that can be applied and THEN written down is not a rule."""
    stripped = tmp_path / "DECISIONS.md"
    stripped.write_text("2026-01-01 | D1 - something else | why | rejected\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        PP.require_d105(stripped)
    assert "D105" in str(e.value)
    assert PP.require_d105() == "D105", "D105 must already be on disk in this repo"


def test_the_probe_validator_accepts_a_well_formed_receipt(contract):
    rep = PP.validate(_receipt(), contract, CONTRACT_TEXT_SHA256)
    assert rep["library"]["name"] == "trl"
    assert rep["resolved_trainer_kwarg_names"]["tokenizer"] == "processing_class"
    assert rep["bf16_note"] is None


def test_the_probe_validator_accepts_the_legacy_shape(contract):
    rep = PP.validate(_receipt(trainer_cls=LegacyTrainer), contract, CONTRACT_TEXT_SHA256)
    assert rep["resolved_trainer_kwarg_names"]["tokenizer"] == "tokenizer"


@pytest.mark.parametrize("over, expect", [
    ({"trained": True}, "NOT A PROBE RECEIPT"),
    ({"path": "pref_train"}, "NOT A PROBE RECEIPT"),
    ({"contract": {"text_sha256": "0" * 64}}, "CONTRACT SHA MISMATCH"),
    ({"unsatisfiable": {"key": "beta", "message": "gone"}}, "THE PROBE ALREADY REFUSED"),
])
def test_the_probe_validator_refuses(contract, over, expect):
    with pytest.raises(SystemExit) as e:
        PP.validate(_receipt(**over), contract, CONTRACT_TEXT_SHA256)
    assert expect in str(e.value)


def test_the_probe_validator_refuses_an_unobserved_library(contract):
    rec = _receipt()
    rec["env"]["library"] = {"name": None, "version": None}
    with pytest.raises(SystemExit) as e:
        PP.validate(rec, contract, CONTRACT_TEXT_SHA256)
    assert "LIBRARY UNOBSERVED" in str(e.value)


def test_the_probe_validator_catches_a_resolution_divergence(contract):
    """The session's answer and this repo's answer over the SAME observed names must agree, or the
    staged kernel and the committed kernel are not the same routing logic."""
    rec = _receipt()
    rec["resolved_call"]["trainer_kwarg_names"]["tokenizer"] = "tokenizer"
    with pytest.raises(SystemExit) as e:
        PP.validate(rec, contract, CONTRACT_TEXT_SHA256)
    assert "RESOLUTION DIVERGENCE" in str(e.value)


def test_the_probe_validator_cannot_invent_a_missing_parameter_set(contract):
    rec = _receipt()
    rec["env"]["config_params"] = []
    with pytest.raises(SystemExit) as e:
        PP.validate(rec, contract, CONTRACT_TEXT_SHA256)
    assert "NO OBSERVED PARAMETER SETS" in str(e.value)


def test_a_bf16_capable_accelerator_is_a_disclosure_not_a_recipe_change(contract):
    """The contract fixes fp16 BECAUSE the card is Turing. A bf16-capable card does not void the run
    and does not license a different precision — it is recorded (D103: not a tuning surface)."""
    rec = _receipt()
    rec["env"]["bf16_supported"] = True
    rep = PP.validate(rec, contract, CONTRACT_TEXT_SHA256)
    assert rep["bf16_note"] and "does NOT change" in rep["bf16_note"]
    assert contract["training"]["precision"]["compute"] == "fp16"
