"""R3-3u — the contract-02 satisfiability rehearsal, exercised entirely on tmp_path stand-ins.

No real probe receipt and no real contract is needed here: the guards take their provenance claims
through the Ctx, so every branch — registry drift, a wrong receipt sha, an absent name-set key, an
UNSATISFIED slot, a RESOLVED route, and a control that fails to refuse — is reachable offline. The
KERNEL is the REAL one in every test: build_call and its validator run UNMODIFIED (D117 b), which is
the whole point of the rehearsal.
"""
import ast
import importlib.util
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "r3_3u_sat_rehearse.py"


def _load():
    spec = importlib.util.spec_from_file_location("r3_3u_sat_rehearse", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load()

# Stand-in parameter names, NOT the frozen 150: the candidate names build_call routes onto, plus
# padding so the set is not trivially the mandated list.
CONFIG_NAMES = ["beta", "loss_type", "max_length", "max_prompt_length", "num_train_epochs",
                "learning_rate", "lr_scheduler_type", "warmup_ratio",
                "per_device_train_batch_size", "gradient_accumulation_steps",
                "gradient_checkpointing", "fp16", "seed", "output_dir", "report_to"]
TRAINER_NAMES = ["model", "args", "train_dataset", "processing_class", "ref_model", "peft_config"]


def _contract(*, seed_policy="BY CODE (D40)"):
    """A stand-in contract shaped like the real ones. The VALUES are placeholders — this suite never
    needs the recipe, only the key structure build_call reads."""
    return {"unit": "STANDIN", "decision": "STANDIN", "training": {
        "beta": "<beta>", "loss": "<loss>", "max_length": "<max_length>",
        "max_prompt_length": "<max_prompt_length>", "epochs": "<epochs>",
        "learning_rate": "<lr>", "lr_scheduler_type": "<sched>", "warmup_ratio": "<warmup>",
        "per_device_train_batch_size": "<batch>", "gradient_accumulation_steps": "<accum>",
        "gradient_checkpointing": "<ckpt>", "precision": {"compute": "<compute>"},
        "seed": {"policy": seed_policy}}}


def _write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def _ctx(tmp_path, *, c02, c01, expected_slot, config_names=None,
         name_set_keys=("config_params", "trainer_params"), receipt_sha_prefix=None,
         break_registry=False):
    p02 = _write(tmp_path / "contract_02.json", c02)
    p01 = _write(tmp_path / "contract_01.json", c01)
    env = {}
    if "config_params" in name_set_keys:
        env["config_params"] = sorted(CONFIG_NAMES if config_names is None else config_names)
    if "trainer_params" in name_set_keys:
        env["trainer_params"] = sorted(TRAINER_NAMES)
    receipt = _write(tmp_path / "probe_receipt.json",
                     {"env": env, "unsatisfiable": {"key": expected_slot}})
    text, raw = MOD._sha_text(p02), MOD._sha_raw(p02)
    return MOD.Ctx(
        contract_01=p01, contract_02=p02, receipt=receipt, kernel=MOD.KERNEL,
        out=tmp_path / "rehearsal.json",
        pin_text="0" * 64 if break_registry else text, accessor_text=text,
        pin_raw=raw, accessor_raw=raw,
        receipt_sha_prefix=receipt_sha_prefix or MOD._sha_raw(receipt)[:14])


# ---- guard refusals: write NOTHING, exit 2 -----------------------------------------------------

def test_registry_mismatch_refuses_and_writes_nothing(tmp_path):
    ctx = _ctx(tmp_path, c02=_contract(), c01=_contract(seed_policy="BY HAND"),
               expected_slot="seed", break_registry=True)
    with pytest.raises(SystemExit) as e:
        MOD.rehearse(ctx)
    assert "DRIFTED from the P1-P4 registry" in str(e.value)
    assert e.value.code == 2
    assert not ctx.out.exists()


def test_receipt_sha_prefix_mismatch_refuses(tmp_path):
    ctx = _ctx(tmp_path, c02=_contract(), c01=_contract(seed_policy="BY HAND"),
               expected_slot="seed", receipt_sha_prefix="deadbeefdeadbe")
    with pytest.raises(SystemExit) as e:
        MOD.rehearse(ctx)
    assert "does not carry the frozen prefix" in str(e.value)
    assert e.value.code == 2
    assert not ctx.out.exists()


def test_missing_name_set_key_refuses(tmp_path):
    ctx = _ctx(tmp_path, c02=_contract(), c01=_contract(seed_policy="BY HAND"),
               expected_slot="seed", name_set_keys=("trainer_params",))
    with pytest.raises(SystemExit) as e:
        MOD.rehearse(ctx)
    assert "env.config_params" in str(e.value)
    assert e.value.code == 2
    assert not ctx.out.exists()


def test_control_that_does_not_refuse_writes_nothing(tmp_path):
    """Both contracts resolve, so the positive control is silent — the HARNESS is wrong (D117 d)."""
    ctx = _ctx(tmp_path, c02=_contract(), c01=_contract(), expected_slot="seed")
    with pytest.raises(SystemExit) as e:
        MOD.rehearse(ctx)
    assert "POSITIVE CONTROL did not reproduce" in str(e.value)
    assert e.value.code == 2
    assert not ctx.out.exists()


# ---- the two results ---------------------------------------------------------------------------

def test_missing_mandated_name_is_unsatisfied_naming_exactly_that_slot(tmp_path):
    names = [n for n in CONFIG_NAMES if n != "warmup_ratio"]
    ctx = _ctx(tmp_path, c02=_contract(), c01=_contract(), config_names=names,
               expected_slot="warmup")
    code, out = MOD.rehearse(ctx)
    assert code == 2
    assert out["result"] == "UNSATISFIED"
    assert out["unresolved"] == ["warmup"]      # the SLOT, exactly one, named
    assert out["routed"] == {}
    assert out["control"] == {"expected_slot": "warmup", "refused": True, "slot": "warmup"}
    assert MOD.write_receipt(ctx.out, out) is True and ctx.out.is_file()


def test_complete_name_set_resolves(tmp_path):
    ctx = _ctx(tmp_path, c02=_contract(), c01=_contract(seed_policy="BY HAND"),
               expected_slot="seed")
    code, out = MOD.rehearse(ctx)
    assert code == 0
    assert out["result"] == "RESOLVED"
    assert out["unresolved"] == []
    assert out["routed"]["max_prompt_length"] == "max_prompt_length"
    assert out["routed"]["tokenizer"] == "processing_class"   # the name that MOVED at ~TRL 0.12
    assert out["name_set_size"] == len(set(CONFIG_NAMES) | set(TRAINER_NAMES))
    assert (out["counts_nothing"] and out["applies_no_bound"] and out["pins_nothing"]
            and out["observes_no_api"] and out["library_fields_closed"] is False)


def test_receipt_is_idempotent(tmp_path):
    ctx = _ctx(tmp_path, c02=_contract(), c01=_contract(seed_policy="BY HAND"),
               expected_slot="seed")
    _code, out = MOD.rehearse(ctx)
    assert MOD.write_receipt(ctx.out, out) is True
    first = ctx.out.read_bytes()
    _code, out2 = MOD.rehearse(ctx)
    assert MOD.write_receipt(ctx.out, out2) is False          # NO-OP, not a rewrite
    assert ctx.out.read_bytes() == first
    assert first.endswith(b"\n") and b"\r\n" not in first


def test_contract_mtimes_are_unchanged_by_a_run(tmp_path):
    ctx = _ctx(tmp_path, c02=_contract(), c01=_contract(seed_policy="BY HAND"),
               expected_slot="seed")
    before = [p.stat().st_mtime_ns for p in (ctx.contract_01, ctx.contract_02)]
    MOD.rehearse(ctx)
    assert [p.stat().st_mtime_ns for p in (ctx.contract_01, ctx.contract_02)] == before


# ---- the standing properties ---------------------------------------------------------------------

def test_toplevel_imports_are_stdlib_only():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    allowed = {"ast", "dataclasses", "hashlib", "importlib", "inspect", "json", "pathlib", "sys"}
    roots = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= allowed, f"non-stdlib top-level import(s): {sorted(roots - allowed)}"


def test_importing_the_kernel_pulls_no_trl_or_torch():
    """D105's stdlib-only-at-module-level property is a GUARD, so prove it still holds."""
    before = set(sys.modules)
    kernel = MOD._k()
    assert callable(kernel.build_call)
    added = {m.split(".")[0] for m in set(sys.modules) - before}
    assert not added & {"trl", "torch", "transformers", "peft", "datasets"}, sorted(added)


def test_no_hyperparameter_literal_appears_in_the_script():
    """Every value build_call routes must come out of the contract bytes. Compared over the script's
    PARSE TREE rather than by substring, so an exit code or a slice index cannot false-fire.
    0/1/2 are excluded: they are shared with ordinary control flow and carry no recipe information."""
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
    for name in ("r3_train_contract_01.json", "r3_train_contract_02.json"):
        contract = json.loads((ROOT / "docs" / "specs" / name).read_text(encoding="utf-8"))
        banned |= {v for v in leaves(contract["training"])
                   if not (isinstance(v, (int, float)) and abs(v) in (0, 1, 2))}
    assert {512, 1536} <= banned, "the bound and the sequence length must be under test"

    found = [node.value for node in ast.walk(ast.parse(SCRIPT.read_text(encoding="utf-8")))
             if isinstance(node, ast.Constant) and type(node.value) is not bool
             and node.value in banned]
    assert not found, f"hyperparameter literal(s) spelled in the script: {found}"
