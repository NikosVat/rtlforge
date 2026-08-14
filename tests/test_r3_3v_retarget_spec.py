"""R3-3v — the kernel-retarget PRE-REGISTRATION, exercised on tmp_path stand-ins.

The writer takes every provenance claim through its Ctx, so the refusal branches (D118 absent, a
registry mismatch, a planted equivalence failure, a differing rebuild) are all reachable offline
with stand-in files. The REAL kernel and the REAL contracts are read READ-ONLY, and only where the
point is that the rule holds over them: the equivalence control, the delta, and the address.

Nothing here edits the kernel, opens a contract for writing, or re-runs the rehearsal.
"""
import ast
import hashlib
import importlib.util
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "r3_3v_retarget_spec_write.py"
SPEC = ROOT / "docs" / "specs" / "r3_kernel_retarget_01.json"


def _load():
    spec = importlib.util.spec_from_file_location("r3_3v_retarget_spec_write", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load()
P1_KEY = "docs/specs/r3_kernel_retarget_01.json@R3-3v"


def _P():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sft.eval import r3_p1_protocol as P
    return P


def _c01_kernel(tmp_path):
    """The live kernel with its two address literals reversed to contract 01 -- the state the writer
    pre-registers a move FROM. R3-3w (D118) retargeted the live kernel's ADDRESS to contract 02, so
    the writer's contract-01 precondition is now met only by this copy. The reversal is READ through
    frozen_shas() (never a typed sha), and CONFIG_SLOTS, build_call's signature and every lineno at or
    above the address are untouched, so the writer reproduces the frozen spec over it byte-for-byte."""
    P = _P()
    text = MOD.KERNEL.read_text(encoding="utf-8")
    text = text.replace(MOD.CONTRACT_02.name, MOD.CONTRACT_01.name)
    text = text.replace(P.frozen_shas()[MOD.C02_KEY], P.frozen_shas()[MOD.C01_KEY])
    path = tmp_path / "kernel_c01.py"
    path.write_text(text, encoding="utf-8")
    return path


def _ctx(tmp_path, *, decisions=MOD.DECISION, kernel=None, out=None, break_registry=False,
         c01=None, c02=None):
    """A real-bytes Ctx over COPIES: the writer only ever reads its inputs, and copying keeps the
    committed contracts out of reach of any test that plants a mismatch."""
    dec = tmp_path / "DECISIONS.md"
    dec.write_text(f"2026-01-01 | {decisions} - stand-in\n", encoding="utf-8")
    # the copies keep the REAL filenames: the writer asserts the kernel's CONTRACT_NAME names the
    # contract it is being moved away from, and that guard is part of what is under test
    p01 = tmp_path / MOD.CONTRACT_01.name
    p02 = tmp_path / MOD.CONTRACT_02.name
    p01.write_bytes((c01 or MOD.CONTRACT_01).read_bytes())
    p02.write_bytes((c02 or MOD.CONTRACT_02).read_bytes())
    t01, t02, r02 = MOD._sha_text(p01), MOD._sha_text(p02), MOD._sha_raw(p02)
    return MOD.Ctx(
        contract_01=p01, contract_02=p02, kernel=kernel or _c01_kernel(tmp_path),
        out=out or (tmp_path / "retarget.json"), decisions=dec,
        c01_text_pin="0" * 64 if break_registry else t01, c01_text_accessor=t01,
        c02_text_pin=t02, c02_text_accessor=t02, c02_raw_pin=r02, c02_raw_accessor=r02)


# A stand-in kernel: build_call plus a CONFIG_SLOTS whose reader points at a `training` leaf the
# derivation EXCLUDES, so the equivalence control has something real to fail on.
STANDIN_KERNEL = '''\
CONTRACT_NAME = "contract_01.json"
CONTRACT_TEXT_SHA256 = "{sha}"


def _seed_by_code(contract):
    return contract["training"]["seed"]["policy"]


CONFIG_SLOTS = (
    ("beta", ("beta",), lambda c: c["training"]["{leaf}"]),
)


def build_call(contract, trainer_params, config_params):
    return {{}}, {{}}
'''


def _standin_kernel(tmp_path, leaf):
    path = tmp_path / "kernel_standin.py"
    path.write_text(STANDIN_KERNEL.format(sha="0" * 64, leaf=leaf), encoding="utf-8")
    return path


# ---- the D118 gate ------------------------------------------------------------------------------

def test_writer_refuses_when_d118_is_absent(tmp_path):
    ctx = _ctx(tmp_path, decisions="D117")
    with pytest.raises(SystemExit) as e:
        MOD.build_spec(ctx)
    assert "carries no D118 entry" in str(e.value)
    assert e.value.code == 2
    assert not ctx.out.exists()


def test_registry_mismatch_refuses_and_writes_nothing(tmp_path):
    ctx = _ctx(tmp_path, break_registry=True)
    with pytest.raises(SystemExit) as e:
        MOD.build_spec(ctx)
    assert "DRIFTED from the P1-P4 registry" in str(e.value)
    assert e.value.code == 2
    assert not ctx.out.exists()


# ---- the equivalence control (D118 c) ------------------------------------------------------------

def test_equivalence_control_passes_on_the_real_kernel_and_contract_01(tmp_path):
    spec = MOD.build_spec(_ctx(tmp_path))
    ec = spec["equivalence_control"]
    assert ec["identical"] is True
    assert ec["derived_minus_static"] == [] and ec["static_minus_derived"] == []
    assert ec["located_by"] == "ast"
    # the derived set IS what the static tuple mandates, leaf for leaf
    assert (set(spec["mandated_slots_contract_01"]["names"])
            == set(ec["static_slot_to_leaf"].values()))


def test_equivalence_control_refuses_on_a_planted_mismatch(tmp_path):
    """The stand-in kernel mandates a leaf the exclusion list drops. The rule is NOT adjusted to fit
    the tuple — the writer REFUSES, exits 2 and emits nothing."""
    ctx = _ctx(tmp_path, kernel=_standin_kernel(tmp_path, leaf="objective"))
    with pytest.raises(SystemExit) as e:
        MOD.build_spec(ctx)
    msg = str(e.value)
    assert "EQUIVALENCE CONTROL FAILED" in msg and "objective" in msg
    assert e.value.code == 2
    assert not ctx.out.exists()


def test_static_slots_are_located_by_ast_not_quoted():
    """Every slot resolves to exactly one `training` leaf, including the one whose reader is a NAMED
    function rather than a lambda, and the one that reads a nested block."""
    mapping = MOD.static_mandated_leaves(MOD.KERNEL)
    assert mapping["seed"] == "seed"                 # resolved by following _seed_by_code
    assert mapping["fp16"] == "precision"            # a nested read, resolved to its top leaf
    assert len(set(mapping.values())) == len(mapping)


# ---- the delta and the never-routed budget --------------------------------------------------------

def test_delta_removes_the_prompt_bound_and_adds_nothing(tmp_path):
    spec = MOD.build_spec(_ctx(tmp_path))
    delta = spec["delta_01_to_02"]
    assert "max_prompt_length" in delta["removed"]
    assert delta["added"] == []
    assert (spec["mandated_slots_contract_02"]["size"] + 1
            == spec["mandated_slots_contract_01"]["size"])
    assert set(delta["unchanged"]) == set(spec["mandated_slots_contract_02"]["names"])


def test_a_pair_that_does_not_remove_the_bound_refuses(tmp_path):
    """Written over the wrong contract pair (01 against itself), the spec pre-registers nothing."""
    ctx = _ctx(tmp_path, c02=MOD.CONTRACT_01)
    with pytest.raises(SystemExit) as e:
        MOD.build_spec(ctx)
    assert "is not REMOVED by the derivation" in str(e.value)
    assert e.value.code == 2


def test_dataset_budget_is_never_routed_and_is_in_no_mandated_set(tmp_path):
    spec = MOD.build_spec(_ctx(tmp_path))
    assert "dataset_prompt_budget" in spec["derivation"]["never_routed"]
    for key in ("mandated_slots_contract_01", "mandated_slots_contract_02"):
        assert not any(n.startswith("dataset_prompt_budget") for n in spec[key]["names"])


def test_every_excluded_leaf_carries_a_reason(tmp_path):
    spec = MOD.build_spec(_ctx(tmp_path))
    excluded = spec["derivation"]["excluded"]
    assert excluded and all(e["name"] and len(e["reason"]) > 20 for e in excluded)
    leaves = set(spec["contracts"]["contract_01"]["training_leaf_names"])
    assert {e["name"] for e in excluded} <= leaves
    assert spec["derivation"]["root_key_path"] == "training"


# ---- the address moves by READING (D118 d) --------------------------------------------------------

def test_sha_value_equals_the_registry_accessor_and_is_not_a_literal(tmp_path):
    P = _P()
    addr = MOD.build_spec(_ctx(tmp_path))["contract_address"]
    assert addr["sha_value"] == P.frozen_shas()["docs/specs/r3_train_contract_02.json@R3-3s"]
    assert addr["sha_source"] == "sft/eval/r3_p1_protocol.py::frozen_shas()"
    assert addr["from"] == "r3_train_contract_01.json" and addr["to"] == "r3_train_contract_02.json"
    assert set(addr["constants"]) == {"CONTRACT_NAME", "CONTRACT_TEXT_SHA256"}
    # READ, never re-spelled: the sha appears in no literal anywhere in the writer
    assert addr["sha_value"] not in SCRIPT.read_text(encoding="utf-8")


def test_build_call_signature_is_read_by_introspection(tmp_path):
    sig = MOD.build_spec(_ctx(tmp_path))["build_call_signature"]
    assert sig["changes"] is False
    assert "contract" in sig["current"] and "config_params" in sig["current"]
    assert "inspect.signature" in sig["adaptation"]


# ---- acceptance, flags, forbidden ------------------------------------------------------------------

def test_acceptance_is_the_pair_and_predicts_no_outcome(tmp_path):
    spec = MOD.build_spec(_ctx(tmp_path))
    acc = spec["acceptance"]
    assert acc["rehearsal_script"] == "scripts/r3_3u_sat_rehearse.py"
    assert acc["rehearsal_must_be"] == "byte-unchanged"
    assert acc["new_receipt_path"].endswith("contract_02_satisfiability_rehearsal_02.json")
    assert acc["receipt_01_never_overwritten"] is True
    assert len(acc["conditions"]) == 2
    assert acc["fills_library_fields"] is False
    assert spec["flags"] == {"applies_no_bound": True, "closes_library_fields": False,
                             "counts_nothing": True, "edits_no_code": True,
                             "licenses_gpu_session": False, "observes_no_api": True,
                             "predicts_no_outcome": True}
    assert len(spec["forbidden"]) == 7


# ---- idempotence and the byte discipline -----------------------------------------------------------

def test_write_then_rebuild_then_noop(tmp_path):
    ctx = _ctx(tmp_path)
    assert MOD.emit(ctx.out, MOD.serialise(MOD.build_spec(ctx))) == "WRITTEN"
    first = ctx.out.read_bytes()
    assert MOD.emit(ctx.out, MOD.serialise(MOD.build_spec(ctx))) == "NO-OP"   # rebuild, identical
    assert MOD.emit(ctx.out, MOD.serialise(MOD.build_spec(ctx))) == "NO-OP"   # third run
    assert ctx.out.read_bytes() == first
    assert not list(ctx.out.parent.glob("*.tmp"))       # the rebuild path cleans up after itself


def test_a_differing_rebuild_hard_fails_rather_than_overwriting(tmp_path):
    ctx = _ctx(tmp_path)
    blob = MOD.serialise(MOD.build_spec(ctx))
    MOD.emit(ctx.out, blob)
    with pytest.raises(SystemExit) as e:
        MOD.emit(ctx.out, blob.replace("D118", "D000"))
    assert "exists and DIFFERS" in str(e.value)
    assert e.value.code == 2
    assert ctx.out.read_bytes() == blob.encode("utf-8")    # untouched


def test_serialisation_is_lf_sorted_ascii_with_a_trailing_newline(tmp_path):
    blob = MOD.serialise(MOD.build_spec(_ctx(tmp_path)))
    assert blob.isascii() and blob.endswith("\n") and "\r\n" not in blob
    parsed = json.loads(blob)
    assert list(parsed) == sorted(parsed)


def test_committed_spec_is_exactly_what_the_writer_rebuilds(tmp_path):
    """The real artifact, over the REAL contracts and the real kernel's CONFIG_SLOTS. R3-3w retargeted
    the live kernel's ADDRESS to contract 02, so the writer's contract-01 precondition is met by the
    frozen_shas()-reversed copy; nothing else in the kernel the writer reads (CONFIG_SLOTS, the address
    linenos, build_call's signature) moved, so the rebuild is still byte-identical to the frozen spec."""
    ctx = _ctx(tmp_path, kernel=_c01_kernel(tmp_path))
    assert MOD.serialise(MOD.build_spec(ctx)).encode("utf-8") == SPEC.read_bytes()


# ---- the pins --------------------------------------------------------------------------------------

def test_registry_counts_are_six_and_eleven():
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import r3_cand_protocol as C
    P = _P()
    assert len(P.FROZEN_SHAS) == 6 and len(C.FROZEN_SHAS) == 11
    assert P1_KEY in P.FROZEN_SHAS and P1_KEY in P.FROZEN_RAW_SHAS
    assert P.frozen_drift() == []


def test_crlf_variant_fails_the_raw_pin_while_passing_the_text_pin(tmp_path):
    """THE NEGATIVE CONTROL for the raw pin (and for the .gitattributes line that keeps it green).
    A CRLF checkout is invisible to a text sha and is exactly what the raw sha exists to catch."""
    raw = SPEC.read_bytes()
    crlf = tmp_path / "retarget_crlf.json"
    crlf.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert MOD._sha_text(crlf) == MOD._sha_text(SPEC)          # text pin: blind to it
    assert MOD._sha_raw(crlf) != MOD._sha_raw(SPEC)            # raw pin: catches it
    assert hashlib.sha256(raw).hexdigest() == _P().FROZEN_RAW_SHAS[P1_KEY]


# ---- the standing properties -------------------------------------------------------------------------

def test_toplevel_imports_are_stdlib_only():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    allowed = {"argparse", "ast", "dataclasses", "hashlib", "importlib", "inspect", "json",
               "pathlib", "sys"}
    roots = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= allowed, f"non-stdlib top-level import(s): {sorted(roots - allowed)}"


def test_no_hyperparameter_literal_appears_in_the_writer(tmp_path):
    """Over the writer's PARSE TREE, against BOTH contracts' training leaf values — the same
    function the writer itself calls before it emits anything."""
    contracts = [json.loads(p.read_text(encoding="utf-8"))
                 for p in (MOD.CONTRACT_01, MOD.CONTRACT_02)]
    assert MOD.hyperparameter_literals(SCRIPT, contracts) == []
    # and the check has teeth: a file that DOES spell the bound is caught
    planted = tmp_path / "planted.py"
    planted.write_text("BOUND = 512\nSEQ = 1536\n", encoding="utf-8")
    assert MOD.hyperparameter_literals(planted, contracts) == ["1536", "512"]


def test_the_kernel_and_the_contracts_are_never_opened_for_writing(tmp_path):
    """Exactly TWO write-mode opens in the writer, and both are the emit path (the artifact and its
    rebuild temp). The kernel and both contracts keep their st_mtime_ns across a full build."""
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.count("open(") == 2 and src.count('"w"') == 2
    watched = (MOD.CONTRACT_01, MOD.CONTRACT_02, MOD.KERNEL)
    before = [p.stat().st_mtime_ns for p in watched]
    MOD.build_spec(_ctx(tmp_path))
    assert [p.stat().st_mtime_ns for p in watched] == before
