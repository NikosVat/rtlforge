"""R3-3s — contract 02: the bound moved DATASET-SIDE under a NEW name, and the delta is PROVED (D109).

PURE PYTHON. No GPU, no network, no tokenizer, no trl, no transformers, no torch, no subprocess.

What this file has to hold down is not that contract 02 exists — it is that contract 02 is contract
01 PLUS EXACTLY ONE MECHANISM CHANGE. A second pre-registration is the perfect hiding place for an
unrelated edit: a nudged learning rate, a relaxed threshold, a re-rolled seed all arrive looking like
"the R-III contract" and no sha can separate them afterwards. So the delta is computed leaf by leaf
and compared against a literal, every leaf outside it is asserted byte-equal, and contract 01 is
proved untouched BY RUNNING THE WRITER AND WATCHING ITS mtime rather than by pinning a literal (a
literal would go red on a fresh clone — the R3-2u/2y/3a/3i hazard wearing a timestamp).

AND NOTHING IS MEASURED. The 183 admitted pairs are not read here or by the writer — asserted
over the writer's PARSE TREE (a grep cannot tell a reference from a prohibition written in prose)
and by the pair artifact's unchanged sha.
"""
from __future__ import annotations

import ast
import fnmatch
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import r3_train_contract_02_write as W  # noqa: E402

from tests.test_eol_pins import _lf_patterns  # noqa: E402

CONTRACT_01 = REPO / "docs/specs/r3_train_contract_01.json"
CONTRACT_02 = REPO / "docs/specs/r3_train_contract_02.json"
CONTRACT_01_TEXT_SHA = "d7b48c46e1da439d59ea52b4c0e77a764546a0b8151adb87058da37ef9dbac38"
CONTRACT_02_SHA = "b40db0a1f5692e5ab9c153260ab3839aa8a3495601f7d0193169a9cb3237c78e"
REGISTRY_KEY = "docs/specs/r3_train_contract_02.json@R3-3s"

PAIRS = REPO / "sft/runs/r3_pairs/pairs.union_None_pool_growth_01.jsonl"
PAIRS_SHA = "6fb32f3720e60274758f24b352f0000c5e1b2820f2e344c18fe5311e5e13294c"

GITATTRIBUTES_NEW_LINE = "docs/specs/r3_train_contract_02.json text eol=lf"

# THE PRE-REGISTERED DELTA, as a literal. Everything else must be byte-equal.
#
# ONE DEPARTURE FROM THE UNIT SPEC, DISCLOSED IN RESULTS: `unit` is a changed leaf. The spec
# enumerated the delta as the removed slot, the new dataset-side budget, `derived_from`, `remedy` and
# `decision`. Carrying `unit: "R3-3o"` into bytes frozen by R3-3s would put a FALSE PROVENANCE CLAIM
# inside a pre-registration, which is a worse defect than an extra changed leaf — so it moves, and it
# moves HERE, in the literal, where it is visible rather than incidental.
TOP_ADDED = ["dataset_prompt_budget", "derived_from", "remedy"]
TOP_REMOVED: list = []
LEAVES_REMOVED = ["training.max_prompt_length"]
LEAVES_CHANGED = ["decision", "unit"]

# Anything that would make this a recipe change rather than a mechanism change.
RECIPE_SENTINELS = (
    "beta", "learning_rate", "epochs", "effective_batch_size", "gradient_accumulation_steps",
    "per_device_train_batch_size", "warmup_ratio", "lr_scheduler_type", "loss", "objective",
    "n_runs", "max_length", "seed", "precision", "adapter", "reference_model",
)


def _writer_identifiers() -> set:
    """Every NAME the writer's code actually uses — imports, variables, attributes — read by `ast`,
    NOT by grep. A grep over the source cannot tell a reference from a mention, and this writer's
    prose deliberately NAMES the pair set and the yield constants in order to forbid them (D109 e/g).
    The claim being tested is about REACHING them, so it has to be made over the parse tree."""
    tree = ast.parse(Path(W.__file__).read_text(encoding="utf-8"))
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.alias):
            out.update(x for x in (n.name, n.asname) if x)
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module)
    return out


def _c01() -> dict:
    return json.loads(CONTRACT_01.read_text(encoding="utf-8"))


def _c02() -> dict:
    return json.loads(CONTRACT_02.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ the bytes are what was pinned
def test_the_artifact_is_byte_pinned_lf_only_and_rebuilds_exactly():
    raw = CONTRACT_02.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == CONTRACT_02_SHA
    assert b"\r\n" not in raw, "CRLF in a byte-pinned pre-registration is the D97 hazard"
    c01, sha = W.read_contract_01()
    assert raw == W.serialise(W.derive(c01, sha)).encode("utf-8"), (
        "the committed bytes are not what the writer derives — the writer is no longer the record")
    # TEXT sha and RAW sha are the same string only because the file is pure-LF ASCII. Asserted so a
    # future non-ASCII edit cannot silently make the two registry pins disagree.
    assert hashlib.sha256(
        CONTRACT_02.read_text(encoding="utf-8").encode("utf-8")).hexdigest() == CONTRACT_02_SHA


# --------------------------------------------------------------------- the delta is PROVED (STEP 4)
def test_the_delta_is_exactly_the_pre_registered_one():
    d = W.delta(_c01(), _c02())
    assert d["top_added"] == TOP_ADDED
    assert d["top_removed"] == TOP_REMOVED
    assert d["leaves_removed"] == LEAVES_REMOVED
    assert d["leaves_changed"] == LEAVES_CHANGED
    assert all(k.startswith("dataset_prompt_budget.") or k in {"derived_from", "remedy"}
               for k in d["leaves_added"]), d["leaves_added"]


def test_every_leaf_outside_the_delta_is_byte_equal():
    """The load-bearing one. Leaf-by-leaf equality, so a nudged value ANYWHERE outside the delta
    fails right here rather than surviving as 'the R-III contract'."""
    a, b = W.flatten(_c01()), W.flatten(_c02())
    for key in set(a) & set(b):
        if key in LEAVES_CHANGED:
            continue
        assert a[key] == b[key], f"{key} moved: {a[key]!r} -> {b[key]!r}"


def test_no_threshold_hyperparameter_or_seed_moved():
    """`recipe_changed` semantics, asserted rather than declared: every recipe leaf under `training`
    that survives the move is byte-equal, and the P1-P4 thresholds are untouched."""
    c01, c02 = _c01(), _c02()
    for key in RECIPE_SENTINELS:
        assert c01["training"].get(key) == c02["training"].get(key), key
    assert c02["training"].keys() == c01["training"].keys() - {"max_prompt_length"}
    assert c02["derived"]["verdict"]["thresholds"] == c01["derived"]["verdict"]["thresholds"] == {
        "P1_ALPHA": 0.05, "P2_MAX_BASE_BREAKS": 2, "P3_MAX_HELD_DROP": 1, "P4_MEMO_FLAG_DELTA": 0.2}
    assert c02[W.NEW_SECTION]["recipe_changed"] is False


def test_the_bound_is_transplanted_unchanged_under_a_new_name():
    c01, c02 = _c01(), _c02()
    bound = c01["training"]["max_prompt_length"]
    assert isinstance(bound, int) and not isinstance(bound, bool)
    budget = c02[W.NEW_SECTION]
    assert budget[W.NEW_KEY] == bound, "the VALUE is transplanted, never re-chosen (D109 b)"
    assert budget["transplanted_from"] == {
        "contract": "docs/specs/r3_train_contract_01.json",
        "key": "training.max_prompt_length",
        "text_sha256": CONTRACT_01_TEXT_SHA,
        "value_rechosen": False,
        "value_tuned": False,
    }
    assert "max_prompt_length" not in c02["training"]
    assert W.NEW_KEY != "max_prompt_length", "D108 (c) forbids reusing the pre-registered name"
    assert c02["derived_from"] == CONTRACT_01_TEXT_SHA
    assert c02["remedy"] == "R-III" and c02["decision"] == "D109"


def test_the_action_is_exclusion_and_truncation_is_forbidden_in_the_bytes():
    b = _c02()[W.NEW_SECTION]
    assert b["side"] == "DATASET"
    assert b["action_on_violation"] == "EXCLUDE"
    assert "strictly greater" in b["comparison"] and "EXCLUDED" in b["comparison"]
    assert "FILTERS" in b["truncation_forbidden"]
    assert "D33 is NOT re-run" in b["truncation_forbidden"]


def test_the_measurement_names_its_tokenizer_and_records_the_two_silences():
    """D109 (d): contract 01 says nothing about the chat template or add_special_tokens, so contract
    02 records NULL plus an open item rather than guessing. A guessed unit produces a count nobody
    can reproduce."""
    c01, b = _c01(), _c02()[W.NEW_SECTION]
    m = b["measured_over"]
    assert m["tokenizer_of"] == c01["training"]["base_model_locked"] == "qwen2.5-coder-7b"
    assert m["chat_template"] is None and m["add_special_tokens"] is None
    assert "chat_template" not in json.dumps(c01), "contract 01 must still be SILENT"
    assert "add_special_tokens" not in json.dumps(c01)
    assert len(b["open_items"]) == 2
    assert any("chat template" in x and "VOIDS the count" in x for x in b["open_items"])
    assert any("add_special_tokens" in x for x in b["open_items"])


def test_post_bound_admission_is_blind_and_is_not_the_yield_gate():
    p = _c02()[W.NEW_SECTION]["post_bound_admission"]
    assert (p["min_retained_pairs"], p["of_pairs"]) == (165, 183)
    assert (p["min_retained_problems"], p["of_problems"]) == (60, 67)
    assert p["fixed_blind"] is True and p["is_the_yield_gate"] is False
    assert "ESCALATE TO THE OPERATOR" in p["below_either"] and "STOPS" in p["below_either"]
    assert "D86/D87" in p["not_the_yield_gate"]
    # D109 (e): the rule's IMPLEMENTATION may not READ the yield constants. The writer names them
    # in prose only, to forbid them — so the claim is made over the parse tree, not over grep.
    ids = _writer_identifiers()
    assert not {"YIELD_MIN_PAIRS", "YIELD_MIN_PROBLEMS"} & ids, ids


def test_nothing_was_measured_over_the_183_pairs():
    """The pair artifact is UNCHANGED, unread and unreachable from this path (D109 g)."""
    assert hashlib.sha256(PAIRS.read_bytes()).hexdigest() == PAIRS_SHA
    b = _c02()[W.NEW_SECTION]
    assert b["measured_here"] is False and "MAY BE NIL" in b["why_unmeasured"]
    ids = _writer_identifiers()
    offenders = sorted(i for i in ids
                       if any(tok in i.lower() for tok in ("pair", "verdict", "yield")))
    assert offenders == [], f"the writer reaches the pair set through {offenders}"


# ------------------------------------------------ contract 01 is untouched, and it is PROVED so
def test_contract_01_is_untouched_and_the_writer_cannot_open_it(tmp_path):
    """Two halves, the R3-3s-a shape. The sha is the durable pin. The mtime is the claim that THIS
    writer never opened it for writing — measured by RUNNING the writer and watching the file, which
    needs no literal and so survives a fresh clone."""
    text_sha = hashlib.sha256(CONTRACT_01.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    assert text_sha == CONTRACT_01_TEXT_SHA, "the frozen contract moved — never edited (D105 a)"

    before = CONTRACT_01.stat().st_mtime_ns
    assert W.main(["--out", str(tmp_path / "probe.json")]) == 0
    assert CONTRACT_01.stat().st_mtime_ns == before, (
        "the writer touched contract 01 — it may only ever write its own --out path")
    assert hashlib.sha256(
        CONTRACT_01.read_text(encoding="utf-8").encode("utf-8")).hexdigest() == CONTRACT_01_TEXT_SHA

    # The writer NAMES contract 01 (it reads it). So the structural claim is about WRITES: exactly
    # one write-mode open, on `out`, and no write_text/write_bytes to route around it.
    code = "\n".join(ln for ln in Path(W.__file__).read_text(encoding="utf-8").splitlines()
                     if not ln.lstrip().startswith("#"))
    assert re.findall(r'open\([^)]*"[wax]', code) == ['open(out, "w'], (
        "exactly one write-mode open, and it is the --out path")
    assert "write_text" not in code and "write_bytes" not in code
    assert re.findall(r'open\(\s*path\s*,\s*"r"', code) == ['open(path, "r"'], (
        "contract 01 is opened read-only, once")


def test_the_writer_refuses_without_d109(tmp_path):
    """NEGATIVE CONTROL on the ordering gate — the same shape require_d105/d106/d108 carry."""
    empty = tmp_path / "DECISIONS.md"
    empty.write_text("2026-01-01 | D1 - nothing\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="carries no D109 entry"):
        W.require_d109(empty)
    assert W.require_d109() == "D109"


def test_the_writer_refuses_when_the_bound_is_not_an_integer():
    """D109 (b): if contract 01 carried no integer under that key there is nothing to transplant, and
    choosing one here would be picking a hyperparameter after a refusal was felt."""
    c01, sha = W.read_contract_01()
    for bad in (None, "512", 512.0, True):
        broken = json.loads(json.dumps(c01))
        broken["training"]["max_prompt_length"] = bad
        with pytest.raises(SystemExit, match="no integer under training.max_prompt_length"):
            W.derive(broken, sha)


def test_idempotency_is_a_no_op_and_a_differing_rebuild_hard_fails(tmp_path, capsys):
    out = tmp_path / "c02.json"
    assert W.main(["--out", str(out)]) == 0
    assert out.read_bytes() == CONTRACT_02.read_bytes()
    assert W.main(["--out", str(out)]) == 0
    assert "NO-OP" in capsys.readouterr().out
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("{}\n")
    with pytest.raises(SystemExit, match="REFUSING TO OVERWRITE"):
        W.main(["--out", str(out)])
    assert out.read_text(encoding="utf-8") == "{}\n", "a refusal must write NOTHING"


# ------------------------------------------------------------- the pin, and what stayed unpinned
def test_contract_02_is_pinned_by_text_and_by_raw_bytes_and_contract_01_did_not_move():
    import r3_cand_protocol as C
    from sft.eval import r3_p1_protocol as P

    assert P.frozen_drift() == [], P.frozen_drift()
    assert len(P.FROZEN_SHAS) == 6, "SIX since R3-3v pinned the kernel retarget spec (D118)"
    assert len(C.FROZEN_SHAS) == 11, "the kernel registry is untouched at ELEVEN"
    assert P.FROZEN_SHAS[REGISTRY_KEY] == CONTRACT_02_SHA
    assert P.FROZEN_RAW_SHAS[REGISTRY_KEY] == CONTRACT_02_SHA
    assert P.FROZEN_PATHS[REGISTRY_KEY] == CONTRACT_02
    assert set(P.FROZEN_RAW_SHAS) <= set(P.FROZEN_PATHS)
    assert P.FROZEN_SHAS["docs/specs/r3_train_contract_01.json@R3-3o"] == CONTRACT_01_TEXT_SHA, (
        "contract 01 was RE-PINNED — R3-3s is an addition beside it, never a supersession")
    assert REGISTRY_KEY not in C.FROZEN_SHAS, "the contract belongs to ONE registry, not both"


def test_the_addendum_is_still_in_neither_registry():
    """A REJECT ratifies nothing. The refusal artifact stays an unpinned record (D109 f)."""
    import r3_cand_protocol as C
    from sft.eval import r3_p1_protocol as P

    blob = json.dumps(P.FROZEN_SHAS) + json.dumps(P.FROZEN_RAW_SHAS) + json.dumps(C.FROZEN_SHAS)
    assert "r3_train_addendum_01.json" not in blob
    assert "upstream_trl_removal_01.json" not in blob
    addendum = json.loads(
        (REPO / "docs/specs/r3_train_addendum_01.json").read_text(encoding="utf-8"))
    assert addendum["satisfied"] is False
    assert addendum["training"] == {"library": {"name": None, "version": None}}


def test_contract_02_library_fields_are_still_null_in_its_bytes():
    """Removing an unsatisfiable slot does not make the API satisfiable — only a validator-GREEN
    receipt may close these, and this project does not have one (D105, D106 b, D109 f)."""
    lib = _c02()["training"]["library"]
    assert lib["name"] is None and lib["version"] is None
    assert lib == _c01()["training"]["library"], "the library subtree is carried across untouched"


def test_the_raw_pin_would_notice_a_crlf_checkout(tmp_path, monkeypatch):
    """NEGATIVE CONTROL. The text pin is CRLF-immune by design, so it CANNOT catch a line-ending
    rewrite; the raw pin is why .gitattributes carries the eol=lf line. Demonstrated, not asserted."""
    from sft.eval import r3_p1_protocol as P

    victim = tmp_path / "r3_train_contract_02.json"
    with open(victim, "wb") as fh:
        fh.write(CONTRACT_02.read_bytes().replace(b"\n", b"\r\n"))
    monkeypatch.setitem(P.FROZEN_PATHS, REGISTRY_KEY, victim)
    assert P.frozen_shas()[REGISTRY_KEY] == CONTRACT_02_SHA, "text sha is CRLF-immune"
    assert P.frozen_raw_shas()[REGISTRY_KEY] != CONTRACT_02_SHA
    assert P.frozen_drift() == [REGISTRY_KEY]


def test_the_eol_pin_is_present_and_covers_the_artifact():
    lines = [ln.strip() for ln in (REPO / ".gitattributes").read_text(encoding="utf-8").splitlines()]
    assert GITATTRIBUTES_NEW_LINE in lines
    rel = CONTRACT_02.relative_to(REPO).as_posix()
    assert any(fnmatch.fnmatch(rel, pat) for pat in _lf_patterns())


def test_this_unit_stages_nothing_and_left_the_gate_verbatim():
    """No PREF/PROBE flag staged, sft/kaggle/.push untouched, unit_gate.sh unedited (FOURTEENTH unit
    running), and STATE stays inside the compactness cap that went red last unit at 63."""
    gate = (REPO / "scripts/unit_gate.sh").read_text(encoding="utf-8")
    assert "R3-2s decisive gate" in gate and "PREF" not in gate and "PROBE" not in gate
    push = REPO / "sft/kaggle/.push"
    assert not push.exists() or not any(push.rglob("*PREF*"))
    assert not (REPO / "sft/kaggle/.push/kernel_r3_pref.py").exists(), (
        "the preference kernel is STAGED — this unit pre-registers a contract and pushes nothing")
    # The SAFE side is still the committed default: PREF off, and PROBE on whenever PREF is used.
    build = (REPO / "sft/kaggle/build_and_push.sh").read_text(encoding="utf-8")
    assert 'PREF="${PREF:-0}"' in build and 'PROBE="${PROBE:-1}"' in build
    non_empty = [ln for ln in (REPO / "docs/STATE.md").read_text(encoding="utf-8").splitlines()
                 if ln.strip()]
    assert len(non_empty) <= 60, len(non_empty)
