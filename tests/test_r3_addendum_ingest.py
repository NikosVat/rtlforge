"""R3-3r — the REAL probe receipt ingested, and the proof that the verdict came from IT.

PURE PYTHON. No GPU, no network, no trl, no torch, no transformers, no subprocess, no git.

R3-3q proved the builder's SHAPE was fixed before the observation. This file proves the other half,
and it is the load-bearing one: **the environment the addendum describes is KAGGLE'S, not this
machine's.** The receipt was written on a Tesla T4 running trl 1.9.1 / transformers 5.14.1; the host
that builds the addendum has neither installed, and the container that runs this suite has neither
either (D62). If the builder could reach a local trl, its answer would silently become a statement
about the wrong computer — and a green test would not tell the two apart.

So: a grep that the builder never names those libraries, a meta_path finder that makes importing them
IMPOSSIBLE and shows the verdict is unchanged, and an assertion that the observed-parameter list is
read out of the receipt JSON rather than off any live signature.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import r3_addendum_build as AB  # noqa: E402
import r3_pref_probe as PP  # noqa: E402

from tests.test_r3_pref_kernel import CONTRACT, CONTRACT_TEXT_SHA256, _receipt  # noqa: E402

# The receipt copied back from the PROBE session, frozen as tracked evidence BEFORE its contents were
# read for any decision. sft/runs/ may be gitignored; docs/evidence/ is what the addendum binds to.
EVIDENCE = REPO / "docs/evidence/r3/probe_receipt_15388122.json"
EVIDENCE_SHA256 = "153881224761e321d1c15ac5f8899943dcf89add9c2fd96344d32a7453734639"
ADDENDUM = REPO / "docs/specs/r3_train_addendum_01.json"

# scripts/r3_pref_probe.py, still at its R3-3p bytes. The builder IMPORTS this validator (D106 b), so
# the addendum can only be green under rules the probe validator would also have accepted.
PROBE_FILE_SHA256 = "094b65cc08a31979c81403b0ffb5d856beaa02d110ab84bd29d92f8007a25d6c"

# The libraries whose absence is the point. The receipt reports them; this process must never load
# them, on any code path the builder touches.
ABSENT = ("trl", "transformers", "torch")


class _Blocked:
    """A meta_path finder that makes ABSENT unimportable, whatever is installed."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ABSENT:
            raise ImportError(f"blocked by R3-3r: {fullname} is not observable from this machine")
        return None


@pytest.fixture()
def blocked():
    """ABSENT unimportable for the duration, and restored afterwards."""
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in ABSENT}
    for k in saved:
        del sys.modules[k]
    finder = _Blocked()
    sys.meta_path.insert(0, finder)
    try:
        yield finder
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        sys.modules.update(saved)


def _build_to(tmp: Path, receipt: dict, name: str) -> bytes:
    p = tmp / f"receipt_{name}.json"
    p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    out = tmp / f"addendum_{name}.json"
    assert AB.main([str(p), "--out", str(out)]) == 0
    return out.read_bytes()


# ------------------------------------------------------ STEP 3.1: the builder never names them
def test_the_builder_imports_no_training_library_at_grep_level():
    """A grep, not an inspection, because this is a claim about every line of the file."""
    text = Path(AB.__file__).read_text(encoding="utf-8")
    code = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    for lib in ABSENT:
        assert not re.search(rf"^\s*import\s+{lib}\b", code, re.M), f"the builder imports {lib}"
        assert not re.search(rf"^\s*from\s+{lib}\b", code, re.M), f"the builder imports from {lib}"
        assert not re.search(rf"import_module\s*\(\s*['\"]{lib}", code), (
            f"the builder reaches {lib} through importlib — same defect, longer spelling")
    assert "importlib" not in code, (
        "the builder has no business importing anything dynamically; the receipt is the observation")


def test_the_whole_import_chain_the_builder_pulls_is_free_of_them(blocked):
    """Not just the builder's own text — everything it transitively imports. r3_pref_probe and
    kernel_r3_pref are stdlib-only at module level BY DESIGN, and this is what says so."""
    for lib in ABSENT:
        with pytest.raises(ImportError):
            importlib.import_module(lib)
    evicted = {}
    for name in ("r3_addendum_build", "r3_pref_probe", "sft.kaggle.kernel_r3_pref"):
        evicted[name] = sys.modules.pop(name, None)
    try:
        mod = importlib.import_module("r3_addendum_build")   # a COLD import, libraries unreachable
        assert callable(mod.build) and callable(mod.main)
    finally:
        for name, saved in evicted.items():
            if saved is not None:
                sys.modules[name] = saved


# --------------------------------------- STEP 3.2: the verdict is unchanged when they are absent
@pytest.mark.parametrize("receipt_kind", ["close", "refusal"])
def test_the_verdict_is_identical_with_and_without_the_libraries(tmp_path, blocked, receipt_kind):
    """The entry function runs to completion with trl/transformers/torch unimportable, and produces
    THE SAME BYTES it produces with whatever this machine happens to have installed. That equality is
    the mechanism: the answer is a function of the receipt alone."""
    rec = _receipt()
    if receipt_kind == "refusal":
        rec["unsatisfiable"] = {"key": "max_prompt_length",
                                "message": "no home on the installed API"}
        rec["resolved_call"] = None

    while_blocked = _build_to(tmp_path, rec, "blocked")

    sys.meta_path.remove(blocked)          # leave the blocked regime for the second half
    try:
        unblocked = _build_to(tmp_path, rec, "unblocked")
    finally:
        sys.meta_path.insert(0, blocked)

    assert while_blocked == unblocked, (
        "the addendum changed when the local libraries became reachable — the builder is describing "
        "THIS machine, not the Kaggle environment the receipt observed")
    assert json.loads(while_blocked)["satisfied"] is (receipt_kind == "close")


def test_the_real_receipt_rebuilds_the_committed_addendum_with_the_libraries_absent(tmp_path,
                                                                                    blocked):
    """The strongest form of the same claim, on the REAL evidence: with trl/transformers/torch
    unimportable, rebuilding from the frozen evidence copy reproduces the committed artifact BYTE FOR
    BYTE. Nothing about this host entered the answer."""
    out = tmp_path / "rebuilt.json"
    assert AB.main([str(EVIDENCE), "--out", str(out)]) == 0
    assert out.read_bytes() == ADDENDUM.read_bytes()


# ---------------------------------------- STEP 3.3: the parameter list comes from the receipt JSON
def test_the_observed_parameter_list_is_read_from_the_receipt_only(tmp_path):
    """Change what the receipt says it observed, and the artifact changes with it. Nothing is
    re-derived from a live signature — there is no live signature here to re-derive from."""
    rec = _receipt()
    rec["unsatisfiable"] = {"key": "invented_slot_name",
                            "message": "Observed: ['alpha', 'beta_only', 'gamma']"}
    rec["resolved_call"] = None
    obj = json.loads(_build_to(tmp_path, rec, "synthetic"))

    assert obj["unsatisfiable_key"] == "invented_slot_name", "verbatim from the receipt, unfiltered"
    assert obj["unsatisfiable_message"] == rec["unsatisfiable"]["message"]
    assert obj["training"] == {"library": {"name": None, "version": None}}


def test_the_committed_artifact_quotes_the_receipts_own_150_observed_names():
    """The console the operator saw was elided with '...'; the JSON is not. The addendum carries the
    FULL list, and it is exactly the receipt's config_params UNION trainer_params."""
    rec = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    obj = json.loads(ADDENDUM.read_text(encoding="utf-8"))

    quoted = re.search(r"Observed: \[(.*?)\]\.", obj["unsatisfiable_message"], re.S).group(1)
    names = [x.strip().strip("'") for x in quoted.split(",")]
    union = sorted(set(rec["env"]["config_params"]) | set(rec["env"]["trainer_params"]))

    assert names == union, "the addendum's observed list is not the receipt's own union"
    assert len(names) == 150, f"the observed accepted-parameter list is 150 names, got {len(names)}"
    assert obj["unsatisfiable_message"] == rec["unsatisfiable"]["message"], "verbatim, not rewrapped"


# ---------------------------------------------------- STEP 1: the evidence copy is the receipt
def test_the_evidence_copy_is_byte_identical_to_the_receipt_and_pinned():
    raw = EVIDENCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EVIDENCE_SHA256, (
        "the frozen evidence copy moved — it is the immutable artifact the addendum binds to")
    assert b"\r\n" not in raw, "CRLF in an evidence artifact is the D97 hazard"
    live = REPO / "sft/runs/r3_train/probe_receipt.json"
    if live.exists():  # sft/runs/ may be gitignored; when present it must still be the same bytes
        assert live.read_bytes() == raw, "the validator path and the evidence copy have diverged"


# ------------------------------------------- STEP 4: nothing downstream moved, and it is a REFUSAL
def test_the_committed_addendum_is_the_refusal_form_and_closes_nothing():
    obj = json.loads(ADDENDUM.read_text(encoding="utf-8"))
    assert obj["satisfied"] is False
    assert obj["training"] == {"library": {"name": None, "version": None}}, (
        "a REFUSAL closes NEITHER library field — the contract's nulls stand (D106 b)")
    assert obj["unsatisfiable_key"] == "max_prompt_length"
    assert obj["closed_fields"] == ["training.library.name", "training.library.version"]
    assert obj["contract_text_sha256"] == CONTRACT_TEXT_SHA256
    assert "TRAIN session" in obj["blocks"]


def test_a_bf16_capable_card_is_disclosed_and_the_recipe_is_unchanged():
    """The T4 is Turing and the contract records fp16 BECAUSE of that. The receipt reports
    is_bf16_supported True anyway. That is DISCLOSED beside a literal false, never repaired (D78)."""
    obj = json.loads(ADDENDUM.read_text(encoding="utf-8"))
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert obj["disclosure"]["device_name"] == "Tesla T4"
    assert obj["disclosure"]["is_bf16_supported"] is True
    assert obj["disclosure"]["recipe_changed"] is False
    assert contract["training"]["precision"]["compute"] == "fp16", "the recipe did NOT move"


def test_the_contract_and_the_validator_are_byte_frozen():
    assert PP._sha_text(CONTRACT) == CONTRACT_TEXT_SHA256
    assert CONTRACT_TEXT_SHA256.startswith("d7b48c46e1da")
    assert PP._sha_text(Path(PP.__file__)) == PROBE_FILE_SHA256
    assert PROBE_FILE_SHA256.startswith("094b65cc08a3")
    lib = json.loads(CONTRACT.read_text(encoding="utf-8"))["training"]["library"]
    assert lib["name"] is None and lib["version"] is None, (
        "the contract's two library fields are STILL null — a REFUSAL closes neither (D105 a), and "
        "the contract is never edited in place whatever the receipt said (D106 a)")
    assert lib["pinned_from_memory"] is False


def test_this_unit_pins_nothing():
    """Ratification is the NEXT gate and only a human can perform it. R3-3r emits the artifact and
    stops; the FIFTH registry entry belongs to the unit that ratifies (D106 d, STEP 5)."""
    import r3_cand_protocol as C
    from sft.eval import r3_p1_protocol as P

    assert P.frozen_drift() == [] and len(P.FROZEN_SHAS) == 6, "the P1-P4 registry is SIX since R3-3v pinned the kernel retarget spec (D118)"
    assert C.frozen_drift() == [] and len(C.FROZEN_SHAS) == 11, "the candidate registry stays at 11"
    assert "r3_train_addendum_01.json" not in json.dumps(P.FROZEN_SHAS, default=str), (
        "the addendum is NOT pinned by this unit — a human ratifies first")


# ------------------------------------------------------------------- STEP 4: the D97 enumeration
D97_DIRS = ["sft/runs/r3_pairs", "sft/runs/r3_pool_growth"]

D97_EXPECTED = [
    "sft/runs/r3_pairs/pairs.jsonl",
    "sft/runs/r3_pairs/pairs.union_None_pool_growth_01.jsonl",
    "sft/runs/r3_pairs/verdicts.jsonl",
    "sft/runs/r3_pool_growth/cand_banner.pool_growth_01.shard0.txt",
    "sft/runs/r3_pool_growth/cand_banner.pool_growth_01.shard1.txt",
    "sft/runs/r3_pool_growth/cand_banner.pool_growth_01.txt",
    "sft/runs/r3_pool_growth/cand_pip_freeze.pool_growth_01.shard0.txt",
    "sft/runs/r3_pool_growth/cand_pip_freeze.pool_growth_01.shard1.txt",
    "sft/runs/r3_pool_growth/cand_pip_freeze.pool_growth_01.txt",
    "sft/runs/r3_pool_growth/r3_cand_preds.pool_growth_01.jsonl",
    "sft/runs/r3_pool_growth/r3_cand_preds.pool_growth_01.shard0.jsonl",
    "sft/runs/r3_pool_growth/r3_cand_preds.pool_growth_01.shard1.jsonl",
    "sft/runs/r3_pool_growth/verdicts.pool_growth_01.jsonl",
]


def test_the_d97_enumeration_is_unperturbed_at_13():
    """The evidence file is .json and lives under docs/, so it must not enter this list. 13 before
    this unit, 13 after — asserted AS A LIST, not as a count, so a swap would also go red."""
    got = sorted(p.relative_to(REPO).as_posix()
                 for d in D97_DIRS for p in (REPO / d).rglob("*")
                 if p.is_file() and p.suffix in {".jsonl", ".txt"})
    assert got == D97_EXPECTED
    assert len(got) == 13
