"""R3-3s-a — the upstream removal record, frozen as SECONDARY evidence, ratifying nothing (D108).

PURE PYTHON. No GPU, no network, no trl, no torch, no transformers, no subprocess, no git.

What this file has to hold down is not the artifact's content — it is the artifact's STANDING. A
secondary source that corroborates a red receipt is one careless unit away from being treated as the
observation that closes `training.library.name`/`.version`, and no sha can tell those apart after the
fact. So: the class is asserted IN THE BYTES, the two null fields are re-asserted downstream, the
frozen contract is proved untouched BY RUNNING THE WRITER AND WATCHING ITS mtime, and both registries
are re-counted to show this unit pinned nothing.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import r3_upstream_evidence_write as UE  # noqa: E402

from tests.test_eol_pins import _lf_patterns  # noqa: E402
from tests.test_r3_addendum_ingest import D97_DIRS, D97_EXPECTED  # noqa: E402
from tests.test_r3_pref_kernel import CONTRACT, CONTRACT_TEXT_SHA256  # noqa: E402

EVIDENCE = REPO / "docs/evidence/r3/upstream_trl_removal_01.json"
EVIDENCE_SHA256 = "c876c4649f42a0a2530a9acdf89e2642a8c05932896c0948a4358c4810c2c40a"
ADDENDUM = REPO / "docs/specs/r3_train_addendum_01.json"
ADDENDUM_SHA256_PREFIX = "e4f6e0fd0287"
GITATTRIBUTES = REPO / ".gitattributes"
GITATTRIBUTES_NEW_LINE = "docs/evidence/r3/upstream_trl_removal_01.json text eol=lf"

# The libraries this file must never reach, on any path it touches — the R3-3r rule, unchanged.
ABSENT = ("trl", "transformers", "torch")

KEYS = {
    "schema", "subject", "evidence_class", "observational", "ratifies", "closes_library_fields",
    "retrieved_at", "retrieved_by", "sources", "findings", "inference_from_sources", "limits",
    "corroborates", "remedy_options_unranked", "does_not",
}


def _evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ the bytes are what was pinned
def test_the_artifact_is_byte_pinned_and_lf_only():
    raw = EVIDENCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EVIDENCE_SHA256, (
        "the evidence artifact moved — it is the git-tracked fact the R3-3s human gate reads first")
    assert b"\r\n" not in raw, "CRLF in an evidence artifact is the D97 hazard"
    assert raw == UE.serialise(UE.build()).encode("utf-8"), (
        "the committed bytes are not what the writer builds — the writer is no longer the record")


def test_the_key_set_is_exactly_the_fifteen_d108_fixed():
    """D108 fixes the schema; a sixteenth key is a widened schema, which is the whole failure mode
    the write-the-decision-first ordering exists to make loud."""
    assert set(_evidence()) == KEYS


# -------------------------------------------------- the standing travels with the bytes (D108 a)
def test_the_class_is_secondary_and_non_observational_in_the_artifact_itself():
    obj = _evidence()
    assert obj["evidence_class"] == "SECONDARY_NON_OBSERVATIONAL"
    assert obj["observational"] is False
    assert obj["ratifies"] is False, "this artifact ratifies NOTHING — R3-3s is a human gate"
    assert obj["closes_library_fields"] is False, (
        "no retrieved text may close training.library.name/.version — D106 (b) admits an observation "
        "into those fields only through a validator-GREEN receipt, and this one is red")
    assert obj["remedy_options_unranked"] == ["R-I", "R-II", "R-III"], (
        "three remedies, UNRANKED — ranking them here pre-empts the operator's judgement (D108 c)")
    assert obj["corroborates"] == {"receipt_sha256_prefix": "153881224761e3",
                                   "addendum_sha256_prefix": ADDENDUM_SHA256_PREFIX}
    assert "NOT executed, imported or observed" in obj["retrieved_by"]


def test_no_finding_names_the_installed_version_and_the_limit_says_so():
    """The one claim this artifact must never make is a claim about trl 1.9.1 — that is the receipt's
    job and the receipt's alone. Asserted over EVERY prose field, not just the limits."""
    obj = _evidence()
    prose = obj["findings"] + obj["inference_from_sources"] + [obj["retrieved_by"]]
    for line in prose:
        assert "1.9.1" not in line, f"a secondary source naming the installed version: {line!r}"
    assert any("NO source consulted names trl 1.9.1" in ln for ln in obj["limits"])
    assert any("inference, not an observation" in ln for ln in obj["limits"])


# ------------------------------------------------ the contract is untouched, and it is PROVED so
def test_the_contract_is_still_text_frozen_and_the_writer_cannot_open_it(tmp_path):
    """Two halves. The sha is the durable pin. The mtime is the claim that THIS unit's writer never
    opened it — measured by running the writer and watching the file, which needs no literal and so
    survives a fresh clone (an mtime literal would not; that is the R3-2u/2y/3a/3i hazard wearing a
    timestamp)."""
    assert CONTRACT_TEXT_SHA256.startswith("d7b48c46e1da")
    text_sha = hashlib.sha256(CONTRACT.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    assert text_sha == CONTRACT_TEXT_SHA256, "the frozen contract moved — it is never edited (D105 a)"

    before = CONTRACT.stat().st_mtime_ns
    assert UE.main(["--out", str(tmp_path / "probe.json")]) == 0
    assert CONTRACT.stat().st_mtime_ns == before, (
        "the writer touched the frozen contract — it may only ever write its own --out path")

    # The writer DOES name the contract — inside `does_not`, as a string D108 mandates. So the
    # structural claim is about WRITES, not mentions: exactly one write-mode open in the file, on
    # `out`, and no write_text/write_bytes anywhere to route around it.
    src = Path(UE.__file__).read_text(encoding="utf-8")
    code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
    assert re.findall(r'open\([^)]*"[wax]', code) == ['open(out, "w'], (
        "exactly one write-mode open, and it is the --out path")
    assert "write_text" not in code and "write_bytes" not in code, (
        "a second write path is a second file this writer could touch")


def test_the_writer_reaches_no_training_library_at_grep_level():
    """The R3-3r claim, restated for this file: nothing here observes an installed API."""
    code = "\n".join(ln for ln in Path(UE.__file__).read_text(encoding="utf-8").splitlines()
                     if not ln.lstrip().startswith("#"))
    for lib in ABSENT:
        assert not re.search(rf"^\s*import\s+{lib}\b", code, re.M)
        assert not re.search(rf"^\s*from\s+{lib}\b", code, re.M)
        assert not re.search(rf"import_module\s*\(\s*['\"]{lib}", code)
    assert "importlib" not in code and "urllib" not in code and "requests" not in code, (
        "no dynamic import and no network — this artifact was retrieved by a human, off-machine")


# ------------------------------------------------------- nothing downstream moved (D108 e)
def test_the_addendum_is_untouched_and_still_closes_neither_library_field():
    raw = ADDENDUM.read_bytes()
    assert hashlib.sha256(raw).hexdigest().startswith(ADDENDUM_SHA256_PREFIX)
    obj = json.loads(raw.decode("utf-8"))
    assert obj["satisfied"] is False
    assert obj["training"] == {"library": {"name": None, "version": None}}, (
        "corroboration is not observation — a REFUSAL still closes NEITHER field (D108 a)")
    assert obj["unsatisfiable_key"] == "max_prompt_length"


def test_this_unit_pins_nothing_and_the_addendum_is_still_out_of_the_registry():
    import r3_cand_protocol as C
    from sft.eval import r3_p1_protocol as P

    assert P.frozen_drift() == [] and len(P.FROZEN_SHAS) == 6, "the P1-P4 registry is SIX since R3-3v pinned the kernel retarget spec (D118)"
    assert C.frozen_drift() == [] and len(C.FROZEN_SHAS) == 11, "the kernel registry stays at ELEVEN"
    blob = json.dumps(P.FROZEN_SHAS, default=str) + json.dumps(C.FROZEN_SHAS, default=str)
    assert "r3_train_addendum_01.json" not in blob, (
        "the addendum is still NOT pinned — R3-3s is open and a human ratifies first (D107 d)")
    assert "upstream_trl_removal_01.json" not in blob, (
        "secondary evidence for an OPEN gate is not a pre-registration and is pinned by neither")


# --------------------------------------------------------------- the eol pin and the D97 count
def test_the_new_eol_pin_is_present_and_covers_the_artifact():
    import fnmatch

    lines = [ln.strip() for ln in GITATTRIBUTES.read_text(encoding="utf-8").splitlines()]
    assert GITATTRIBUTES_NEW_LINE in lines, (
        "the artifact is hashed by RAW BYTES; without the pin a fresh clone under core.autocrlf=true "
        "checks it out CRLF and EVIDENCE_SHA256 goes red")
    rel = EVIDENCE.relative_to(REPO).as_posix()
    assert any(fnmatch.fnmatch(rel, pat) for pat in _lf_patterns())


def test_the_d97_enumeration_is_still_thirteen_on_both_sides():
    """This unit's artifact is .json and lives under docs/, so it must not enter the D97 list.
    Compared AS LISTS against R3-3r's own literal — a swap would go red too."""
    got = sorted(p.relative_to(REPO).as_posix()
                 for d in D97_DIRS for p in (REPO / d).rglob("*")
                 if p.is_file() and p.suffix in {".jsonl", ".txt"})
    assert got == D97_EXPECTED
    assert len(got) == len(D97_EXPECTED) == 13
