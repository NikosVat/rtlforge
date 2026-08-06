"""R3-2y STEP 1 — the accelerator attestation ledger.

Every ledger in this test file is built in tmp_path. The REAL ledger
(sft/runs/r3_cand/accelerator_attestation.json) is never read or written here: a test that passed
because the repo happened to hold a good ledger would stop testing the code the moment the ledger
changed, and a test that wrote to it would corrupt the record it is supposed to protect.

What is being pinned is that the module makes NO claim it cannot support. --strict may only assert
that two operator statements exist, are known, and agree; absence, UNKNOWN, and disagreement are all
hard failures, and the bare claim word never appears in what the module prints.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_attest as AT  # noqa: E402
import r3_cand_protocol as PROTO  # noqa: E402

T4 = "GPU T4 x2"


@pytest.fixture()
def ledger(tmp_path) -> Path:
    return tmp_path / "accelerator_attestation.json"


def test_matching_pair_passes(ledger):
    AT.append(0, T4, path=ledger)
    AT.append(1, T4, path=ledger)
    rep = AT.check(ledger)
    assert rep["accelerator"] == T4
    assert rep["per_shard"] == {0: T4, 1: T4}
    assert rep["label"] == AT.LABEL


def test_mismatched_pair_fails(ledger):
    AT.append(0, T4, path=ledger)
    AT.append(1, "GPU P100", path=ledger)
    with pytest.raises(AT.AttestError) as e:
        AT.check(ledger)
    assert "mismatch" in str(e.value)
    assert "GPU P100" in str(e.value)


def test_missing_entry_fails(ledger):
    AT.append(0, T4, path=ledger)
    with pytest.raises(AT.AttestError) as e:
        AT.check(ledger)
    assert "absent" in str(e.value) and "[1]" in str(e.value)


def test_absent_ledger_fails(ledger):
    assert not ledger.exists()
    with pytest.raises(AT.AttestError) as e:
        AT.check(ledger)
    assert "absent" in str(e.value)


@pytest.mark.parametrize("unknown", ["UNKNOWN", "unknown"])
def test_unknown_fails(ledger, unknown):
    """An unrecallable accelerator is a RECORDED GAP. It must be writable — the operator has to be
    able to say 'I do not know' — and it must never pass --strict."""
    AT.append(0, T4, path=ledger)
    AT.append(1, unknown, path=ledger)
    with pytest.raises(AT.AttestError) as e:
        AT.check(ledger)
    assert "unknown" in str(e.value) and "[1]" in str(e.value)


def test_unknown_is_recorded_not_rejected_at_write_time(ledger):
    AT.append(0, AT.UNKNOWN, path=ledger)
    assert AT.load(ledger)["entries"][0]["accelerator"] == AT.UNKNOWN


def test_empty_accelerator_is_not_a_record(ledger):
    with pytest.raises(AT.AttestError) as e:
        AT.append(0, "   ", path=ledger)
    assert "accelerator" in str(e.value)


def test_append_only_contradiction_fails(ledger):
    """Re-attesting a shard does not overwrite it. Both statements stand and --strict refuses to
    pick one."""
    AT.append(0, T4, path=ledger)
    AT.append(0, "GPU P100", path=ledger)
    AT.append(1, T4, path=ledger)
    assert len(AT.load(ledger)["entries"]) == 3
    with pytest.raises(AT.AttestError) as e:
        AT.check(ledger)
    assert "contradiction" in str(e.value)


def test_every_entry_is_self_labelled(ledger):
    AT.append(0, T4, path=ledger)
    AT.append(1, T4, path=ledger)
    entries = AT.load(ledger)["entries"]
    assert [e["label"] for e in entries] == [AT.LABEL, AT.LABEL]
    assert all(set(e) >= {"shard", "accelerator", "timestamp"} for e in entries)


def test_foreign_label_fails(ledger):
    """A hand-edited entry that drops the label cannot be read as an attestation."""
    AT.append(0, T4, path=ledger)
    AT.append(1, T4, path=ledger)
    ledger.write_text(ledger.read_text(encoding="utf-8").replace(AT.LABEL, "MEASURED", 1),
                      encoding="utf-8", newline="\n")
    with pytest.raises(AT.AttestError) as e:
        AT.check(ledger)
    assert "label" in str(e.value)


def test_output_never_claims_verification(ledger, capsys):
    """The module may print UNVERIFIED; it may never print the bare claim. Word-boundary match, so
    OPERATOR_ATTESTED_UNVERIFIED does not trip it while 'is verified' would."""
    AT.append(0, T4, path=ledger)
    AT.append(1, T4, path=ledger)
    AT.main(["--strict", "--path", str(ledger)])
    printed = capsys.readouterr().out
    assert printed
    assert not re.search(r"\bverified\b", printed, re.IGNORECASE), printed


def test_no_frozen_script_imports_this_module():
    """A post-hoc record must not become a dependency of a pre-registered path. If this ever fires,
    the fix is to remove the import, not to re-pin a freeze."""
    offenders = [key for key, path in PROTO.FROZEN_PATHS.items()
                 if path.suffix == ".py" and "r3_cand_attest" in path.read_text(encoding="utf-8")]
    assert offenders == [], f"frozen script(s) reference the attestation ledger: {offenders}"
