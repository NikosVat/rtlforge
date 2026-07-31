"""R3-2c STEP 5 — synthetic/fixture output must never occupy a REAL artifact path. R3-1 left a
fixture-derived r3_pairs (report marked "fixture": true) sitting at the exact sft/data paths R3-3
writes real artifacts to; it was relocated to tests/fixtures/r3/out/. This asserts nothing under
sft/data carries the fixture marker, and that the relocation preserved (not deleted) the files.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "sft" / "data"
QUARANTINE = ROOT / "tests" / "fixtures" / "r3" / "out"
MARKER = re.compile(r'"fixture"\s*:\s*true')


def _text_files(d):
    return [p for p in d.rglob("*")
            if p.is_file() and p.suffix in (".json", ".jsonl") and "__pycache__" not in p.parts]


def test_no_fixture_marker_under_sft_data():
    offenders = [str(p.relative_to(ROOT)) for p in _text_files(DATA)
                 if MARKER.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert not offenders, f"fixture-derived output on a real artifact path: {offenders}"


def test_relocated_fixture_pairs_preserved():
    # the move relocated, did not delete — and the marker still lives in the quarantined copy
    assert (QUARANTINE / "r3_pairs.jsonl").exists()
    report = QUARANTINE / "r3_pairs.report.json"
    assert report.exists() and MARKER.search(report.read_text(encoding="utf-8"))
