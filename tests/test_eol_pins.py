"""R3-3i — the eol pin over the segment artifact dirs, made self-tightening.

The two .gitattributes lines this unit added are the fix for TODAY. This file is the fix that
holds: it re-derives, from the filesystem, that every artifact under every segment dir is covered
by a pattern carrying `eol=lf`, so the next artifact suffix (or the next segment) fails here
instead of failing silently in someone's fresh clone under core.autocrlf=true.

Pure Python on purpose — no git, no subprocess. The hermetic R0 image has no git (D62) and a
subprocess test would have added a skip; the deselected count must stay 6.
"""
from __future__ import annotations

import fnmatch
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GITATTRIBUTES = REPO / ".gitattributes"
RUNS = REPO / "sft" / "runs"

# The dirs whose contents are evidence: every byte is hashed by some receipt, so every byte needs
# the pin. Segment 1 spans two of them (generation in r3_cand, grading in r3_pairs) but only
# r3_pairs is glob-pinned wholesale — r3_cand is pinned file-by-file above the globs and carries
# four planning artifacts nothing hashes, so it is deliberately NOT swept here.
SEGMENT_DIRS = ["sft/runs/r3_pairs", "sft/runs/r3_pool_growth"]

# Where an `ingest_receipt*.json` actually lands, one per generated segment. Segment 1's sits in
# its generation dir, not its pairing dir — hence the two names differ from SEGMENT_DIRS.
SEGMENT_RECEIPT_DIRS = {"sft/runs/r3_cand", "sft/runs/r3_pool_growth"}

NEW_GLOBS = [
    "sft/runs/r3_pool_growth/*.jsonl text eol=lf",
    "sft/runs/r3_pool_growth/*.txt text eol=lf",
]


def _parse_gitattributes() -> list[tuple[str, list[str]]]:
    """(pattern, attrs) for every non-comment, non-blank line."""
    out = []
    for line in GITATTRIBUTES.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pattern, *attrs = line.split()
        out.append((pattern, attrs))
    return out


def _lf_patterns() -> list[str]:
    return [p for p, attrs in _parse_gitattributes() if "eol=lf" in attrs]


def test_every_artifact_has_an_eol_pin():
    patterns = _lf_patterns()
    assert patterns, ".gitattributes carries no eol=lf pin at all"
    for seg in SEGMENT_DIRS:
        d = REPO / seg
        assert d.is_dir(), f"{seg} does not exist"
        for f in sorted(p for p in d.rglob("*") if p.is_file()):
            rel = f.relative_to(REPO).as_posix()
            assert any(fnmatch.fnmatch(rel, pat) for pat in patterns), (
                f"{rel} has NO eol=lf pin — a fresh clone under core.autocrlf=true would "
                f"check it out CRLF and every sha256 recorded over it would go red. "
                f"Add a pattern for it to .gitattributes."
            )


def test_segment_dirs_is_complete():
    found = {
        p.parent.relative_to(REPO).as_posix()
        for p in RUNS.rglob("ingest_receipt*.json")
    }
    assert found == SEGMENT_RECEIPT_DIRS, (
        f"the set of ingested segments moved: {sorted(found)} != "
        f"{sorted(SEGMENT_RECEIPT_DIRS)}. A new segment must be added to SEGMENT_DIRS AND "
        f"given its own eol=lf globs in .gitattributes before this goes green."
    )
    assert len(found) == len(SEGMENT_DIRS), (
        "one swept dir per ingested segment — extend SEGMENT_DIRS (and the pins) together"
    )


def test_new_globs_present():
    lines = [ln.strip() for ln in GITATTRIBUTES.read_text(encoding="utf-8").splitlines()]
    for want in NEW_GLOBS:
        assert want in lines, f"the R3-3i pin is missing from .gitattributes: {want}"
