#!/usr/bin/env python3
"""R3-2d STEP 6 — GENERATE the R3 fixture table instead of hand-writing it.

Walks tests/fixtures/r3/, runs the appropriate validator/parser on each fixture, and prints a
markdown table: filename | exit code | asserted substring. The exit code is OBSERVED by actually
running the tool; the asserted substring is READ from the test that references the fixture. A
hand-written table can drift from the code — this one cannot.

Every fixture named by R3-2a is listed in EXPECTED below; one that has gone missing is printed as
a MISSING row rather than silently omitted (an absent fixture is exactly the kind of erosion this
table exists to catch).

Usage: python scripts/fixture_table.py        (offline, no GPU, no network)
"""
from __future__ import annotations

import contextlib
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIX = ROOT / "tests" / "fixtures" / "r3"
POOL = str(FIX / "pool_stub.jsonl")
GOOD_META = str(FIX / "candidates_good.meta.json")

# The R3-2a/R3-2d fixture roster. (filename, how to run it). A name here that is not on disk is
# reported MISSING. "strict" fixtures exercise coverage, so they need the pool.
EXPECTED = [
    ("candidates_good.jsonl", "structural"),
    ("candidates_good.jsonl", "strict"),
    ("candidates_wrong_seed.jsonl", "structural"),
    ("candidates_wrong_temp.jsonl", "structural"),
    ("candidates_greedy_params.jsonl", "structural"),
    ("candidates_dup_id.jsonl", "structural"),
    ("candidates_missing_prompt.jsonl", "strict"),
    ("candidates_k_off.jsonl", "strict"),
    ("candidates_extra_prompt.jsonl", "strict"),
    ("baseloss_good.txt", "baseloss"),
    ("baseloss_missing_end.txt", "baseloss"),
    ("baseloss_missing_key.txt", "baseloss"),
    ("baseloss_wrong_kernel_r2f.txt", "baseloss"),
    ("meta_greedy_eval.json", "meta"),
    ("meta_wrong_load.json", "meta"),
]

TEST_FILES = ["test_validate_candidates.py", "test_parse_baseloss.py", "test_r3_shard_merge.py"]


def asserted_substrings(name: str) -> str:
    """The substring(s) the test suite asserts for this fixture, read from the tests themselves."""
    found: list[str] = []
    for tf in TEST_FILES:
        text = (ROOT / "tests" / tf).read_text(encoding="utf-8")
        # parametrize rows:  ("fixture.jsonl", "substring"),
        for m in re.finditer(rf'\(\s*"{re.escape(name)}"\s*,\s*"([^"]+)"\s*\)', text):
            found.append(m.group(1))
        # direct references: the assert belonging to THIS fixture — the window stops at the next
        # blank line or def, so a neighbouring test's assertion is never attributed here.
        for m in re.finditer(rf'{re.escape(name)}"(.{{0,400}})', text, re.S):
            window = re.split(r"\n\n|\ndef ", m.group(1))[0]
            for sub in re.finditer(r'assert code == \d and "([^"]+)" in out', window):
                found.append(sub.group(1))
            for sub in re.finditer(r'match="([^"]+)"', window):
                found.append(sub.group(1))
    uniq = list(dict.fromkeys(found))
    return " + ".join(f'"{u}"' for u in uniq) if uniq else "(golden: no failure asserted)"


def run_fixture(name: str, how: str, tmp: Path) -> int:
    """Run the real tool on the fixture and return its ACTUAL exit code."""
    import sft.kaggle.parse_baseloss as pb
    import sft.pref.validate_candidates as vc
    out = str(tmp / "rep.json")
    path = str(FIX / name)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        if how == "baseloss":
            return pb.main(["--stdout", path, "--out", out])
        if how == "meta":
            # a meta fixture is exercised against the golden candidates file
            return vc.main(["--candidates", str(FIX / "candidates_good.jsonl"),
                            "--meta", path, "--out", out])
        argv = ["--candidates", path, "--out", out, "--meta", GOOD_META]
        if how == "strict":
            argv += ["--pool", POOL, "--strict"]
        return vc.main(argv)


def main() -> int:
    import tempfile
    rows = []
    missing = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, how in EXPECTED:
            if not (FIX / name).exists():
                rows.append((name, how, "MISSING", "MISSING — fixture named by R3-2a is absent"))
                missing += 1
                continue
            code = run_fixture(name, how, tmp)
            rows.append((name, how, str(code), asserted_substrings(name)))
    w = max(len(r[0]) for r in rows)
    print(f"| {'fixture'.ljust(w)} | level      | exit | asserted substring |")
    print(f"| {'-' * w} | ---------- | ---- | ------------------ |")
    for name, how, code, sub in rows:
        print(f"| {name.ljust(w)} | {how.ljust(10)} | {code.rjust(4)} | {sub} |")
    print(f"\n{len(rows)} fixture checks, {missing} MISSING")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
