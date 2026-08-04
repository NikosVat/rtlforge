"""R3-2r — tests for the screen PLACEMENT tool (sft/eval/r3_screen_place.py).

Placement only. The tool moves the operator's RECORDED run into the canonical paths and records
what it moved; it owns NO science judgment. Per-row stamps, run_id matching, provenance
completeness and determinism belong to r3_screen_audit.py and are asserted NOWHERE here — a second
copy of those checks would be a second, divergent gate.

So these tests cover exactly three things: the hard-fail codes, the never-clobber archive, and
idempotence.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sft.eval import r3_screen_place as place  # noqa: E402

ARCH = "sft/runs/r3_baseline/archive"
CANON_PREDS = "sft/data/r3_screen_preds.jsonl"
CANON_ENV = "sft/runs/r3_baseline/screen_env.json"
PLACEMENT = "sft/runs/r3_baseline/screen_placement.json"
ENV = {"torch": "2.10.0+cu128", "run_id": "abc-123", "screen_n": 30}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _jsonl(n: int, tag: str) -> str:
    return "".join(
        json.dumps({"id": f"t{i}", "split": "public", "completion": f"{tag}{i}"}) + "\n"
        for i in range(n)
    )


def _tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): _sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def repo(tmp_path):
    """Minimal root: the git-certified baseline + the PROVISIONAL R3-2p run-1 canonical screen."""
    (tmp_path / "sft/data").mkdir(parents=True)
    (tmp_path / "sft/runs/r3_baseline").mkdir(parents=True)
    (tmp_path / "sft/data/r3_baseline_preds.jsonl").write_text(_jsonl(352, "base"), encoding="utf-8")
    (tmp_path / CANON_PREDS).write_text(_jsonl(30, "run1"), encoding="utf-8")
    (tmp_path / "src_preds.jsonl").write_text(_jsonl(30, "run3"), encoding="utf-8")
    (tmp_path / "src_env.json").write_text(json.dumps(ENV), encoding="utf-8")
    return tmp_path


def run(repo, *extra, preds=None, env=None, rows=30):
    return place.main([
        "--root", str(repo),
        "--preds-src", str(preds if preds is not None else repo / "src_preds.jsonl"),
        "--env-src", str(env if env is not None else repo / "src_env.json"),
        "--expect-rows", str(rows), *extra,
    ])


def _fails(repo, code, *extra, **kw):
    before = _tree(repo)
    with pytest.raises(SystemExit) as e:
        run(repo, *extra, **kw)
    assert code in str(e.value), str(e.value)
    assert _tree(repo) == before, "a hard-fail wrote to disk"
    return str(e.value)


# ---------------------------------------------------------------- hard fails
def test_missing_source_preds(repo):
    _fails(repo, "MISSING_SOURCE", preds=repo / "nope.jsonl")


def test_missing_source_env(repo):
    _fails(repo, "MISSING_SOURCE", env=repo / "nope.json")


def test_missing_source_zero_bytes(repo):
    (repo / "src_preds.jsonl").write_bytes(b"")
    _fails(repo, "MISSING_SOURCE")


def test_bad_env_json(repo):
    (repo / "src_env.json").write_text("{not json", encoding="utf-8")
    _fails(repo, "BAD_ENV_JSON")


def test_baseline_artifact(repo):
    """The referent itself must never be installable as the screen."""
    (repo / "src_preds.jsonl").write_text(_jsonl(352, "base"), encoding="utf-8")
    _fails(repo, "BASELINE_ARTIFACT", rows=352)


def test_run1_artifact(repo):
    """Re-placing the PROVISIONAL R3-2p file is not a new screen."""
    (repo / "src_preds.jsonl").write_text(_jsonl(30, "run1"), encoding="utf-8")
    _fails(repo, "RUN1_ARTIFACT")


def test_rowcount_mismatch_prints_actual(repo):
    (repo / "src_preds.jsonl").write_text(_jsonl(29, "run3"), encoding="utf-8")
    assert "29" in _fails(repo, "ROWCOUNT_MISMATCH")


def test_archive_occupied(repo):
    (repo / ARCH).mkdir(parents=True)
    (repo / ARCH / "r3_screen_preds.r3-2p-run1.jsonl").write_text("held", encoding="utf-8")
    _fails(repo, "ARCHIVE_OCCUPIED", "--apply")


# ---------------------------------------------------------------- dry run
def test_dry_run_writes_nothing(repo):
    before = _tree(repo)
    assert run(repo) == 0
    assert _tree(repo) == before


# ---------------------------------------------------------------- apply
def test_apply_archives_preexisting_bytes_exact(repo):
    run1_sha = _sha(repo / CANON_PREDS)
    (repo / CANON_ENV).write_text(json.dumps({"run_id": "old"}), encoding="utf-8")
    env1_sha = _sha(repo / CANON_ENV)

    assert run(repo, "--apply") == 0

    assert _sha(repo / ARCH / "r3_screen_preds.r3-2p-run1.jsonl") == run1_sha
    assert _sha(repo / ARCH / "screen_env.r3-2p-run1.json") == env1_sha
    assert _sha(repo / CANON_PREDS) == _sha(repo / "src_preds.jsonl")
    assert _sha(repo / CANON_ENV) == _sha(repo / "src_env.json")


def test_apply_leaves_baseline_untouched(repo):
    base = repo / "sft/data/r3_baseline_preds.jsonl"
    before = _sha(base)
    assert run(repo, "--apply") == 0
    assert _sha(base) == before


def test_second_apply_is_already_current_and_archives_nothing(repo, capsys):
    assert run(repo, "--apply") == 0
    capsys.readouterr()
    after_first = _tree(repo)

    assert run(repo, "--apply") == 0
    assert "ALREADY_CURRENT" in capsys.readouterr().out
    assert _tree(repo) == after_first


def test_placement_json_shas_match_disk(repo):
    assert run(repo, "--apply") == 0
    rec = json.loads((repo / PLACEMENT).read_text(encoding="utf-8"))

    for block in ("sources", "destinations", "archives"):
        for entry in rec[block].values():
            p = Path(entry["path"])
            p = p if p.is_absolute() else repo / p
            assert _sha(p) == entry["sha256"], entry["path"]
            assert p.stat().st_size == entry["bytes"], entry["path"]

    assert rec["nonempty_lines"] == 30
    assert rec["sources"]["preds"]["sha256"] == rec["destinations"]["preds"]["sha256"]
    assert rec["sources"]["env"]["sha256"] == rec["destinations"]["env"]["sha256"]
    assert rec["utc"].endswith("Z")
