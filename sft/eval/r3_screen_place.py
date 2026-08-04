"""R3-2r — INSTALL a recorded screen run at the canonical paths. Placement ONLY.

This module has ZERO science judgment. It answers one question — "are these two files safe to put
where the pipeline reads from, and what exactly did I move?" — and records the answer so the
placement is auditable instead of a shell command someone remembers running.

EXPLICITLY NOT ITS JOB: per-row stamp checks, run_id matching, provenance completeness, determinism
comparison. r3_screen_audit.py is the SOLE owner of all four. Duplicating any of them here would
create a second gate that can disagree with the real one, and a screen that passes the wrong gate is
worse than one that passes none.

The hard fails are the three ways a placement silently launders the wrong file into the referent
chain: installing the baseline itself, re-installing the PROVISIONAL run-1 file, or installing
something that is not an N-row screen at all. Everything the tool overwrites is archived first, and
an occupied archive slot is a hard fail — never a clobber.

    python sft/eval/r3_screen_place.py --preds-src X.jsonl --env-src Y.json --expect-rows 30
    python sft/eval/r3_screen_place.py ... --apply
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# canonical destinations + the two files that must never be re-installed as a screen
REL = {
    "baseline": "sft/data/r3_baseline_preds.jsonl",
    "preds": "sft/data/r3_screen_preds.jsonl",
    "env": "sft/runs/r3_baseline/screen_env.json",
    "archive_preds": "sft/runs/r3_baseline/archive/r3_screen_preds.r3-2p-run1.jsonl",
    "archive_env": "sft/runs/r3_baseline/archive/screen_env.r3-2p-run1.json",
    "placement": "sft/runs/r3_baseline/screen_placement.json",
}


def _fail(code: str, detail: str):
    """Single-line reason, non-zero exit, nothing written."""
    raise SystemExit(f"PLACEMENT FAIL — {code}: {detail}")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read(path: Path, code: str) -> bytes:
    try:
        data = path.read_bytes()
    except OSError as e:
        _fail(code, f"{path} unreadable ({e.__class__.__name__})")
    if not data:
        _fail(code, f"{path} is zero bytes")
    return data


def _nonempty_lines(data: bytes) -> int:
    return sum(1 for ln in data.decode("utf-8", "replace").splitlines() if ln.strip())


def _entry(path: Path, data: bytes, root: Path) -> dict:
    """Provenance record for one file: repo-relative where possible, sha256, byte size."""
    try:
        rel = str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        rel = str(path)
    return {"path": rel, "sha256": _sha(data), "bytes": len(data)}


def place(preds_src: Path, env_src: Path, expect_rows: int, *, apply: bool = False,
          root: Path = ROOT) -> int:
    p = {k: root / v for k, v in REL.items()}

    # -- sources readable and non-empty
    preds_data = _read(Path(preds_src), "MISSING_SOURCE")
    env_data = _read(Path(env_src), "MISSING_SOURCE")

    # -- env must be JSON (validity only; its CONTENTS are the audit's business, not ours)
    try:
        json.loads(env_data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        _fail("BAD_ENV_JSON", f"{env_src} does not parse as JSON ({e.__class__.__name__})")

    preds_sha = _sha(preds_data)

    # -- never install the referent as the screen
    if p["baseline"].exists() and preds_sha == _sha(p["baseline"].read_bytes()):
        _fail("BASELINE_ARTIFACT", f"{preds_src} is byte-identical to {REL['baseline']}")

    # -- idempotence BEFORE the run-1 check: once installed, the canonical file IS this run
    if (p["preds"].exists() and p["env"].exists()
            and _sha(p["preds"].read_bytes()) == preds_sha
            and _sha(p["env"].read_bytes()) == _sha(env_data)):
        print("PLACEMENT: ALREADY_CURRENT")
        print(f"  preds {REL['preds']}  sha256={preds_sha}")
        print(f"  env   {REL['env']}  sha256={_sha(env_data)}")
        return 0

    # -- re-placing the PROVISIONAL R3-2p file is not a new screen
    if p["preds"].exists() and preds_sha == _sha(p["preds"].read_bytes()):
        _fail("RUN1_ARTIFACT", f"{preds_src} is byte-identical to the existing {REL['preds']}")

    rows = _nonempty_lines(preds_data)
    if rows != expect_rows:
        _fail("ROWCOUNT_MISMATCH", f"{preds_src} has {rows} non-empty lines, expected {expect_rows}")

    if not apply:
        print("PLACEMENT: DRY_RUN (nothing written; re-run with --apply)")
        print(f"  preds {preds_src} -> {REL['preds']}  sha256={preds_sha}  rows={rows}")
        print(f"  env   {env_src} -> {REL['env']}  sha256={_sha(env_data)}")
        return 0

    # -- archive whatever we are about to overwrite; an occupied slot is a STOP, never a clobber
    archives = {}
    for key, arch_key in (("preds", "archive_preds"), ("env", "archive_env")):
        if not p[key].exists():
            continue
        if p[arch_key].exists():
            _fail("ARCHIVE_OCCUPIED", f"{REL[arch_key]} already exists — refusing to clobber it")
        old = p[key].read_bytes()
        p[arch_key].parent.mkdir(parents=True, exist_ok=True)
        p[arch_key].write_bytes(old)
        archives[key] = _entry(p[arch_key], old, root)

    for key, data in (("preds", preds_data), ("env", env_data)):
        p[key].parent.mkdir(parents=True, exist_ok=True)
        p[key].write_bytes(data)

    record = {
        "unit": "R3-2r",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expect_rows": expect_rows,
        "nonempty_lines": rows,
        "sources": {"preds": _entry(Path(preds_src), preds_data, root),
                    "env": _entry(Path(env_src), env_data, root)},
        "destinations": {"preds": _entry(p["preds"], p["preds"].read_bytes(), root),
                         "env": _entry(p["env"], p["env"].read_bytes(), root)},
        "archives": archives,
    }
    p["placement"].parent.mkdir(parents=True, exist_ok=True)
    p["placement"].write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("PLACEMENT: INSTALLED")
    print(f"  preds src={record['sources']['preds']['sha256']} "
          f"dst={record['destinations']['preds']['sha256']}  rows={rows}")
    print(f"  env   src={record['sources']['env']['sha256']} "
          f"dst={record['destinations']['env']['sha256']}")
    for key, ent in archives.items():
        print(f"  archived {key}: {ent['path']}  sha256={ent['sha256']}")
    print(f"  record: {REL['placement']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3-2r place a recorded screen run at canonical paths")
    ap.add_argument("--preds-src", required=True, help="recorded screen predictions (jsonl)")
    ap.add_argument("--env-src", required=True, help="recorded screen environment block (json)")
    ap.add_argument("--expect-rows", required=True, type=int, help="expected non-empty row count")
    ap.add_argument("--apply", action="store_true", help="write (default: dry run)")
    ap.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)  # tests only
    a = ap.parse_args(argv)
    return place(Path(a.preds_src), Path(a.env_src), a.expect_rows,
                 apply=a.apply, root=Path(a.root))


if __name__ == "__main__":
    sys.exit(main())
