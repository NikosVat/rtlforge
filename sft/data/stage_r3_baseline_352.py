"""Stage the 352-row R3 baseline preds by reconstructing HEAD(leg A) ⊕ worktree(leg B).

WHY THIS EXISTS (D57): the operator REPLACED rather than appended on copy-back. The worktree
sft/data/r3_baseline_preds.jsonl holds the 155 leg=B rows ONLY; the 197 leg=A rows live at
`git show HEAD:sft/data/r3_baseline_preds.jsonl` and were already graded to grade_base_4bit.json.
Re-running Leg B on Kaggle is unnecessary — leg A is git-certified and leg B is complete, so the
union is reconstructed losslessly here. This never mutates a row; it refuses on any surprise.

Preconditions (hard fail, no repair, no partial write):
  1. HEAD blob parses as 197 rows, ALL leg=A.
  2. Worktree file parses as 155 rows, ALL leg=B, ZERO leg=A rows. Any leg=A row present means the
     worktree is a TRUNCATED 352 (kernel resume-skip failure), not a replacement — STOP.
  3. task_id unique within each source; the 155 leg-B ids == the 155 leg-A PUBLIC ids (public split
     resolved via the kernel + grader single sources, never a new hardcoded path).
  4. r3_baseline_meta.json exists and records leg-B row count == 155.

Output: sft/data/r3_baseline_preds.jsonl = HEAD's 197 lines (HEAD order) then the 155 worktree
lines (worktree order); leg-A bytes identical to HEAD. Plus r3_baseline_preds.provenance.json.
Idempotent: re-running when the worktree already equals the recorded staged file is a no-op.

    python sft/data/stage_r3_baseline_352.py
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PREDS = ROOT / "sft/data/r3_baseline_preds.jsonl"
META = ROOT / "sft/data/r3_baseline_meta.json"
PROVENANCE = ROOT / "sft/data/r3_baseline_preds.provenance.json"
PREDS_REL = "sft/data/r3_baseline_preds.jsonl"

N_A, N_B = 197, 155


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip()]


def _canon(lines: list[str]) -> str:
    r"""Reconstruct file bytes from JSONL lines: one line + '\n' each. This is the canonical form
    both the HEAD portion and the staged file are hashed in, so verify_ingest can prove byte
    identity offline (no git in the verifier container)."""
    return "".join(ln + "\n" for ln in lines)


def _leg(row: dict) -> str:
    return row.get("leg", "")


def _resolve_public_ids() -> set[str]:
    """The 155 public task_ids. Resolved by reusing the kernel's split FILENAME and the grader's
    split PATH — the two existing single sources — rather than inventing a path (host-safe: source
    is parsed, not imported, so no torch/verifier deps needed)."""
    kern = (ROOT / "sft/kaggle/kernel_r3_baseline.py").read_text(encoding="utf-8")
    m = re.search(r'LEG_B_SPLITS\s*=\s*\(\(\s*"([^"]+)"\s*,\s*"public"', kern)
    if not m:
        raise SystemExit("STAGE ABORT — cannot find LEG_B_SPLITS public filename in kernel_r3_baseline.py")
    fname = m.group(1)
    grd = (ROOT / "sft/eval/grade_r2f.py").read_text(encoding="utf-8")
    m2 = re.search(r'PUBLIC:\s*ROOT\s*/\s*"([^"]+)"', grd)
    if not m2:
        raise SystemExit("STAGE ABORT — cannot find PUBLIC split path in grade_r2f.py SPLIT_FILES")
    rel = m2.group(1)
    if Path(rel).name != fname:
        raise SystemExit(f"STAGE ABORT — kernel/grader public split disagree: {fname!r} vs {rel!r}")
    path = ROOT / rel
    ids = {json.loads(ln)["id"] for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    return ids


def _head_blob() -> str:
    r = subprocess.run(["git", "show", f"HEAD:{PREDS_REL}"], cwd=ROOT,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"STAGE ABORT — `git show HEAD:{PREDS_REL}` failed: {r.stderr.strip()}")
    return r.stdout


def _head_sha() -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def is_noop(worktree_text: str, provenance: dict | None) -> bool:
    """Idempotency predicate: the worktree already equals the recorded staged file. Checked BEFORE
    the 155-only precondition, since a staged worktree is 352 (leg A present) and would trip it."""
    return bool(provenance) and _sha(worktree_text) == provenance.get("staged_sha256")


def check_preconditions(head_rows: list[dict], work_rows: list[dict], public_ids: set[str]) -> None:
    """P1-P3, pure so they are unit-testable on synthetic rows. Hard-fail, no repair."""
    # P1 — HEAD blob is the 197 leg-A rows.
    if len(head_rows) != N_A or any(not _leg(r).startswith("A") for r in head_rows):
        raise SystemExit(f"STAGE ABORT (P1) — HEAD blob must be {N_A} leg-A rows; got "
                         f"{len(head_rows)} rows, legs={sorted({_leg(r) for r in head_rows})}")
    # P2 — worktree is leg-B ONLY; any leg-A row means a truncated 352, not a replacement.
    if any(_leg(r).startswith("A") for r in work_rows):
        raise SystemExit("STAGE ABORT (P2) — worktree contains leg-A rows: this is a TRUNCATED 352 "
                         "(kernel resume-skip failure), not a replacement. Not staging.")
    if len(work_rows) != N_B or any(not _leg(r).startswith("B") for r in work_rows):
        raise SystemExit(f"STAGE ABORT (P2) — worktree must be {N_B} leg-B rows; got "
                         f"{len(work_rows)} rows, legs={sorted({_leg(r) for r in work_rows})}")
    # P3 — ids unique per source; leg-B ids == leg-A public ids == resolved public split.
    a_ids = [r["id"] for r in head_rows]
    b_ids = [r["id"] for r in work_rows]
    if len(set(a_ids)) != N_A or len(set(b_ids)) != N_B:
        raise SystemExit("STAGE ABORT (P3) — task_ids not unique within a source.")
    a_public = {r["id"] for r in head_rows if r.get("split") == "public"}
    if a_public != public_ids:
        raise SystemExit(f"STAGE ABORT (P3) — leg-A public ids != resolved public split "
                         f"({len(a_public)} vs {len(public_ids)}).")
    if set(b_ids) != public_ids:
        raise SystemExit(f"STAGE ABORT (P3) — leg-B ids != public split ids "
                         f"(B={len(set(b_ids))}, public={len(public_ids)}).")


def stage() -> dict:
    worktree_text = PREDS.read_text(encoding="utf-8")

    prov = json.loads(PROVENANCE.read_text(encoding="utf-8")) if PROVENANCE.exists() else None
    if is_noop(worktree_text, prov):
        print(f"STAGE no-op - worktree already equals recorded staged file "
              f"(sha256 {prov['staged_sha256'][:12]}, {prov['n_rows']}).")
        return prov

    head_text = _head_blob()
    head_lines = _lines(head_text)
    work_lines = _lines(worktree_text)
    head_rows = [json.loads(ln) for ln in head_lines]
    work_rows = [json.loads(ln) for ln in work_lines]

    check_preconditions(head_rows, work_rows, _resolve_public_ids())

    # Precondition 4 — meta exists, records leg-B count 155 (record if leg-A provenance is missing).
    meta_note = "ok"
    if not META.exists():
        raise SystemExit("STAGE ABORT (P4) — sft/data/r3_baseline_meta.json missing.")
    meta = json.loads(META.read_text(encoding="utf-8"))
    b_key = next((k for k in meta.get("n_rows", {}) if k.startswith("B")), None)
    if b_key is None or meta["n_rows"][b_key] != N_B:
        raise SystemExit(f"STAGE ABORT (P4) — meta leg-B row count != {N_B}: {meta.get('n_rows')}")
    a_key = next((k for k in meta.get("n_rows", {}) if k.startswith("A")), None)
    if a_key is None or meta["n_rows"].get(a_key) is None:
        meta_note = "meta was replaced by the leg-B run and lacks leg-A row count (n_rows[A]=null)"

    # Lossless union: HEAD 197 (HEAD order) then worktree 155 (worktree order).
    head_canon = _canon(head_lines)
    staged_canon = head_canon + _canon(work_lines)
    PREDS.write_text(staged_canon, encoding="utf-8")

    # Positional byte-identity proof: first 197 staged lines == HEAD blob bytes.
    staged_lines = _lines(PREDS.read_text(encoding="utf-8"))
    if _canon(staged_lines[:N_A]) != head_canon:
        raise SystemExit("STAGE ABORT — post-write leg-A bytes differ from HEAD blob (should be impossible).")

    prov = {
        "reason": "operator replaced instead of appended; 352 reconstructed losslessly from "
                  "HEAD(leg A) ⊕ worktree(leg B) — no re-run (D57).",
        "head_commit_sha": _head_sha(),
        "head_blob_sha256": _sha(head_canon),
        "worktree_pre_stage_sha256": _sha(worktree_text),
        "staged_sha256": _sha(staged_canon),
        "n_rows": {"A": N_A, "B": N_B, "total": N_A + N_B},
        "leg_a_label": head_rows[0]["leg"],
        "leg_b_label": work_rows[0]["leg"],
        "meta_note": meta_note,
    }
    PROVENANCE.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"STAGE OK - wrote {N_A + N_B} rows ({N_A} leg A (+) {N_B} leg B) -> {PREDS_REL}")
    print(f"  head_blob_sha256={prov['head_blob_sha256'][:12]}  staged_sha256={prov['staged_sha256'][:12]}")
    if meta_note != "ok":
        print(f"  NOTE: {meta_note}")
    return prov


if __name__ == "__main__":
    stage()
    sys.exit(0)
