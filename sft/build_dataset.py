"""Build a clean SFT dataset from raw sampled completions.

Pipeline: grade -> filter (pass, latch, synth) -> contamination-exclude -> dedup
-> cap -> chat-format, plus a manifest of counts. Deterministic: re-running yields
byte-identical train.jsonl + manifest.json.

Grading is injectable (a `grader(task, completion, timeout) -> signals` callable) so
host tests need no docker; the default grader drives the real R0 verifier via
sft.grade_adapter.grade_completion. The full offline path is exercised by --selfcheck
against sft/fixtures/golden_* inside the container (scripts/unit_gate.sh).

Raw completion record fields: {task_id, prompt, split, sample_idx, completion, testbench}.
testbench is required only for the REAL grader (the injected grader ignores the task).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

# One canonical system instruction for every formatted example. Defined ONCE.
SYSTEM_PROMPT = (
    "You are an expert digital design engineer. Given a specification, respond with "
    "a single self-contained synthesizable Verilog module that implements it exactly. "
    "Output only Verilog source code, no explanation."
)


# --- normalization / hashing -------------------------------------------------

def _norm_ws(text: str) -> str:
    """Collapse whitespace runs; strip. Preserves case (code is case-sensitive)."""
    return re.sub(r"\s+", " ", text).strip()


def _prompt_hash(prompt: str) -> str:
    """lowercase, collapse whitespace, sha256 — the contamination prompt key."""
    return hashlib.sha256(_norm_ws(prompt).lower().encode("utf-8")).hexdigest()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- contamination set -------------------------------------------------------

def _load_jsonl(path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _contam_keys(manifest_path) -> tuple[set[str], set[str]]:
    """Return (task_ids, prompt_hashes) for one split manifest."""
    ids, hashes = set(), set()
    for rec in _load_jsonl(manifest_path):
        ids.add(rec["id"])
        hashes.add(_prompt_hash(rec["prompt"]))
    return ids, hashes


# --- core --------------------------------------------------------------------

def build_dataset(
    raw: list[dict],
    heldout_path,
    public_path,
    *,
    grader=None,
    cap: int = 8,
    require_synth: bool = False,
    allow_latch: bool = False,
    timeout: float = 10.0,
) -> tuple[list[dict], dict]:
    """Run the full pipeline in-memory. Returns (train_rows, manifest).

    grader(task, completion, timeout) -> {5 ladder signals}. Defaults to the real
    R0 verifier via sft.grade_adapter.grade_completion.
    """
    if grader is None:
        from sft.grade_adapter import grade_completion as grader

    heldout_ids, heldout_hashes = _contam_keys(heldout_path)
    public_ids, public_hashes = _contam_keys(public_path)

    # 1. grade + 2. partition into pass / dropped_failing / dropped_latch
    kept = []
    dropped_failing = dropped_latch = 0
    for rec in raw:
        task = {"id": rec["task_id"], "testbench": rec.get("testbench", "")}
        sig = grader(task, rec["completion"], timeout)
        if not sig["tests_passed"]:
            dropped_failing += 1
        elif sig["latches_inferred"] and not allow_latch:
            dropped_latch += 1
        elif require_synth and not sig["synthesizes"]:
            dropped_failing += 1
        else:
            kept.append((rec, sig))
    passing = len(kept)

    # 3. contamination guard: drop task_id OR prompt-hash present in heldout∪public
    contam_ids = heldout_ids | public_ids
    contam_hashes = heldout_hashes | public_hashes
    clean = []
    dropped_contaminated = 0
    for rec, sig in kept:
        if rec["task_id"] in contam_ids or _prompt_hash(rec["prompt"]) in contam_hashes:
            dropped_contaminated += 1
        else:
            clean.append((rec, sig))

    # 4. dedup identical (task_id, normalized completion)
    seen: set[tuple[str, str]] = set()
    deduped = []
    deduped_removed = 0
    for rec, sig in clean:
        key = (rec["task_id"], _norm_ws(rec["completion"]))
        if key in seen:
            deduped_removed += 1
        else:
            seen.add(key)
            deduped.append((rec, sig))

    # 5. cap per task_id: synthesizes-first, then shortest completion, then sha256
    by_task: dict[str, list] = {}
    for rec, sig in deduped:
        by_task.setdefault(rec["task_id"], []).append((rec, sig))
    capped = []  # (task_id, rank, rec, sig)
    for task_id in sorted(by_task):
        ranked = sorted(
            by_task[task_id],
            key=lambda rs: (not rs[1]["synthesizes"], len(rs[0]["completion"]),
                            _sha(rs[0]["completion"])),
        )
        for rank, (rec, sig) in enumerate(ranked[:cap]):
            capped.append((task_id, rank, rec, sig))

    # 6. format, sorted by (task_id, rank)
    train_rows = []
    for task_id, rank, rec, _sig in sorted(capped, key=lambda c: (c[0], c[1])):
        train_rows.append({"messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": rec["prompt"]},
            {"role": "assistant", "content": rec["completion"]},
        ]})

    # 7. manifest + overlap assertion (MUST be 0)
    kept_ids = [c[2]["task_id"] for c in capped]
    kept_prompt_hashes = [_prompt_hash(c[2]["prompt"]) for c in capped]
    overlap_heldout = sum(
        1 for tid, ph in zip(kept_ids, kept_prompt_hashes)
        if tid in heldout_ids or ph in heldout_hashes
    )
    overlap_public = sum(
        1 for tid, ph in zip(kept_ids, kept_prompt_hashes)
        if tid in public_ids or ph in public_hashes
    )
    per_task_yield = {tid: kept_ids.count(tid) for tid in sorted(set(kept_ids))}
    manifest = {
        "raw": len(raw),
        "graded": len(raw),
        "passing": passing,
        "dropped_failing": dropped_failing,
        "dropped_latch": dropped_latch,
        "dropped_contaminated": dropped_contaminated,
        "deduped_removed": deduped_removed,
        "kept_after_cap": len(capped),
        "per_task_yield": per_task_yield,
        "overlap_heldout": overlap_heldout,
        "overlap_public": overlap_public,
        "synth_tier_count": sum(1 for c in capped if c[3]["synthesizes"]),
    }
    if overlap_heldout or overlap_public:  # FLAG: contamination leaked into the set
        raise RuntimeError(
            f"contamination overlap != 0: heldout={overlap_heldout} public={overlap_public}"
        )
    return train_rows, manifest


# --- io ----------------------------------------------------------------------

def _dump_train(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def _dump_manifest(manifest: dict) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True) + "\n"


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _selfcheck(heldout_path, public_path, timeout: float) -> int:
    raw = _load_jsonl(FIXTURES / "raw_completions.jsonl")
    rows, manifest = build_dataset(raw, heldout_path, public_path, timeout=timeout)
    got_train, got_manifest = _dump_train(rows), _dump_manifest(manifest)
    want_train = (FIXTURES / "golden_train.jsonl").read_text(encoding="utf-8")
    want_manifest = (FIXTURES / "golden_manifest.json").read_text(encoding="utf-8")
    ok = True
    if got_train != want_train:
        ok = False
        sys.stderr.write("SELFCHECK: train.jsonl != golden_train.jsonl\n")
        sys.stderr.write(f"--- got ---\n{got_train}--- want ---\n{want_train}")
    if got_manifest != want_manifest:
        ok = False
        sys.stderr.write("SELFCHECK: manifest.json != golden_manifest.json\n")
        sys.stderr.write(f"--- got ---\n{got_manifest}--- want ---\n{want_manifest}")
    if ok:
        print("SELFCHECK OK — fixtures == goldens; overlap 0")
        return 0
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the SFT dataset from raw completions")
    ap.add_argument("--in", dest="in_path")
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--public", required=True)
    ap.add_argument("--out")
    ap.add_argument("--manifest")
    ap.add_argument("--cap", type=int, default=8)
    ap.add_argument("--require-synth", action="store_true")
    ap.add_argument("--allow-latch", action="store_true")
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args(argv)

    if args.selfcheck:
        return _selfcheck(args.heldout, args.public, args.timeout)

    if not (args.in_path and args.out and args.manifest):
        ap.error("--in, --out, --manifest are required unless --selfcheck")
    raw = _load_jsonl(args.in_path)
    rows, manifest = build_dataset(
        raw, args.heldout, args.public,
        cap=args.cap, require_synth=args.require_synth,
        allow_latch=args.allow_latch, timeout=args.timeout,
    )
    Path(args.out).write_text(_dump_train(rows), encoding="utf-8", newline="\n")
    Path(args.manifest).write_text(_dump_manifest(manifest), encoding="utf-8", newline="\n")
    print(f"wrote {len(rows)} examples -> {args.out}   manifest -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
