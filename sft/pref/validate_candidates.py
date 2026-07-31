"""R3-2a — candidate-ingest validator (landing zone for the Kaggle r3_candidates.jsonl).

This unit is MACHINERY only: no GPU, no training, NO real Kaggle data. It exists so that the
moment sft/data/r3_candidates.jsonl lands it is verified BEFORE build_pairs (the consumer) reads
a byte of it. Nothing here produces a result.

DERIVED CONTRACT (STEP 0 — read from the WRITER sft/kaggle/kernel_r3.py, not invented):
  candidate record  = {"prompt_id": str, "candidate_idx": int, "seed": int, "completion": str}
      kernel_r3._sample_candidates emits EXACTLY these four keys. No `source` / `family` /
      `signals` / decode-param fields are recorded per row: `source`/`family` are added only by
      the build_pairs FIXTURE (and by the R3-3 pool join), `signals` only by grading.  ← GAP
  sampling constants — IMPORTED from kernel_r3, NEVER re-hardcoded here so a drift between the
  kernel (writer) and this validator is impossible by construction:
      K                    candidates per prompt (8)
      SAMPLING_SEED        master/base seed (20260729)
      _candidate_seed(idx) per-candidate seed derivation == SAMPLING_SEED + idx
      R3_SAMPLING_DECODE   the SAMPLED config  {do_sample:True, temperature:0.8, top_p:0.95, ...}
      R3_EVAL_DECODE       the FROZEN R1c greedy eval {do_sample:False, gen_max_new_tokens:1024}

DECODE SEPARATION re-asserted at the DATA layer (not just the code layer, test_r3_decode_separation):
  * structural: each row's recorded `seed` must lie in the SAMPLED band [SAMPLING_SEED,
    SAMPLING_SEED+K). The frozen greedy eval (do_sample=False) is deterministic and records no
    such per-candidate seed band, so a greedy-eval paste cannot masquerade as candidates.
  * strict: the EXACT derivation seed == SAMPLING_SEED + candidate_idx must hold (real Kaggle out).
  * defensively, any row that DOES carry decode params (real rows don't; a hand-tampered or
    mislabeled greedy-eval file might) must EXACTLY equal R3_SAMPLING_DECODE — so it necessarily
    differs from the greedy R3_EVAL_DECODE. A "greedy params"/"wrong temp" file hard-fails.

Two levels:
  structural(path) -> Report
      schema conformance + types + UTF-8 + per-prompt candidate_idx unique + seed band + decode
      param separation. Report-only diagnostics: truncation proxy, empty rate, intra-prompt
      diversity. This is the build_pairs entry guard, so it stays cheap (no eval-split reads).
  strict(path, pool_path) -> Report
      structural PLUS coverage: prompt_ids are EXACTLY the pool set (r3_prompt_pool.jsonl, 350),
      each with EXACTLY k candidates, no extras / no missing; PLUS exact seed derivation; PLUS
      source-broken-out diversity; PLUS 8-gram overlap of candidate completions vs the eval splits
      (REUSES eval.contamination.max_overlap — no second 8-gram implementation).

HARD FAIL (Report.ok False; CLI exits non-zero with a precise one-line message naming the first
offending prompt_id / field): schema violation, param mismatch, coverage mismatch, duplicate
candidate id, non-UTF-8.

REPORT-ONLY (never gates; thresholds pre-registered in docs/DECISIONS BEFORE any real data so
none can become a post-hoc criterion): (a) truncation proxy, (b) empty/whitespace rate,
(c) intra-prompt diversity by source, (d) 8-gram overlap vs public/held.

CLI: python -m sft.pref.validate_candidates --candidates PATH [--pool PATH] [--strict] --out PATH
     Writes a deterministic (sorted-key) JSON report + a human-readable stdout summary. Byte-
     identically idempotent: run twice on the same input, the two JSON reports are `cmp`-identical.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Constants imported from the WRITER — single source of truth, no re-hardcoding.
from sft.kaggle.kernel_r3 import (
    K,
    LOAD_CONFIG,
    R3_EVAL_DECODE,
    R3_SAMPLING_DECODE,
    SAMPLING_SEED,
    _candidate_seed,
    _meta_path,
)
from sft.preds_schema import assert_not_smoke
from sft.pref import pool as poolmod

REQUIRED = {"prompt_id": str, "candidate_idx": int, "seed": int, "completion": str}
# Decode knobs a tampered/mislabeled row might carry; if present they must equal the SAMPLED cfg.
DECODE_PARAM_KEYS = ("do_sample", "temperature", "top_p")
SEED_LO = SAMPLING_SEED
SEED_HI = SAMPLING_SEED + K  # exclusive
assert R3_SAMPLING_DECODE["do_sample"] != R3_EVAL_DECODE["do_sample"], \
    "decode separation invariant broken: sampled and eval configs agree on do_sample"


class ValidationError(Exception):
    """A hard-fail; str(e) is the precise one-line operator message."""


@dataclass
class Report:
    ok: bool
    level: str                       # "structural" | "strict"
    n_candidates: int
    n_prompts: int
    errors: list[str] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "level": self.level,
            "n_candidates": self.n_candidates,
            "n_prompts": self.n_prompts,
            "errors": self.errors,
            "diagnostics": self.diagnostics,
        }


# --- loading -----------------------------------------------------------------

def _load(path) -> list[dict]:
    """Read jsonl with STRICT UTF-8. Raises ValidationError on non-UTF-8 or bad JSON."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValidationError(
            f"non-UTF-8 byte 0x{raw[e.start]:02x} at offset {e.start} in {path}") from None
    rows = []
    for lineno, ln in enumerate(text.splitlines(), 1):
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError as e:
            raise ValidationError(f"line {lineno}: not valid JSON ({e.msg})") from None
        if not isinstance(obj, dict):
            raise ValidationError(f"line {lineno}: candidate record must be a JSON object")
        rows.append(obj)
    return rows


# --- hard-fail schema (fail fast, name the first offender) --------------------

def _check_schema(rows: list[dict], *, exact_seed: bool) -> None:
    seen: set[tuple[str, int]] = set()
    for i, r in enumerate(rows, 1):
        # required keys + types
        for key, typ in REQUIRED.items():
            if key not in r:
                who = f"prompt_id={r.get('prompt_id')!r}" if "prompt_id" in r else f"line {i}"
                raise ValidationError(f"{who}: missing required field {key!r}")
            v = r[key]
            # bool is an int subclass; candidate_idx/seed must be real ints, not True/False
            if typ is int and isinstance(v, bool):
                raise ValidationError(f"prompt_id={r['prompt_id']!r}: field {key!r} must be int")
            if not isinstance(v, typ):
                raise ValidationError(
                    f"prompt_id={r.get('prompt_id')!r}: field {key!r} must be {typ.__name__}")
        pid, ci, seed = r["prompt_id"], r["candidate_idx"], r["seed"]
        if not pid:
            raise ValidationError(f"line {i}: prompt_id is empty")
        if not (0 <= ci < K):
            raise ValidationError(f"prompt_id={pid!r}: candidate_idx {ci} out of range [0,{K})")
        # decode separation at the data layer: seed band, then exact derivation for strict
        if not (SEED_LO <= seed < SEED_HI):
            raise ValidationError(
                f"prompt_id={pid!r} candidate_idx={ci}: seed {seed} not in sampled band "
                f"[{SEED_LO},{SEED_HI}) - decode separation violated (greedy eval records no "
                f"per-candidate seed)")
        if exact_seed and seed != _candidate_seed(ci):
            raise ValidationError(
                f"prompt_id={pid!r} candidate_idx={ci}: seed {seed} != {_candidate_seed(ci)} "
                f"(SAMPLING_SEED+candidate_idx)")
        # defensive decode-param equality (real rows carry none; a mislabeled greedy paste does)
        for k in DECODE_PARAM_KEYS:
            if k in r and r[k] != R3_SAMPLING_DECODE[k]:
                raise ValidationError(
                    f"prompt_id={pid!r} candidate_idx={ci}: decode param {k!r}={r[k]!r} != "
                    f"sampled {R3_SAMPLING_DECODE[k]!r} (NOT the R1c greedy eval params)")
        # duplicate candidate id
        if (pid, ci) in seen:
            raise ValidationError(f"prompt_id={pid!r}: duplicate candidate_idx {ci}")
        seen.add((pid, ci))


# --- run-config record (STEP 1 contract: the decode/load params rows cannot carry) ------------

def _check_meta(meta: dict, where: str) -> None:
    """The sidecar run-config record must equal the IMPORTED kernel constants and must NOT be the
    R1c greedy eval config. The per-row schema {prompt_id, candidate_idx, seed, completion} carries
    no decode params and no load config, so before R3-2d the decode-param and load-config
    assertions had nothing to read on real Kaggle output (they only fired on hand-tampered rows).
    This record is what they read."""
    for key in ("sampling_decode", "load_config"):
        if key not in meta:
            raise ValidationError(f"{where}: run-config record missing {key!r}")
    got = meta["sampling_decode"]
    # NOT the frozen greedy eval config — the decode separation, asserted at the DATA layer.
    if got.get("do_sample") == R3_EVAL_DECODE["do_sample"]:
        raise ValidationError(
            f"{where}: sampling_decode.do_sample={got.get('do_sample')!r} is the R1c GREEDY eval "
            f"config ({R3_EVAL_DECODE}) — these candidates were not sampled")
    for k, want in R3_SAMPLING_DECODE.items():
        if got.get(k) != want:
            raise ValidationError(
                f"{where}: sampling_decode {k!r}={got.get(k)!r} != kernel constant {want!r}")
    load = meta["load_config"]
    for k, want in LOAD_CONFIG.items():
        if load.get(k) != want:
            raise ValidationError(
                f"{where}: load_config {k!r}={load.get(k)!r} != kernel constant {want!r} — a "
                "load-config difference is the R3-2d/D38 confound; do not grade across configs")


def _load_meta(meta_path, *, required: bool, where: str):
    p = Path(meta_path)
    if not p.exists():
        if required:
            raise ValidationError(
                f"missing run-config record {p.name} next to the candidates — real kernel_r3 "
                "output always writes it (sampled decode + load config); refusing --strict")
        return None
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValidationError(f"{p.name}: unreadable run-config record ({e})") from None
    _check_meta(meta, where=p.name)
    return meta


# --- strict coverage ----------------------------------------------------------

def _check_coverage(rows: list[dict], pool_path) -> None:
    pool_ids = {p["task_id"] for p in poolmod._read_jsonl(pool_path)}
    by_prompt: dict[str, int] = {}
    for r in rows:
        by_prompt[r["prompt_id"]] = by_prompt.get(r["prompt_id"], 0) + 1
    cand_ids = set(by_prompt)
    for pid in sorted(pool_ids - cand_ids):
        raise ValidationError(f"coverage: prompt_id {pid!r} in pool but missing from candidates")
    for pid in sorted(cand_ids - pool_ids):
        raise ValidationError(f"coverage: prompt_id {pid!r} in candidates but not in pool")
    for pid in sorted(cand_ids):
        if by_prompt[pid] != K:
            raise ValidationError(
                f"coverage: prompt_id {pid!r} has {by_prompt[pid]} candidates, expected k={K}")


# --- report-only diagnostics (NEVER gate) ------------------------------------

def _source_map(rows, pool_path) -> dict[str, str]:
    if pool_path is not None:
        return {p["task_id"]: p.get("source", "unknown") for p in poolmod._read_jsonl(pool_path)}
    return {r["prompt_id"]: r["source"] for r in rows if "source" in r}


def _diversity(by_prompt: dict[str, list[str]], src_of: dict[str, str]) -> dict:
    """Distinct completions out of k per prompt: mean + histogram, broken out by source tag.
    The direct low-entropy / memorization readout that INTERPRETS the BASELOSS number."""
    def block(pids: list[str]) -> dict:
        counts = [len(set(by_prompt[p])) for p in pids]
        hist: dict[str, int] = {}
        for c in counts:
            hist[str(c)] = hist.get(str(c), 0) + 1
        return {
            "n_prompts": len(pids),
            "mean_distinct": round(sum(counts) / len(counts), 4) if counts else 0.0,
            "distinct_histogram": dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
        }
    out = {"overall": block(sorted(by_prompt))}
    by_src: dict[str, list[str]] = {}
    for pid in by_prompt:
        by_src.setdefault(src_of.get(pid, "unknown"), []).append(pid)
    out["by_source"] = {s: block(sorted(pids)) for s, pids in sorted(by_src.items())}
    return out


def _overlap_8gram(completions: list[str]) -> dict:
    """8-gram overlap of candidate completions vs the eval splits. REUSES the R2a-R2d guard
    entry point eval.contamination.max_overlap (candidate wrapped as a problem: prompt=text)."""
    from eval.contamination import max_overlap
    probs = [{"prompt": c, "reference": ""} for c in completions]
    pub = poolmod._read_jsonl(poolmod.PUBLIC)
    held = poolmod._read_jsonl(poolmod.HELD)
    return {
        "max_candidate_vs_public": round(max_overlap(probs, pub), 4),
        "max_candidate_vs_held": round(max_overlap(probs, held), 4),
        "note": "REUSES eval.contamination.max_overlap; report-only, never a gate",
    }


def _diagnostics(rows, *, pool_path, strict: bool) -> dict:
    completions = [r["completion"] for r in rows]
    n = len(rows)
    empty = sum(1 for c in completions if not c.strip())
    # truncation is not exactly measurable (the artifact records no token counts); proxy it by an
    # unclosed ``` code fence (odd number of fences => opened a block that never closed).
    trunc = sum(1 for c in completions if c.count("```") % 2 == 1)
    by_prompt: dict[str, list[str]] = {}
    for r in rows:
        by_prompt.setdefault(r["prompt_id"], []).append(r["completion"])
    diag = {
        "empty_or_whitespace_rate": round(empty / n, 4) if n else 0.0,
        "truncation_proxy_rate": round(trunc / n, 4) if n else 0.0,
        "truncation_proxy_note": "heuristic: unclosed ``` code fence; token counts are not in the "
                                 "artifact so exact max_new_tokens truncation is unmeasurable",
        "intra_prompt_diversity": _diversity(by_prompt, _source_map(rows, pool_path)),
    }
    if strict:
        diag["overlap_8gram"] = _overlap_8gram(completions)
    return diag


# --- levels ------------------------------------------------------------------

def _run(path, *, pool_path=None, strict: bool, meta_path=None) -> Report:
    level = "strict" if strict else "structural"
    rows: list[dict] = []
    meta = None
    try:
        rows = _load(path)
        try:                               # R3-2f: a smoke probe is not a candidate artifact
            assert_not_smoke(path, rows)
        except ValueError as e:
            raise ValidationError(str(e)) from None
        _check_schema(rows, exact_seed=strict)
        # Run-config record: REQUIRED for --strict (real Kaggle output always writes it); checked
        # opportunistically at the structural level so the small pre-graded fixtures still pass.
        meta = _load_meta(meta_path or _meta_path(path), required=strict, where=str(path))
        if strict:
            if pool_path is None:
                raise ValidationError("strict validation requires a --pool path")
            _check_coverage(rows, pool_path)
    except ValidationError as e:
        return Report(False, level, len(rows), 0, errors=[str(e)])
    n_prompts = len({r["prompt_id"] for r in rows})
    diag = _diagnostics(rows, pool_path=pool_path if strict else None, strict=strict)
    diag["run_config"] = ({"present": True, "load_config": meta["load_config"],
                           "sampling_decode": meta["sampling_decode"]} if meta
                          else {"present": False, "note": "no sidecar meta (fixture path)"})
    return Report(True, level, len(rows), n_prompts, diagnostics=diag)


def structural(path, meta_path=None) -> Report:
    """Schema/type/UTF-8/uniqueness/seed-band/decode-separation, + the run-config record IF one
    sits beside the candidates. The build_pairs entry guard."""
    return _run(path, strict=False, meta_path=meta_path)


def strict(path, pool_path, meta_path=None) -> Report:
    """structural + coverage (exactly the pool set, k each) + exact seed + overlap diagnostics,
    and the run-config record (sampled decode + load config) is REQUIRED."""
    return _run(path, pool_path=pool_path, strict=True, meta_path=meta_path)


# --- CLI ---------------------------------------------------------------------

def _summary(rep: Report) -> str:
    d = rep.diagnostics
    head = (f"[{rep.level}] {'OK' if rep.ok else 'FAIL'}  candidates={rep.n_candidates} "
            f"prompts={rep.n_prompts}")
    if not rep.ok:
        return head + f"\n  FIRST ERROR: {rep.errors[0]}"
    div = d["intra_prompt_diversity"]["overall"]
    lines = [
        head,
        f"  empty/ws rate:      {d['empty_or_whitespace_rate']}",
        f"  truncation proxy:   {d['truncation_proxy_rate']} (heuristic)",
        f"  diversity mean:     {div['mean_distinct']} distinct of k={K} "
        f"(hist {div['distinct_histogram']})",
    ]
    for src, b in d["intra_prompt_diversity"]["by_source"].items():
        lines.append(f"    - {src}: mean {b['mean_distinct']} over {b['n_prompts']} prompts")
    if "overlap_8gram" in d:
        o = d["overlap_8gram"]
        lines.append(f"  8-gram overlap:     public {o['max_candidate_vs_public']} "
                     f"held {o['max_candidate_vs_held']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validate R3 sampled candidates (ingest gate)")
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--pool", help="r3_prompt_pool.jsonl (required for --strict coverage)")
    ap.add_argument("--strict", action="store_true",
                    help="structural + coverage (exactly the pool set, k each) + overlap")
    ap.add_argument("--meta", default=None,
                    help="run-config record (default: <candidates-stem>.meta.json beside it)")
    ap.add_argument("--out", required=True, help="path to write the JSON report")
    args = ap.parse_args(argv)
    if args.strict and not args.pool:
        print("ERROR: --strict requires --pool", file=sys.stderr)
        return 2
    rep = (strict(args.candidates, args.pool, args.meta) if args.strict
           else structural(args.candidates, args.meta))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(_summary(rep))
    if not rep.ok:
        print(f"VALIDATION FAILED: {rep.errors[0]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
