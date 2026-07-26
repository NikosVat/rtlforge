"""R2d: build the verifier-graded, overlap-guarded SFT corpus from the Kaggle
rejection-sampling output.

This is the R2d entrypoint. It does NOT reimplement grading/filter/dedup/cap/
contamination — it INVOKES sft.build_dataset.build_dataset (built + gated in R2a)
as the core, then re-shapes the survivors into the flat R2d record schema and
writes the R2d manifest.

Reconciliation notes (the R2d plan was written against an idealized pipeline):
  * The raw schema is the one OWNED by sft.sample_completions (flat, one row per
    (task, sample_index)): {task_id, split, sample_index, rendered_prompt,
    raw_completion, extracted_rtl, temperature, top_p, max_new_tokens, dtype,
    seed, base_model_id, base_model_sha}. There is no samples[]/category/gen_config.
  * sft.build_dataset's own CLI emits chat `messages` rows, not the flat R2d
    schema, and has no --raw/--verifier-image flags — so R2d wraps it here rather
    than shelling `python -m sft.build_dataset`.
  * Grading is the R0 verifier as hard oracle (compiles<simulates<tests_passed<
    synthesizes, no latch). The stored `completion` is the EXTRACTED RTL (pure
    Verilog), graded directly the way R2c grades a golden reference — so the
    offline reference gate re-verifies each kept row with no fence to strip.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from bake.prompts import extract_rtl
from sft import build_dataset as bd
from sft import sample_completions as sc
from sft.train_pool import HELDOUT_PATH, PUBLIC_PATH, resolve_train_pool

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = sc.ARTIFACT_PATH                      # artifacts/sft/raw_completions.jsonl
OUT_PATH = ROOT / "sft" / "data" / "train.jsonl"
MANIFEST_PATH = ROOT / "sft" / "data" / "manifest.json"

LOCKED_BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"   # R1c-locked base
VERIFIER_IMAGE = "rtlforge-verifier:r0"
VERIFIER = "r0"
SOURCE = "self-sft-r2"
BASE_SEED = 1234                                 # == sft.sample_completions.BASE_SEED

MISSING_MSG = (
    "MISSING artifacts/sft/raw_completions.jsonl — run sft/kaggle_sample.py on "
    "Kaggle first"
)


def load_raw(path=RAW_PATH) -> list[dict]:
    """Step 0 — fail fast if the raw sampling output is missing or empty."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        print(MISSING_MSG)
        raise SystemExit(1)
    rows = bd._load_jsonl(p)
    if not rows:
        print(MISSING_MSG)
        raise SystemExit(1)
    return rows


# Fields OWNED by sft.sample_completions (do not invent). Asserted on every row.
RAW_FIELDS = (
    "task_id", "split", "sample_index", "raw_completion", "extracted_rtl",
    "temperature", "seed", "base_model_id", "base_model_sha",
)


def validate_raw(rows: list[dict]) -> tuple[str, int]:
    """Assert the raw rows carry the sampler's schema + provenance invariants.

    Returns (base_model_sha, samples_per_task). Raises AssertionError on any
    schema / provenance / config violation.
    """
    shas, per_task = set(), Counter()
    for r in rows:
        for f in RAW_FIELDS:
            assert f in r, f"raw row missing field {f!r}: {r.get('task_id')}"
        assert r["base_model_id"] == LOCKED_BASE, (
            f"base_model_id {r['base_model_id']!r} != locked {LOCKED_BASE!r}")
        assert r["base_model_sha"], f"{r['task_id']}: empty base_model_sha"
        assert r["seed"] == BASE_SEED + r["sample_index"], (
            f"{r['task_id']}#{r['sample_index']}: seed {r['seed']} != {BASE_SEED}+idx")
        if r["sample_index"] == 0:
            assert r["temperature"] == 0.0, (
                f"{r['task_id']}: sample_index 0 not greedy (temp={r['temperature']})")
        shas.add(r["base_model_sha"])
        per_task[r["task_id"]] += 1
    assert len(shas) == 1, f"base_model_sha not uniform across rows: {shas}"
    counts = set(per_task.values())
    assert len(counts) == 1, f"samples_per_task not uniform: {sorted(counts)}"
    return shas.pop(), counts.pop()


def _sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(raw_rows, tasks, *, grader=None, raw_sha256=""):
    """Grade -> filter -> dedup -> contam-guard via build_dataset; emit flat rows.

    grader is injectable (host tests pass a fake). Default = the real R0 verifier.
    Returns (flat_rows, manifest). Deterministic given (raw_rows, tasks, grader).
    """
    # Parity: the RTL extractor MUST be the one the R2b sampler used.
    assert extract_rtl is sc.extract_rtl, "extract_rtl diverged from the sampler's"

    model_sha, samples_per_task = validate_raw(raw_rows)
    task_map = {t["id"]: t for t in tasks}

    # 1. extract RTL (reuse bake.prompts.extract_rtl); split off extract failures.
    recs, extract_fail = [], 0
    for r in raw_rows:
        assert r["task_id"] in task_map, f"raw task_id not in train pool: {r['task_id']}"
        rtl, _abstained = extract_rtl(r["raw_completion"])
        if not rtl or not rtl.strip():
            extract_fail += 1
            continue
        t = task_map[r["task_id"]]
        recs.append({
            "task_id": r["task_id"],
            "prompt": t["prompt"],
            "split": "train",
            "sample_idx": r["sample_index"],
            "completion": rtl,            # pure RTL: graded + stored directly
            "testbench": t["testbench"],
        })

    # 2. INVOKE the R2a core. cap == samples_per_task so nothing is ever capped
    #    (keeps the drop-histogram exhaustive: every raw row is one bucket or kept).
    #    require_synth=True enforces the FULL ladder; latch dropped.
    _msgs, m = bd.build_dataset(
        recs, HELDOUT_PATH, PUBLIC_PATH, grader=grader,
        cap=samples_per_task, require_synth=True, allow_latch=False,
    )
    assert m["dropped_contaminated"] == 0, (
        f"train/eval contamination leaked: {m['dropped_contaminated']} "
        "(R2c proved the pool disjoint — investigate)")

    # 3. recover the surviving recs (build_dataset preserves user=prompt,
    #    assistant=completion verbatim) and shape into the flat R2d schema.
    by_key = {(r["prompt"], r["completion"]): r for r in recs}
    flat = []
    for row in _msgs:
        spec = row["messages"][1]["content"]
        rtl = row["messages"][2]["content"]
        rec = by_key[(spec, rtl)]
        flat.append({
            "task_id": rec["task_id"],
            "category": task_map[rec["task_id"]]["category"],
            "prompt": spec,
            "completion": rtl,
            "source": SOURCE,
            "base_model_sha": model_sha,
            "verifier": VERIFIER,
        })
    flat.sort(key=lambda r: (r["task_id"], r["completion"]))

    kept = len(flat)
    drops = {
        "extract_fail": extract_fail,
        "verify_negative": m["dropped_failing"],
        "latch_inferred": m["dropped_latch"],
        "duplicate": m["deduped_removed"],
    }
    raw_row_count = len(raw_rows)
    # Every raw row is accounted for exactly once (no cap/contam leakage).
    assert sum(drops.values()) + kept == raw_row_count, (
        f"drop histogram not exhaustive: {sum(drops.values())}+{kept} "
        f"!= {raw_row_count} (drops={drops})")

    per_category = Counter(r["category"] for r in flat)
    manifest = {
        "raw_sha256": raw_sha256,
        "raw_row_count": raw_row_count,
        "samples_per_task": samples_per_task,
        "kept_count": kept,
        "drop_histogram": drops,
        "per_category_kept": dict(sorted(per_category.items())),
        "base_model_id": LOCKED_BASE,
        "base_model_sha": model_sha,
        "verifier_image": VERIFIER_IMAGE,
    }
    return flat, manifest


def _dump_jsonl(rows) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def _dump_manifest(m) -> str:
    return json.dumps(m, indent=2, sort_keys=True) + "\n"


def main(argv=None) -> int:
    raw_rows = load_raw()
    tasks = resolve_train_pool()                 # 80 guarded train tasks (R2c)
    flat, manifest = build(raw_rows, tasks, raw_sha256=_sha256_file(RAW_PATH))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(_dump_jsonl(flat), encoding="utf-8", newline="\n")
    MANIFEST_PATH.write_text(_dump_manifest(manifest), encoding="utf-8", newline="\n")
    print(f"wrote {len(flat)} kept examples -> {OUT_PATH}")
    print(f"manifest -> {MANIFEST_PATH}  (drops={manifest['drop_histogram']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
