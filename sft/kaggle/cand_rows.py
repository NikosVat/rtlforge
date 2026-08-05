"""R3-2v — candidate ROW ASSEMBLY + the ENGAGEMENT check. Pure Python, NO torch, NO transformers.

Everything about the candidate artifact that does not need a GPU lives here, so the WRITER
(sft/kaggle/kernel_r3_cand.py) and the READER (scripts/r3_cand_ingest.py) share ONE implementation
and the whole thing is testable inside the minimal R0 verifier image. A second implementation of the
row shape would be a second contract.

Contract: docs/specs/r3_cand_contract.md.

Constants are IMPORTED, never re-declared:
  K / SAMPLING_SEED / R3_SAMPLING_DECODE / _candidate_seed   <- sft.kaggle.kernel_r3 (the writer's
      own constants; sft/pref/validate_candidates.py already imports them the same way and runs in
      the gate, because kernel_r3's torch imports are all function-local)
  R3_ARM_LOAD_CONFIG                                          <- sft.r3_config (D56 single source)

THE ENGAGEMENT CHECK (D72) lives here rather than in the ingest because the KERNEL should be able to
say, on the run page, whether sampling engaged — before the operator spends a copy-back on an
artifact that cannot be graded. Thresholds are pre-registered in the contract section 7 and must not
be tuned to make an artifact pass.
"""
from __future__ import annotations

import json

from sft.kaggle.kernel_r3 import (
    K,
    R3_SAMPLING_DECODE,
    SAMPLING_SEED,
    _candidate_seed,
)
from sft.r3_config import R3_ARM_LOAD_CONFIG

# The RUN PATH discriminator. `path=cand` is what tells a candidate artifact from the arm's
# `path=arm` in both the rows and the banner; no staging-log token is ever required (contract §9).
CAND_PATH = "cand"

# Exactly the keys contract §2 lists. A SUPERSET of build_pairs_input_keys.
CAND_ROW_KEYS = ("prompt_id", "candidate_idx", "seed", "completion", "source", "family",
                 "run_id", "path", "decode", "load_config")

# The 11 provenance keys contract §6 enumerates, plus the tying `run_id` = 12 MEASURED keys. Named
# here so the WRITER (kernel_r3_cand._cand_env) and the READER (scripts/r3_cand_ingest.py) resolve
# ONE tuple. Identical to r3_screen_audit.ENV_KEYS — including `screen_n`, whose NAME is kept
# deliberately so the existing provenance_check reader does not fork (contract §6). The equality is
# pinned by a test rather than an import: r3_screen_audit is an OFFLINE eval module and must not be
# dragged into the Kaggle payload just to name eleven strings.
CAND_ENV_KEYS = ("torch", "transformers", "accelerate", "bitsandbytes", "tokenizers", "cuda",
                 "model_revision", "kaggle_kernel_slug", "run_started_utc", "screen_n",
                 "kernel_script")
CAND_ENV_KEYS_ALL = tuple(sorted(set(CAND_ENV_KEYS) | {"run_id"}))

# --- ENGAGEMENT (pre-registered, contract §7 / D72) -------------------------------------------
ENGAGE_MIN_DISTINCT = 2      # distinct completions a problem needs among its k samples
ENGAGE_MIN_FRAC = 0.90       # fraction of problems that must clear ENGAGE_MIN_DISTINCT
SAMPLING_NOT_ENGAGED = "SAMPLING_NOT_ENGAGED"


def cand_row(*, prompt_id: str, candidate_idx: int, completion: str, source: str, family: str,
             run_id: str, load_config: dict) -> dict:
    """One candidate row. `seed` is DERIVED (SAMPLING_SEED + candidate_idx) — never passed in, so a
    caller cannot stamp a seed the sampled band would reject (contract §2, bend 2)."""
    if not (0 <= candidate_idx < K):
        raise ValueError(f"candidate_idx {candidate_idx} out of range [0,{K})")
    return {
        "prompt_id": prompt_id,
        "candidate_idx": candidate_idx,
        "seed": _candidate_seed(candidate_idx),
        "completion": completion,
        "source": source,
        "family": family,
        "run_id": run_id,
        "path": CAND_PATH,
        "decode": dict(R3_SAMPLING_DECODE),
        "load_config": dict(load_config),
    }


def serialize(row: dict) -> str:
    """One JSONL line, sort_keys so a re-serialization is byte-stable."""
    return json.dumps(row, sort_keys=True)


def banner(*, run_id: str, n_rows: int, kernel_script: str) -> str:
    """The mode banner, in the SHAPE r3_screen_audit / the arm ingest already read: the leading
    `SCREEN_N=` field name is kept (it holds this run's row count) precisely so the banner does not
    fork into a second format — the same reason contract §6 keeps the `screen_n` env key name."""
    return (f"[mode] SCREEN_N={n_rows} path={CAND_PATH} kernel_script={kernel_script} "
            f"run_id={run_id}")


def distinct_counts(rows) -> dict[str, int]:
    """problem_id -> number of DISTINCT completions among its samples."""
    by_problem: dict[str, set] = {}
    for r in rows:
        by_problem.setdefault(r["prompt_id"], set()).add(r["completion"])
    return {pid: len(s) for pid, s in sorted(by_problem.items())}


def engagement(rows) -> dict:
    """Evidence the arm DIFFERS from base, computed BEFORE any verdict (D72).

    GATES on the fraction of problems with >= ENGAGE_MIN_DISTINCT distinct completions. REPORTS the
    global distinct-ratio and the per-problem counts — reported numbers never gate."""
    counts = distinct_counts(rows)
    n = len(counts)
    engaged = sum(1 for c in counts.values() if c >= ENGAGE_MIN_DISTINCT)
    frac = engaged / n if n else 0.0
    return {
        "n_problems": n,
        "n_engaged": engaged,
        "engaged_frac": round(frac, 6),
        "min_distinct_required": ENGAGE_MIN_DISTINCT,
        "min_engaged_frac": ENGAGE_MIN_FRAC,
        "distinct_ratio": round(sum(counts.values()) / (n * K), 6) if n else 0.0,
        "per_problem_distinct": counts,
        "ok": bool(n) and frac >= ENGAGE_MIN_FRAC,
        "gated_on": "engaged_frac only; distinct_ratio and per_problem_distinct are REPORTED",
    }


def engagement_failure(rep: dict) -> str:
    """The one-line operator message for a failed engagement check."""
    return (f"{SAMPLING_NOT_ENGAGED} — only {rep['n_engaged']}/{rep['n_problems']} problems "
            f"(={rep['engaged_frac']}) have >= {ENGAGE_MIN_DISTINCT} distinct completions among "
            f"k={K}; contract section 7 requires >= {ENGAGE_MIN_FRAC}. Sampling did not engage: "
            "this is the R3-2u failure mode (an 'arm' that re-executes the base), and it must not "
            "be graded past. Rerun with the sampled decode actually active.")


__all__ = ["CAND_ENV_KEYS", "CAND_ENV_KEYS_ALL", "CAND_PATH", "CAND_ROW_KEYS",
           "ENGAGE_MIN_DISTINCT", "ENGAGE_MIN_FRAC", "K",
           "R3_ARM_LOAD_CONFIG", "R3_SAMPLING_DECODE", "SAMPLING_NOT_ENGAGED", "SAMPLING_SEED",
           "banner", "cand_row", "distinct_counts", "engagement", "engagement_failure",
           "serialize"]
