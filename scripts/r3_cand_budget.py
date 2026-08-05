#!/usr/bin/env python3
"""R3-2v STEP 3 — GPU BUDGET for the sampled candidate run. Decides the pool cap BEFORE the session.

kernel_r3._budget_probe already aborts a running session that will not fit. That is the wrong end of
the problem for a k=8 sampled run: 350 prompts x 8 samples is ~28h of T4 and the abort would come
after the operator has already burned a session. So the cap is computed OFFLINE, from measured
wall-clock, and the id selection is pinned to bytes before anything is pushed.

MEASURED INPUT. The arm's own wall clock was never recorded — arm_env.json carries the 12 provenance
keys and no timing, and arm_banner.txt is one line. The measured number on record for the SAME path
(kernel_r3_baseline._run_leg, 4-bit NF4 under R3_ARM_LOAD_CONFIG, greedy, 197 leg-A tasks) is Leg
A's realized throughput in docs/RESULTS.md: 6270.6s / 197 = 31.8 s/cand. That is what is used, and
ARM_WALL_SOURCE says so rather than implying a measurement that does not exist.

CONSERVATIVE BY CONSTRUCTION. The projection assumes SEQUENTIAL cost per completion even though the
kernel may use num_return_sequences: a batching gain is plausible but UNMEASURED, and an unmeasured
gain must not buy pool size. SAMPLING_OVERHEAD=1.15 is charged on top for sampled-decode overhead.

SELECTION is a deterministic code-seeded shuffle (SELECTION_SEED literal below, D40) over the
lexicographically sorted pool ids — so the selection is reproducible from the pool file alone, and
it is sha-pinned by scripts/r3_cand_protocol.py.

    python scripts/r3_cand_budget.py --write
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

POOL = ROOT / "sft/data/r3_prompt_pool.jsonl"
BUDGET_OUT = ROOT / "sft/runs/r3_cand/budget.json"
SELECTED_OUT = ROOT / "sft/data/r3_cand_selected_ids.json"

# --- measured (see the module docstring; NOT a guess, and NOT the arm's own clock) -------------
ARM_WALL_S = 6270.6
N_ARM_COMPLETIONS = 197
ARM_WALL_SOURCE = ("docs/RESULTS.md R3-2d leg-A `[realized]` line (6270.6s / 197 = 31.8 s/cand) — "
                   "SAME kernel path, load config and decode as the arm. arm_env.json and "
                   "arm_banner.txt record NO wall clock, so the arm's own timing does not exist.")

# --- pre-registered budget constants ----------------------------------------------------------
K = 8                      # samples per problem
SAMPLING_OVERHEAD = 1.15   # sampled-decode overhead charged on top of greedy s/completion
SESSION_H = 9.0            # the GEN_BUDGET_HOURS session envelope (kernel_r3.GEN_BUDGET_HOURS)
HEADROOM_FACTOR = 0.75
BUDGET_CEILING_H = SESSION_H * HEADROOM_FACTOR      # 6.75h
R2F_REEVAL_H = 1.4         # D54/D55 within-dtype recompute; MAY co-schedule — not scheduled here
SELECTION_SEED = 20260806  # code literal (D40); never an env var, never a CLI flag


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sec_per_completion() -> float:
    return ARM_WALL_S / N_ARM_COMPLETIONS


def planned_seconds(n_selected: int, *, s_per: float | None = None) -> float:
    """CONSERVATIVE sequential projection: n * k * overhead * s/completion."""
    return n_selected * K * SAMPLING_OVERHEAD * (sec_per_completion() if s_per is None else s_per)


def pool_cap(*, s_per: float | None = None) -> int:
    """The largest problem count whose projection fits BUDGET_CEILING_H."""
    per_problem = K * SAMPLING_OVERHEAD * (sec_per_completion() if s_per is None else s_per)
    return int(math.floor(BUDGET_CEILING_H * 3600.0 / per_problem))


def select_ids(ids, n: int) -> list[str]:
    """First n ids of a deterministic SELECTION_SEED shuffle over the SORTED pool ids.

    Sorted first so the shuffle does not inherit file order — a re-serialized pool with the same
    ids must select the same problems."""
    order = sorted(ids)
    random.Random(SELECTION_SEED).shuffle(order)
    return order[:n]


def budget() -> tuple[dict, list[str]]:
    ids = sorted({p["task_id"] for p in _read_jsonl(POOL)})
    s_per = sec_per_completion()
    cap = pool_cap()
    full_h = planned_seconds(len(ids)) / 3600.0
    capped = full_h > BUDGET_CEILING_H
    n_sel = min(cap, len(ids)) if capped else len(ids)
    selected = select_ids(ids, n_sel) if capped else ids
    planned_h = planned_seconds(n_sel) / 3600.0
    rep = {
        "arm_wall_s": ARM_WALL_S,
        "arm_wall_source": ARM_WALL_SOURCE,
        "n_arm_completions": N_ARM_COMPLETIONS,
        "sec_per_completion": round(s_per, 4),
        "k": K,
        "sampling_overhead": SAMPLING_OVERHEAD,
        "batching_assumed": False,
        "batching_note": "CONSERVATIVE SEQUENTIAL cost even if the kernel uses "
                         "num_return_sequences — a measured batching gain is not yet evidence.",
        "session_h": SESSION_H,
        "headroom_factor": HEADROOM_FACTOR,
        "budget_ceiling_h": BUDGET_CEILING_H,
        "pool_n": len(ids),
        "full_pool_planned_h": round(full_h, 4),
        "capped": capped,
        "pool_cap": cap,
        "n_selected": n_sel,
        "planned_completions": n_sel * K,
        "planned_h": round(planned_h, 4),
        "headroom_h": round(SESSION_H - planned_h, 4),
        "r2f_reeval_h": R2F_REEVAL_H,
        "headroom_h_after_r2f": round(SESSION_H - planned_h - R2F_REEVAL_H, 4),
        "r2f_note": "R2f re-eval MAY co-schedule in the same session; this unit computes the "
                    "headroom and does NOT schedule it (R2f stays UNRUN, D54).",
        "selection_seed": SELECTION_SEED,
        "pool_sha256": _sha256_file(POOL),
    }
    return rep, selected


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3-2 candidate-run GPU budget + pool cap")
    ap.add_argument("--write", action="store_true",
                    help="write budget.json + r3_cand_selected_ids.json")
    args = ap.parse_args(argv)

    rep, selected = budget()
    sel = {"selection_seed": SELECTION_SEED, "n_selected": len(selected),
           "pool_sha256": rep["pool_sha256"], "ids": selected}
    if args.write:
        BUDGET_OUT.parent.mkdir(parents=True, exist_ok=True)
        BUDGET_OUT.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n",
                              encoding="utf-8", newline="\n")
        SELECTED_OUT.parent.mkdir(parents=True, exist_ok=True)
        SELECTED_OUT.write_text(json.dumps(sel, indent=2, sort_keys=True) + "\n",
                                encoding="utf-8", newline="\n")
    print(f"s/completion={rep['sec_per_completion']} (measured, {N_ARM_COMPLETIONS}-row leg A)")
    print(f"full pool {rep['pool_n']} x k={K} -> {rep['full_pool_planned_h']}h "
          f"vs ceiling {BUDGET_CEILING_H}h -> capped={rep['capped']}")
    print(f"POOL_CAP={rep['pool_cap']} n_selected={rep['n_selected']} "
          f"({rep['planned_completions']} completions) planned={rep['planned_h']}h")
    print(f"headroom={rep['headroom_h']}h  after R2f (~{R2F_REEVAL_H}h)="
          f"{rep['headroom_h_after_r2f']}h")
    if args.write:
        print(f"  wrote {BUDGET_OUT.relative_to(ROOT).as_posix()} + "
              f"{SELECTED_OUT.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
