"""Resolve the self-authored TRAINING task pool and guard its disjointness.

The training split is authored in a LATER unit (R2c). Right now it is EMPTY by
design: resolve_train_pool() raises EmptyTrainPool until a train corpus exists.
The disjointness guard is the safety net that keeps training tasks from ever
overlapping the held-out (12) or public/VerilogEval (155) EVAL splits — by id
AND by R2a's normalized 8-gram spec/RTL overlap (eval.contamination.max_overlap).
"""
from __future__ import annotations

from pathlib import Path

from bake.gen import load_tasks
from eval.contamination import max_overlap

ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "eval" / "tasks" / "train.jsonl"      # authored in R2c
HELDOUT_PATH = ROOT / "eval" / "tasks" / "held_out.jsonl"
PUBLIC_PATH = ROOT / "eval" / "tasks" / "public.jsonl"

# Max 8-gram overlap a training task may share with any eval task. 0 = none.
OVERLAP_CEILING = 0.0


class EmptyTrainPool(RuntimeError):
    """No self-authored training corpus exists yet (expected before R2c)."""


def _load(path) -> list[dict]:
    return load_tasks(path) if Path(path).exists() else []


def guard_disjoint(train: list[dict], heldout: list[dict], public: list[dict]) -> None:
    """Assert train is disjoint from held-out ∪ public by id AND 8-gram overlap.

    Raises AssertionError on any id clash or overlap > OVERLAP_CEILING.
    """
    train_ids = {t["id"] for t in train}
    eval_ids = {t["id"] for t in heldout} | {t["id"] for t in public}
    clash = train_ids & eval_ids
    if clash:
        raise AssertionError(f"train ∩ eval ids != ∅: {sorted(clash)}")
    ov = max_overlap(train, list(heldout) + list(public))
    if ov > OVERLAP_CEILING:
        raise AssertionError(f"train/eval 8-gram overlap {ov:.3f} > {OVERLAP_CEILING}")


def resolve_train_pool(train_path=TRAIN_PATH, heldout_path=HELDOUT_PATH,
                       public_path=PUBLIC_PATH) -> list[dict]:
    """Return the guarded list of TRAINING tasks (split forced to 'train').

    load_tasks tags split by filename, so a train.jsonl would be mislabelled
    'public' — re-tag it here. Raises EmptyTrainPool if the corpus is missing or
    empty; otherwise asserts disjointness before returning.
    """
    train = _load(train_path)
    for t in train:
        t["split"] = "train"
    if not train:
        raise EmptyTrainPool(f"no training corpus yet: {train_path}")
    guard_disjoint(train, _load(heldout_path), _load(public_path))
    return train
