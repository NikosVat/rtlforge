"""R3-2v STEP 3 — the GPU budget and the sha-pinned selection.

The cap decides how many problems a 9h session may sample. Getting it wrong in the optimistic
direction costs a whole session and leaves a partial artifact the ingest refuses, so the arithmetic
is asserted directly rather than trusted from a printed line."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_budget as BG  # noqa: E402

BUDGET = ROOT / "sft/runs/r3_cand/budget.json"
SELECTED = ROOT / "sft/data/r3_cand_selected_ids.json"


def test_ceiling_is_the_pre_registered_headroom():
    assert BG.SESSION_H == 9.0 and BG.HEADROOM_FACTOR == 0.75
    assert BG.BUDGET_CEILING_H == 6.75
    assert BG.K == 8 and BG.SAMPLING_OVERHEAD == 1.15


def test_pool_cap_matches_the_pre_registered_formula():
    s = BG.sec_per_completion()
    want = math.floor(BG.BUDGET_CEILING_H * 3600 / (BG.SAMPLING_OVERHEAD * BG.K * s))
    assert BG.pool_cap() == want


def test_projection_is_sequential_not_batched():
    """A batching gain is plausible but UNMEASURED, and an unmeasured gain must not buy pool size."""
    s = BG.sec_per_completion()
    assert BG.planned_seconds(10) == 10 * BG.K * BG.SAMPLING_OVERHEAD * s
    rep, _ = BG.budget()
    assert rep["batching_assumed"] is False


def test_selection_fits_the_ceiling_and_the_full_pool_does_not():
    rep, selected = BG.budget()
    assert rep["capped"] is True and rep["full_pool_planned_h"] > BG.BUDGET_CEILING_H
    assert len(selected) == rep["n_selected"] == rep["pool_cap"]
    assert BG.planned_seconds(len(selected)) <= BG.BUDGET_CEILING_H * 3600
    # one more problem would NOT fit — the cap is tight, not arbitrarily conservative
    assert BG.planned_seconds(len(selected) + 1) > BG.BUDGET_CEILING_H * 3600


def test_headroom_including_the_r2f_coschedule():
    rep, _ = BG.budget()
    assert rep["headroom_h"] == round(BG.SESSION_H - rep["planned_h"], 4)
    assert rep["headroom_h_after_r2f"] == round(
        BG.SESSION_H - rep["planned_h"] - BG.R2F_REEVAL_H, 4)
    assert rep["r2f_reeval_h"] == 1.4


def test_selection_is_deterministic_and_seeded_by_code():
    ids = sorted({p["task_id"] for p in BG._read_jsonl(BG.POOL)})
    a = BG.select_ids(ids, 10)
    b = BG.select_ids(list(reversed(ids)), 10)     # sorted first => file order cannot matter
    assert a == b
    assert BG.SELECTION_SEED == 20260806
    assert set(a) <= set(ids)


def test_committed_selection_matches_a_recomputation():
    rep, selected = BG.budget()
    on_disk = json.loads(SELECTED.read_text(encoding="utf-8"))
    assert on_disk["ids"] == selected
    assert on_disk["n_selected"] == len(selected)
    assert on_disk["selection_seed"] == BG.SELECTION_SEED
    assert on_disk["pool_sha256"] == rep["pool_sha256"]
    assert json.loads(BUDGET.read_text(encoding="utf-8")) == rep


def test_selected_ids_are_real_pool_ids_and_disjoint_from_eval():
    import r3_cand_overlap as OV
    ids = set(json.loads(SELECTED.read_text(encoding="utf-8"))["ids"])
    assert ids <= {p["task_id"] for p in BG._read_jsonl(BG.POOL)}
    assert not (ids & set(OV.eval_ids()))


def test_wall_clock_source_is_named_not_implied():
    """arm_env.json records no timing; the source must SAY where the number came from."""
    assert "RESULTS" in BG.ARM_WALL_SOURCE and "arm_env.json" in BG.ARM_WALL_SOURCE
    assert BG.N_ARM_COMPLETIONS == 197
