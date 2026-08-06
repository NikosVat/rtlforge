"""R3-2y STEPS 2-3 — the completed candidate run, checked against the REAL artifacts.

Every other test in this repo runs on fixtures. This one does not: it reads
sft/data/r3_cand_preds.jsonl, the file the operator's two T4 sessions actually produced, and the
merge report that describes them. Fixtures prove the code is capable of catching a fault; only the
real rows say whether this run has one.

WHAT R3-2w-a PROVED AND WHAT IT DID NOT. R3-2w-a showed OFFLINE that the (problem, sample) -> seed
map is identical under 1 or 2 sessions, 656/656, because kernel_r3._candidate_seed is a pure function
of candidate_idx. That was a prediction about a run that did not exist yet. test_seed_map_* below
recomputes the same 656-entry map and compares it to the seeds that came BACK — the difference
between "the map cannot change" and "the map did not change".

THE SHARD-SWAP CHECK. scripts/r3_cand_merge._check_shard_shape already asserted, at merge time, that
the shard{i} INPUT file carried exactly its planned range. It did not — and could not — check the
MERGED file, which is what everything downstream reads. test_shard_id_ranges asserts, FOR THE FIRST
TIME, that the per-row shard_id/shard_run_id labels surviving in the merged artifact still partition
pool[0:41] / pool[41:82]. That is the check that catches two shard files hand-renamed into each
other's names AFTER a clean merge.

No GPU, no network, no regeneration, and nothing here writes to any artifact.
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_merge as MG  # noqa: E402
import r3_shard_plan as SP  # noqa: E402
from sft.kaggle import cand_rows as CR  # noqa: E402
from sft.kaggle.kernel_r3 import SAMPLING_SEED, _candidate_seed  # noqa: E402

PREDS = ROOT / "sft/data/r3_cand_preds.jsonl"
MERGE_REPORT = ROOT / "sft/runs/r3_cand/merge_report.json"
CAND_ENV = ROOT / "sft/runs/r3_cand/cand_env.json"

# The band pre-registered in the candidate contract: SAMPLING_SEED + candidate_idx, k=8.
BAND_LO, BAND_HI = SAMPLING_SEED, SAMPLING_SEED + CR.K

# The merged run_id the operator's merge derived. Pinned as a LITERAL so this test reproduces it
# from the shard ids rather than reading it out of the same file it is checking.
MERGED_RUN_ID = "merge:04fe4275-a079-5b72-96e9-09d5a9ef0144"
SHARD_RUN_IDS = ("69c297c9-6a00-4df3-a3f5-a5dd98c48693", "daefd1d7-2526-42a4-b667-81e0a2190d1c")


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    assert PREDS.exists(), f"{PREDS} is missing — this unit records an EXISTING run; do not regen"
    return [json.loads(ln) for ln in PREDS.read_text(encoding="utf-8").splitlines() if ln.strip()]


@pytest.fixture(scope="module")
def ids() -> list[str]:
    return SP.selected_ids()


# --- STEP 2: the seed map, confirmed against real rows ------------------------------------------

def test_row_count_and_shape(rows, ids):
    assert len(rows) == len(ids) * CR.K == 656
    assert {r["prompt_id"] for r in rows} == set(ids)


def test_seed_map_matches_prediction(rows, ids):
    """(a)+(b). Recompute the predicted 656-entry map from the REAL _candidate_seed and the pinned
    selection, then compare it to the seeds actually present. Anything below 656/656 prints every
    mismatching (problem_id, sample_idx, expected, observed)."""
    predicted = {(pid, i): _candidate_seed(i) for pid in ids for i in range(CR.K)}
    observed = {(r["prompt_id"], r["candidate_idx"]): r["seed"] for r in rows}
    assert len(predicted) == len(observed) == 656

    mismatches = [(pid, i, predicted[(pid, i)], observed.get((pid, i)))
                  for (pid, i) in sorted(predicted) if observed.get((pid, i)) != predicted[(pid, i)]]
    assert not mismatches, (
        f"SEED MAP MISMATCH {len(predicted) - len(mismatches)}/656 — "
        + "; ".join(f"{pid} sample {i}: expected {exp}, observed {obs}"
                    for pid, i, exp, obs in mismatches[:20]))


def test_every_observed_seed_is_inside_the_preregistered_band(rows):
    """(c). Band membership is asserted independently of the map: a seed could match a corrupted
    prediction and still be out of band if _candidate_seed itself were edited."""
    off = [(r["prompt_id"], r["candidate_idx"], r["seed"]) for r in rows
           if not (BAND_LO <= r["seed"] < BAND_HI)]
    assert not off, f"{len(off)} seed(s) outside [{BAND_LO},{BAND_HI}), first {off[:5]}"
    assert sorted({r["seed"] for r in rows}) == list(range(BAND_LO, BAND_HI))


def test_shard_id_ranges(rows, ids):
    """(d). THE SHARD-SWAP CHECK, asserted here for the first time against the MERGED artifact.
    shard0 rows may carry ONLY pool[0:41] ids and shard1 ONLY pool[41:82]."""
    plan = SP.build_plan(ids, 2)
    for p in plan:
        got = {r["prompt_id"] for r in rows if r["shard_id"] == p["id"]}
        want = set(p["prompt_ids"])
        lo, hi = p["pool_index_range"]
        assert got == want, (
            f"shard {p['id']} rows in the merged artifact do not match pool[{lo}:{hi}]: "
            f"{len(got - want)} foreign {sorted(got - want)[:5]}, "
            f"{len(want - got)} absent {sorted(want - got)[:5]} — consistent with the two shard "
            "files having been renamed into each other's names")
        assert sum(1 for r in rows if r["shard_id"] == p["id"]) == p["n_completions"]


def test_shard_run_id_agrees_with_shard_id(rows):
    """The label and the session identity must not disagree: shard_id is derived from shard_run_id
    at merge time, so a row carrying one shard's id and the other's run_id is corruption."""
    pairs = {(r["shard_id"], r["shard_run_id"]) for r in rows}
    assert len(pairs) == 2, f"expected exactly 2 (shard_id, shard_run_id) pairs, got {sorted(pairs)}"
    assert {rid for _, rid in pairs} == set(SHARD_RUN_IDS)


def test_every_row_carries_the_merged_run_id(rows):
    assert {r["run_id"] for r in rows} == {MERGED_RUN_ID}


# --- STEP 3: the merge id, reproduced -----------------------------------------------------------

def test_merged_run_id_reproduces(rows):
    """(a). Recompute the derived id independently of the merge report."""
    recomputed = MG.merged_run_id(list(SHARD_RUN_IDS))
    key = "r3-cand-merge|" + "|".join(sorted(SHARD_RUN_IDS))
    by_hand = "merge:" + str(uuid.uuid5(uuid.NAMESPACE_URL, key))
    assert recomputed == by_hand == MERGED_RUN_ID


def test_merged_run_id_is_order_independent():
    """(a). The D77 order-independence claim: reversing the inputs must not move the id."""
    assert MG.merged_run_id(list(SHARD_RUN_IDS)) == MG.merged_run_id(list(reversed(SHARD_RUN_IDS)))


def test_merge_report_shard_ids_are_the_ones_recomputed_from():
    report = json.loads(MERGE_REPORT.read_text(encoding="utf-8"))
    assert tuple(s["run_id"] for s in report["shards"]) == SHARD_RUN_IDS
    assert report["merged"]["run_id"] == MERGED_RUN_ID


# --- STEP 3b: the parity gap, named precisely ---------------------------------------------------

# The 3 measured env keys parity does NOT compare, and why. Two MUST differ across two honest
# sessions; one is a per-shard count the merge replaces with a sum rather than an equality.
PARITY_EXCLUDED = {
    "run_id": "per-session by construction — two sessions produce two uuid4s, which is the whole "
              "reason the merged id is a derived uuid5 of them",
    "run_started_utc": "per-session by construction — two sessions start at different wall-clock "
                       "times; the merged env carries min() of the two",
    "screen_n": "a per-shard ROW COUNT, not a stack property. The merge replaces it with the sum "
                "(656) and enforces the count structurally instead, via _check_shard_shape's exact "
                "n_problems x k assertion per shard",
}


def test_the_parity_gap_is_exactly_these_three_keys():
    """(b). 12 measured env keys, 9 parity-checked. Pins WHICH 3 are excluded so a future key can
    neither be dropped from parity nor added to it without this failing."""
    measured = set(CR.CAND_ENV_KEYS_ALL)
    assert len(measured) == 12
    checked = set(MG.ENV_PARITY_KEYS)
    assert len(checked) == 9
    assert checked <= measured
    assert measured - checked == set(PARITY_EXCLUDED)


def test_excluded_keys_that_must_differ_actually_do():
    """(b). Not a re-statement of the exclusion rule — a reading of the two real shard env blocks."""
    env = json.loads(CAND_ENV.read_text(encoding="utf-8"))
    shard_env = env["shard_env"]
    assert len(shard_env) == 2
    for key in ("run_id", "run_started_utc"):
        vals = [e[key] for e in shard_env]
        assert len(set(vals)) == 2, f"{key} is identical across shards ({vals}) — two sessions " \
                                    "cannot share one; this artifact is one session copied twice"
    assert [e["screen_n"] for e in shard_env] == [328, 328]
    assert env["screen_n"] == 656


def test_parity_checked_keys_actually_match_in_the_real_env():
    env = json.loads(CAND_ENV.read_text(encoding="utf-8"))
    for key in MG.ENV_PARITY_KEYS:
        vals = [e[key] for e in env["shard_env"]]
        assert len(set(vals)) == 1, f"{key} differs across shards: {vals}"
        assert env[key] == vals[0], f"merged env {key}={env[key]!r} != the shards' {vals[0]!r}"
