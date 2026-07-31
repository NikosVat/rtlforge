"""R3-2c STEP 1 — the per-candidate seed must be POSITION-INDEPENDENT: a pure function of
(prompt_id, candidate_idx), never of generation order. This is the prerequisite that makes
sharding and resume sound — the seed a candidate carries is identical whether its prompt is
generated first, last, in a shard, or alone. Host-only; part of the offline docker gate.
"""
from sft.kaggle import kernel_r3 as K


def _seed_map(pool):
    """The (prompt_id, candidate_idx) -> seed map the kernel would write for `pool`.
    Mirrors kernel_r3._generate_to_file: each row's seed is _candidate_seed(idx)."""
    return {(p["task_id"], idx): K._candidate_seed(idx) for p in pool for idx in range(K.K)}


def test_candidate_seed_is_exact_and_banded():
    for idx in range(K.K):
        assert K._candidate_seed(idx) == K.SAMPLING_SEED + idx
        assert K.SAMPLING_SEED <= K._candidate_seed(idx) < K.SAMPLING_SEED + K.K
    # pure function of idx alone: repeated calls are identical
    assert K._candidate_seed(3) == K._candidate_seed(3)


def test_seed_independent_of_prompt_order():
    pool = [{"task_id": t} for t in ("cnt4", "and2", "mux2", "fsm_x")]
    first = _seed_map(pool)
    last = _seed_map(list(reversed(pool)))
    alone = _seed_map([{"task_id": "mux2"}])
    assert first == last                               # reordering changes nothing
    for idx in range(K.K):                             # a prompt generated ALONE gets same seeds
        assert alone[("mux2", idx)] == first[("mux2", idx)]


def test_sharding_preserves_every_seed():
    pool = [{"task_id": t} for t in ("cnt4", "and2", "mux2", "fsm_x", "reg8", "xor3")]
    whole = _seed_map(pool)
    n = 3
    union = {}
    for i in range(n):
        union.update(_seed_map(K._shard_pool(pool, (i, n))))
    assert union == whole    # every (prompt_id, idx) seed survives the shard partition unchanged
