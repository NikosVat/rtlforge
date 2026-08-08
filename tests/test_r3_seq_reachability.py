"""R3-3n — the seq-prefix REACHABILITY arithmetic, and the pre-registration that guards it.

The unit answers one question with numbers: can D87's remedy (MORE POOL SESSIONS, and nothing else)
ever complete a sequential family the 0.35 prefix currently omits? D101 fixed the two branches
before the arithmetic existed, so what these tests defend is that the arithmetic cannot quietly
become something else — that A is computed from the cap READ OUT OF SOURCE rather than a remembered
0.35, that the family rule is a proved partition rather than a convenient grouping, that the
boundaries agree with what R3-3m already recorded, that the branch is a pure function of the two
numbers the artifact prints, and that the script refuses to run at all without D101 on disk.

Pure Python — no bash subprocess, because bash is unresolvable in the R0 image (D62) and a
subprocess test would have added a skip.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from sft.pref import pool as poolmod

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import r3_seq_reachability as RE  # noqa: E402

ARTIFACT = ROOT / "sft/runs/r3_pairs/seq_reachability.union_None_pool_growth_01.json"

# R3-3m's recorded kept/dropped split at allowance 64 (docs/STATE.md, seq_provenance bd604041250f..).
# These are the numbers the boundaries must reproduce; they were measured before this unit existed.
R3_3M_SPLIT = {"counters": (29, 29), "edge": (35, 36), "fsm": (0, 86), "shift": (0, 25)}
R3_3M_ALLOWANCE = 64


@pytest.fixture(scope="module")
def artifact() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


# --- (a) A is monotone, and it is computed from the ast-read C ----------------

def test_allowance_is_monotone_and_reads_its_cap_from_source():
    cap, info = RE.read_cap()

    # the ast hop landed on the REAL constant, reached by an independent route (the import)
    assert cap == poolmod.TEMPLATED_SEQ_CAP
    assert info["declared_in"] == "sft/pref/pool.py"
    assert info["name"] == "TEMPLATED_SEQ_CAP"

    vals = [RE.allowance(n, cap) for n in range(0, 400)]
    assert all(b >= a for a, b in zip(vals, vals[1:])), "A(n) must be monotone non-decreasing"
    assert RE.allowance(119, cap) == 64 and RE.allowance(259, cap) == 139

    # NO HARDCODING: a cap that differs from source moves A. If A ignored its argument and used a
    # literal 0.35 internally, these would be equal.
    assert RE.allowance(119, cap / 2) != RE.allowance(119, cap)
    assert RE.allowance(119, 0.5) == 119                      # floor(1.0 * 119)

    # P likewise, and it is what bounds n_hard
    p, p_info = RE.read_prompt_cap()
    assert p == 4 and p_info["located_via"].startswith("ast")

    # min_n_orig is A's exact inverse — the "reported even when unreachable" column
    for boundary in (1, 29, 65, 151, 176, 500):
        n = RE.min_n_orig(boundary, cap)
        assert RE.allowance(n, cap) >= boundary
        assert n == 0 or RE.allowance(n - 1, cap) < boundary


# --- (b) the family rule partitions the pool exactly --------------------------

def test_family_rule_partitions_the_pool_and_a_fifth_family_fails():
    pool = poolmod.resolve_pool()
    tokens = RE.seq_tokens(pool)
    proof = RE.assert_partition(pool, tokens)

    assert sorted(tokens.values()) == sorted(RE.FAMILIES_ON_RECORD)
    counts = proof["pool_problems_per_family"]
    assert sum(counts.values()) == len(pool)                  # total: no id unassigned
    assert counts[RE.NON_SEQ_FAMILY] == sum(1 for p in pool if p["source"] == "original")
    # one family per id, by construction — assert it rather than assume it
    assert len({p["task_id"] for p in pool}) == len(pool)

    intruder = dict(pool[0])
    intruder.update({"task_id": "lfsr_galois_0000dead", "source": "templated_seq",
                     "family": "lfsr"})
    poisoned = pool + [intruder]
    with pytest.raises(SystemExit) as e:
        RE.assert_partition(poisoned, RE.seq_tokens(poisoned))
    assert "lfsr" in str(e.value)


# --- (c) the boundaries reproduce R3-3m's recorded split ----------------------

def test_boundaries_agree_with_r3_3m(artifact):
    order = artifact["pre_cap_seq_order"]
    assert order["allowance_applied"] == R3_3M_ALLOWANCE
    per = order["per_family"]
    assert sorted(per) == sorted(R3_3M_SPLIT)

    for fam, (kept, total) in R3_3M_SPLIT.items():
        assert (per[fam]["kept"], per[fam]["count"]) == (kept, total), fam
        assert per[fam]["dropped"] == total - kept

    # B_f is the CUMULATIVE position of the family's last pair in the pinned order, so the runs must
    # tile the 176 exactly and each boundary must be the running sum.
    runs = order["family_runs"]
    running = 0
    for r in runs:
        running += r["n"]
        assert r["cumulative_boundary_B_f"] == running == per[r["family"]]["B_f"], r["family"]
    assert running == order["n_pre_cap_seq_pairs"] == sum(t for _, t in R3_3M_SPLIT.values())

    # and the kept counts ARE the prefix of that order, not an independent grouping
    prev = 0
    for r in runs:
        assert per[r["family"]]["kept"] == max(0, min(r["n"], R3_3M_ALLOWANCE - prev))
        prev = r["cumulative_boundary_B_f"]
    cap, _ = RE.read_cap()
    assert RE.allowance(artifact["reachability"]["n_now"], cap) == R3_3M_ALLOWANCE


# --- (d) the branch is a pure function of (A(n_hard), {B_f}) ------------------

def test_branch_is_pure_and_flips_at_the_boundary(artifact):
    # both directions, exactly at the boundary, on synthetic inputs only
    assert RE.branch(151, {"fsm": 151}) == "G"
    assert RE.branch(150, {"fsm": 151}) == "T"
    assert RE.branch(151, {"fsm": 151, "shift": 176}) == "G"   # ONE absent family is enough
    assert RE.branch(150, {"fsm": 151, "shift": 176}) == "T"
    assert RE.branch(0, {}) == "T"                             # nothing absent -> nothing to grow
    assert RE.branch(10 ** 9, {"fsm": 151}) == "G"

    # it depends on NOTHING else: same inputs, same answer, whatever order they arrive in
    assert RE.branch(139, {"shift": 176, "fsm": 151}) == RE.branch(139, {"fsm": 151, "shift": 176})

    # and the recorded branch is what those two printed numbers imply
    r = artifact["reachability"]
    absent = {f: d["B_f"] for f, d in artifact["absent_families"].items()}
    assert artifact["branch"] == RE.branch(r["A_n_hard"], absent) == "T"
    assert r["n_hard"] == r["n_now"] + r["P"] * r["R_unpooled_original_problems"]


# --- (e) the script refuses without D101 --------------------------------------

def test_refuses_when_d101_is_absent(tmp_path):
    fixture = tmp_path / "DECISIONS.md"

    fixture.write_text("2026-08-07 | D100: the prefix is measured. | ... | ...\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        RE.require_d101(fixture)
    assert "D101" in str(e.value)

    fixture.write_text("2026-08-08 | D101 — a rule naming only BRANCH G.\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        RE.require_d101(fixture)
    assert "BRANCH T" in str(e.value)

    fixture.write_text("2026-08-08 | D101 — BRANCH G ... BRANCH T ...\n", encoding="utf-8")
    assert RE.require_d101(fixture) == "D101"

    # the real file satisfies it, which is why the artifact exists at all
    assert RE.require_d101() == "D101"
