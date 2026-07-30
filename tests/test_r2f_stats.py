"""R2f STEP 1 stats — fixed-seed reproducibility + known-answer McNemar checks.

Host-only (no verifier): the module reads committed grade JSONs and uses stdlib only.
Locks (a) the exact-McNemar implementation against hand-computed b/c cases, (b) the
paired bootstrap's determinism under the pinned seed, and (c) the headline discordant
counts on the real R2f data so a silent data/logic drift is caught.
"""
import json
from pathlib import Path

from sft.eval import r2f_stats as S

ROOT = Path(__file__).resolve().parents[1]


# --- (a) known-answer McNemar (hand-computed binomial two-sided) --------------
def test_mcnemar_known_answers():
    # b=10,c=0 -> n=10, 2*C(10,0)/2^10 = 2/1024
    assert S.mcnemar_exact(10, 0)["p_two_sided"] == 2 / 1024
    # b=8,c=2 -> 2*(1+10+45)/1024 = 112/1024
    assert S.mcnemar_exact(8, 2)["p_two_sided"] == 112 / 1024
    # b=3,c=0 -> 2*C(3,0)/2^3 = 2/8
    assert S.mcnemar_exact(3, 0)["p_two_sided"] == 0.25
    # perfectly balanced -> capped at 1.0
    assert S.mcnemar_exact(5, 5)["p_two_sided"] == 1.0
    # no discordant pairs -> undefined difference -> p=1.0
    assert S.mcnemar_exact(0, 0)["p_two_sided"] == 1.0
    # a single discordant pair can never be significant
    assert S.mcnemar_exact(1, 0)["p_two_sided"] == 1.0


def test_mcnemar_symmetric_and_fields():
    for b, c in [(10, 0), (7, 3), (0, 4)]:
        assert S.mcnemar_exact(b, c)["p_two_sided"] == S.mcnemar_exact(c, b)["p_two_sided"]
    r = S.mcnemar_exact(13, 10)
    assert r["b_fixed"] == 13 and r["c_broken"] == 10
    assert r["n_discordant"] == 23 and r["net"] == 3


# --- (b) bootstrap determinism + exact point estimate ------------------------
def test_bootstrap_is_seed_reproducible():
    pairs = [(False, True)] * 3 + [(True, True)] * 2   # 3 fixed, 2 stable
    a = S.bootstrap_delta_ci(pairs, seed=S.SEED)
    b = S.bootstrap_delta_ci(pairs, seed=S.SEED)
    assert a == b                              # same seed -> byte-identical CI
    assert a["delta"] == 0.6                   # (5-2)/5 point estimate is exact
    assert a["lo"] <= a["delta"] <= a["hi"]
    # a different seed generally moves the interval endpoints
    assert S.bootstrap_delta_ci(pairs, seed=S.SEED + 1) != a


def test_bootstrap_empty():
    assert S.bootstrap_delta_ci([])["delta"] == 0.0


# --- (c) headline numbers on the real committed data -------------------------
def test_run_reproducible_and_headline_locked(tmp_path):
    out_a, out_b = tmp_path / "a.json", tmp_path / "b.json"
    rep = S.run(str(out_a))
    S.run(str(out_b))
    assert out_a.read_bytes() == out_b.read_bytes(), "stats output not reproducible"

    # public: base 59 -> r2f 62, discordant 13 fixed / 10 broken, net +3
    pub = rep["public"]
    assert (pub["base_pass"], pub["r2f_pass"]) == (59, 62)
    assert (pub["mcnemar"]["b_fixed"], pub["mcnemar"]["c_broken"]) == (13, 10)
    # both_fail-91: base fails all by construction -> c must be 0; b=10 fixed
    bf = rep["both_fail_91"]
    assert bf["n_problems"] == 91 and bf["base_pass"] == 0
    assert (bf["mcnemar"]["b_fixed"], bf["mcnemar"]["c_broken"]) == (10, 0)
    # the finding: net is noise, targeted is signal
    assert rep["conclusion"]["net_public_gain_distinguishable_from_noise"] is False
    assert rep["conclusion"]["targeted_both_fail_gain_distinguishable_from_noise"] is True


def test_written_json_is_sorted_and_loads(tmp_path):
    out = tmp_path / "s.json"
    S.run(str(out))
    txt = out.read_text(encoding="utf-8")
    assert json.loads(txt)["seed"] == 20260729
    assert txt == json.dumps(json.loads(txt), indent=2, sort_keys=True) + "\n"
