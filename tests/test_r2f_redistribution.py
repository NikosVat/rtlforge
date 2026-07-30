"""R2f STEP 2 redistribution — the transition matrix must reconcile and stay locked.

Host-only (reads committed grade JSONs). The redistribution table is the paper's
central claim, so a silent data/logic drift must fail here. Checks (a) the transition
matrix is internally consistent (rows sum to n; base/r2f pass counts reconstruct), (b)
the headline both_fail split (+10/0 vs 3/10) is exactly as reported, (c) the named
regressions match (7 non-seq + held xnor2; W4 net = 3).
"""
from sft.eval import r2f_redistribution as R


def _consistent(t):
    assert t["fixed"] + t["broken"] + t["unchanged_pass"] + t["unchanged_fail"] == t["n"]
    assert t["net"] == t["fixed"] - t["broken"]


def test_public_matrix_reconciles(tmp_path):
    rep = R.run(str(tmp_path / "r.json"))
    m = rep["transition_matrix_public"]
    _consistent(m)
    assert m == {"fixed": 13, "broken": 10, "unchanged_pass": 49,
                 "unchanged_fail": 83, "n": 155, "net": 3}
    # base pass = 59 = unchanged_pass + broken; r2f pass = 62 = unchanged_pass + fixed
    assert m["unchanged_pass"] + m["broken"] == 59
    assert m["unchanged_pass"] + m["fixed"] == 62
    # group rows sum back to the whole
    g = rep["by_group"]
    assert sum(t["n"] for t in g.values()) == 155
    assert sum(t["fixed"] for t in g.values()) == 13
    assert sum(t["broken"] for t in g.values()) == 10
    for t in g.values():
        _consistent(t)


def test_both_fail_split_locked(tmp_path):
    rep = R.run(str(tmp_path / "r.json"))
    bf = rep["by_both_fail"]
    assert bf["in_both_fail_91"]["fixed"] == 10 and bf["in_both_fail_91"]["broken"] == 0
    assert bf["not_both_fail_64"]["fixed"] == 3 and bf["not_both_fail_64"]["broken"] == 10


def test_named_regressions_locked(tmp_path):
    rep = R.run(str(tmp_path / "r.json"))
    reg = rep["regressions_named"]
    nonseq = [d["id"] for d in reg["nonseq_public_broken"]]
    assert nonseq == ["Prob008_m2014_q4h", "Prob030_popcount255", "Prob036_ringer",
                      "Prob050_kmap1", "Prob097_mux9to1v", "Prob126_circuit6",
                      "Prob131_mt2015_q4"]
    assert [d["id"] for d in reg["heldout_broken"]] == ["xnor2"]
    assert len(reg["nonseq_public_fixed_offsetting"]) == 4
    # W4 net = 7 broken - 4 fixed = 3 (matches the pre-registered verdict)
    assert "net regression = 3" in reg["w4_net_note"]


def test_seq_x_both_fail_2x2_reconciles(tmp_path):
    """STEP 0 presentation fix: the cross-cutting 2x2 must reconcile to the reported
    totals (13/10/+3) and its non_sequential row net must equal W4's -3."""
    rep = R.run(str(tmp_path / "r.json"))
    sx = rep["seq_x_both_fail"]
    rec = sx["reconciliation"]
    assert rec["ok"], f"2x2 does not reconcile — FLAG: {rec}"
    assert (rec["sum_fixed"], rec["sum_broken"], rec["sum_net"], rec["sum_n"]) == (13, 10, 3, 155)
    assert rec["nonseq_row_net"] == -3   # = W4 nonseq_regression 3
    t = sx["table"]
    # the both_fail COLUMN is +10/0 (seq 7 + non-seq 3 fixed, 0 broken) — reconciles the
    # `in_both_fail +10` line; the not_both_fail COLUMN is 3 fixed / 10 broken (net -7).
    inbf = [t[r]["in_both_fail"] for r in ("sequential", "non_sequential")]
    notbf = [t[r]["not_both_fail"] for r in ("sequential", "non_sequential")]
    assert sum(c["fixed"] for c in inbf) == 10 and sum(c["broken"] for c in inbf) == 0
    assert sum(c["fixed"] for c in notbf) == 3 and sum(c["broken"] for c in notbf) == 10
    # every cell is internally consistent and base_pass in a both_fail cell is 0 by defn
    for c in inbf + notbf:
        _consistent(c)
        assert c["base_pass"] == c["unchanged_pass"] + c["broken"]
    for c in inbf:
        assert c["base_pass"] == 0   # base fails all of both_fail by construction


def test_abstention_and_synthesis_reported(tmp_path):
    rep = R.run(str(tmp_path / "r.json"))
    # abstention is a measured feature: neither model abstained (0/155)
    assert rep["abstention"]["overall"]["base"]["abstained"] == 0
    assert rep["abstention"]["overall"]["r2f"]["abstained"] == 0
    assert rep["latches_inferred"] == {"base": 7, "r2f": 8}
    assert rep["synthesizes"] == {"base": 143, "r2f": 146}


def test_markdown_written(tmp_path):
    out = tmp_path / "r.json"
    R.run(str(out))
    md = out.with_suffix(".md").read_text(encoding="utf-8")
    assert "transition matrix" in md and "in_both_fail_91" in md
