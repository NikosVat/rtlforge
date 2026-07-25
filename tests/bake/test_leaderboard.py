"""Leaderboard assembly + contamination-gap flag. No tools, no GPU."""
from bake.leaderboard import build_leaderboard, format_leaderboard


def _summary(pub_pass, held_pass, cov=1.0, synth=1.0, latch=0.0):
    def block(p):
        return {"n": 10, "pass_at_1": p, "overall_pass": p,
                "coverage": cov, "synth_clean_rate": synth, "latch_rate": latch}
    return {"public": block(pub_pass), "held_out": block(held_pass)}


def test_rows_and_gap_arithmetic():
    summaries = {
        "clean":   _summary(0.50, 0.48),   # gap 0.02
        "leaky":   _summary(0.90, 0.40),   # gap 0.50 -> flagged
        "best":    _summary(0.62, 0.60),   # gap 0.02, highest held-out
    }
    board = build_leaderboard(summaries)

    assert len(board["rows"]) == 3
    # sorted by held-out pass@1, best first
    assert [r["model"] for r in board["rows"]] == ["best", "clean", "leaky"]
    # gap == public - held
    by_model = {r["model"]: r for r in board["rows"]}
    assert abs(by_model["leaky"]["gap"] - 0.50) < 1e-9
    assert abs(by_model["clean"]["gap"] - 0.02) < 1e-9


def test_large_gap_is_flagged():
    board = build_leaderboard({"leaky": _summary(0.90, 0.40),
                               "clean": _summary(0.50, 0.48)})
    assert any("leaky" in n for n in board["notes"])
    assert not any("clean" in n for n in board["notes"])
    assert "leaky" in format_leaderboard(board)  # notes surface in the printed table
