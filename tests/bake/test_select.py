"""Selection rule + contamination flag, including the exact boundaries. No tools."""
from bake.leaderboard import build_leaderboard
from bake.select import select_base


def _summary(pub, held):
    def block(p):
        return {"n": 12, "pass_at_1": p, "overall_pass": p,
                "coverage": 1.0, "synth_clean_rate": 1.0, "latch_rate": 0.0}
    return {"public": block(pub), "held_out": block(held)}


def test_tie_within_003_picks_smaller_model():
    # 7b tops held-out; 1.5b is exactly 0.03 behind (boundary) -> smaller wins.
    summaries = {
        "qwen2.5-coder-7b":   _summary(0.50, 0.50),
        "qwen2.5-coder-3b":   _summary(0.50, 0.40),
        "qwen2.5-coder-1.5b": _summary(0.50, 0.47),  # 0.50 - 0.47 == 0.03 -> tie
    }
    assert select_base(summaries) == "qwen2.5-coder-1.5b"


def test_beyond_003_is_not_a_tie():
    # 1.5b is 0.04 behind -> not a candidate; the top model is kept.
    summaries = {
        "qwen2.5-coder-7b":   _summary(0.50, 0.50),
        "qwen2.5-coder-1.5b": _summary(0.50, 0.46),  # delta 0.04 > 0.03
    }
    assert select_base(summaries) == "qwen2.5-coder-7b"


def test_middle_model_wins_tie_when_smaller_is_far():
    # 7b tops; 3b within 0.03; 1.5b far behind -> 3b (the smaller of the tied pair).
    summaries = {
        "qwen2.5-coder-7b":   _summary(0.50, 0.50),
        "qwen2.5-coder-3b":   _summary(0.50, 0.48),  # tie
        "qwen2.5-coder-1.5b": _summary(0.50, 0.20),  # far
    }
    assert select_base(summaries) == "qwen2.5-coder-3b"


def test_gap_flag_boundary():
    # gap exactly 0.15 is NOT flagged; a gap above 0.15 IS flagged.
    board = build_leaderboard({
        "at_boundary": _summary(0.60, 0.45),   # gap 0.15 -> clean
        "over":        _summary(0.80, 0.45),   # gap 0.35 -> flagged
    })
    flagged = " ".join(board["notes"])
    assert "over" in flagged
    assert "at_boundary" not in flagged
