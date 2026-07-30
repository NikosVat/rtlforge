"""R3 STEP 5 — abstention probe host pieces: the decline affordance, the detector, and the
parallel-track summary that must NEVER fold abstention into the primary pass@1.
"""
from sft.eval import abstention_probe as A


def test_decline_prompt_adds_affordance_without_touching_original():
    p = "Write a module foo."
    dp = A.decline_prompt(p)
    assert dp.startswith(p) and A.DECLINE_TOKEN in dp     # frozen prompt preserved, affordance added


def test_is_abstention_detects_decline_only_without_rtl():
    assert A.is_abstention(f"{A.DECLINE_TOKEN}") is True
    # a decline token inside an actual answer is NOT an abstention
    assert A.is_abstention(f"{A.DECLINE_TOKEN}\n```verilog\nmodule m; endmodule\n```") is False
    assert A.is_abstention("```verilog\nmodule m; endmodule\n```") is False


def test_summary_keeps_abstention_off_the_primary_pass_at_1():
    results = [
        {"id": "a", "abstained": True, "functional_pass": False},
        {"id": "b", "abstained": False, "functional_pass": True},
        {"id": "c", "abstained": False, "functional_pass": False},
    ]
    s = A.summarize(results)
    assert s["n"] == 3 and s["abstained"] == 1 and s["attempted"] == 2
    # pass@1 is over ATTEMPTED (1/2), NOT over all 3 — abstention is not a failure here
    assert s["attempted_pass_at_1"] == 0.5
    assert "SECONDARY" in s["track"]
