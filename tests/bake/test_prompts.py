"""Prompt build + RTL extraction. No tools, no GPU, no model."""
from bake.prompts import build_prompt, extract_rtl


def test_build_prompt_carries_spec_and_dut():
    problem = {"id": "add4", "dut_top": "add4", "prompt": "Design a 4-bit adder."}
    msgs = build_prompt(problem)
    assert [m["role"] for m in msgs] == ["system", "user"]
    joined = msgs[0]["content"] + msgs[1]["content"]
    assert "Design a 4-bit adder." in joined  # the spec
    assert "add4" in msgs[1]["content"]        # the required module interface


def test_extract_rtl_fenced_block():
    rtl, abstained = extract_rtl("Sure:\n```verilog\nmodule m; endmodule\n```\n")
    assert abstained is False
    assert "module m" in rtl


def test_extract_rtl_abstain():
    assert extract_rtl("ABSTAIN") == (None, True)
    assert extract_rtl("  ABSTAIN\n") == (None, True)


def test_extract_rtl_prose_is_failure_not_abstain():
    # No code, not the abstain token -> malformed = a failure, NOT an abstention.
    assert extract_rtl("I would use a multiplexer here.") == (None, False)


def test_extract_rtl_takes_last_block():
    text = "```verilog\nfirst\n```\nthen\n```verilog\nsecond\n```"
    rtl, _ = extract_rtl(text)
    assert "second" in rtl and "first" not in rtl
