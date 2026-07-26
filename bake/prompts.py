"""Prompt construction + RTL extraction. Pure stdlib, no model imports."""
from __future__ import annotations

import re

_VERILOG_BLOCK = re.compile(r"```verilog\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

SYSTEM_MSG = (
    "Write synthesizable Verilog-2005 for the spec. Return ONLY one ```verilog "
    "fenced code block. If you cannot, reply with exactly: ABSTAIN."
)


def build_prompt(problem: dict) -> list[dict]:
    """Chat messages for one problem: a system instruction + the spec/interface."""
    user = (
        f"{problem['prompt']}\n\n"
        f"Implement a module named `{problem['dut_top']}` with exactly the "
        f"interface described above (the testbench instantiates it by that name)."
    )
    return [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": user},
    ]


def wrap_rtl(rtl: str) -> str:
    """Inverse of extract_rtl: fence raw RTL as the model's ```verilog reply.

    Kept next to extract_rtl so the two can never drift: extract_rtl(wrap_rtl(r))
    == r for any r without leading/trailing newlines (the corpus completions).
    """
    return f"```verilog\n{rtl}\n```"


def extract_rtl(text: str) -> tuple[str | None, bool]:
    """(rtl, abstained) from a model reply.

    - Last ```verilog ...``` block -> (rtl, False).
    - No code block and stripped text == "ABSTAIN" -> (None, True).
    - No code block, not an abstention (prose/malformed) -> (None, False):
      a failure, not an abstention.
    """
    blocks = _VERILOG_BLOCK.findall(text or "")
    if blocks:
        return blocks[-1].strip("\n"), False
    if (text or "").strip() == "ABSTAIN":
        return None, True
    return None, False
