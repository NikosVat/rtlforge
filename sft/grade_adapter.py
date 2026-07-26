"""Thin adapter over the R1 grader so the SFT pipeline reuses ONE verifier path.

grade_completion() runs a completion through eval.harness.grade_problem (which drives
the R0 verifier inside rtlforge-verifier:r0) and returns just the 5-signal ladder.
No verifier logic is duplicated here — this only reshapes the return value.
"""
from __future__ import annotations

from eval.harness import SIGNAL_NAMES, grade_problem


def grade_completion(task: dict, completion: str, timeout: float = 10.0) -> dict:
    """Grade one completion against `task` (needs id + testbench).

    Returns exactly the 5 ladder signals:
    {compiles, simulates, tests_passed, synthesizes, latches_inferred}.
    """
    signals = grade_problem(task, completion, timeout_s=timeout)["signals"]
    return {name: signals[name] for name in SIGNAL_NAMES}
