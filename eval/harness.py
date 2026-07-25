"""Offline grading + metrics for RTLForge R1.

grade_problem() runs one candidate through the R0 verifier and reduces the
5-signal ladder to two decisions: functional_pass and synth_clean. Abstention is
a first-class outcome (measured, never silently a failure).

The metric functions take a list of graded results and report the whole picture:
pass@1 over *attempted* answers, overall_pass over *all* problems (abstention
counts against), coverage, and the synth/latch rates over attempted.
"""
from __future__ import annotations

from collections.abc import Sequence

from rtlforge.verifier import evaluate

# The 5-signal ladder, in order. Kept here so grade_problem and the abstain path
# emit exactly the same key set.
SIGNAL_NAMES = (
    "compiles",
    "simulates",
    "tests_passed",
    "synthesizes",
    "latches_inferred",
)


def grade_problem(problem: dict, generated_rtl: str, abstained: bool = False,
                  *, timeout_s: float = 10.0) -> dict:
    """Grade one candidate RTL against one problem's testbench.

    functional_pass = compiles and simulates and tests_passed
    synth_clean     = synthesizes and not latches_inferred

    If abstained: all signals False, functional_pass/synth_clean False, and
    abstained=True. An abstention is NOT a functional failure — the metrics
    below exclude it from the attempted pool.
    """
    if abstained:
        return {
            "id": problem["id"],
            "signals": {name: False for name in SIGNAL_NAMES},
            "timed_out": False,
            "functional_pass": False,
            "synth_clean": False,
            "abstained": True,
        }

    r = evaluate(generated_rtl, problem["testbench"], timeout_s=timeout_s)
    signals = {
        "compiles": r.compiles,
        "simulates": r.simulates,
        "tests_passed": r.tests_passed,
        "synthesizes": r.synthesizes,
        "latches_inferred": r.latches_inferred,
    }
    return {
        "id": problem["id"],
        "signals": signals,
        "timed_out": r.timed_out,
        "functional_pass": r.compiles and r.simulates and r.tests_passed,
        "synth_clean": r.synthesizes and not r.latches_inferred,
        "abstained": False,
    }


def _attempted(results: Sequence[dict]) -> list[dict]:
    return [x for x in results if not x["abstained"]]


def _rate(subset: Sequence[dict], key: str) -> float:
    return sum(1 for x in subset if x[key]) / len(subset) if subset else 0.0


def pass_at_1(results: Sequence[dict]) -> float:
    """functional_pass rate over ATTEMPTED (non-abstained) problems."""
    return _rate(_attempted(results), "functional_pass")


def overall_pass(results: Sequence[dict]) -> float:
    """functional_pass rate over ALL problems (abstention counts against)."""
    return _rate(results, "functional_pass")


def coverage(results: Sequence[dict]) -> float:
    """Fraction of problems the model attempted (did not abstain on)."""
    return len(_attempted(results)) / len(results) if results else 0.0


def synth_clean_rate(results: Sequence[dict]) -> float:
    """synth_clean rate over ATTEMPTED problems."""
    return _rate(_attempted(results), "synth_clean")


def latch_rate(results: Sequence[dict]) -> float:
    """Fraction of ATTEMPTED problems that inferred a latch (a penalty signal)."""
    attempted = _attempted(results)
    if not attempted:
        return 0.0
    return sum(1 for x in attempted if x["signals"]["latches_inferred"]) / len(attempted)


def metrics(results: Sequence[dict]) -> dict:
    """All headline metrics for a graded run. Nothing hidden."""
    return {
        "n": len(results),
        "attempted": len(_attempted(results)),
        "pass_at_1": pass_at_1(results),
        "overall_pass": overall_pass(results),
        "coverage": coverage(results),
        "synth_clean_rate": synth_clean_rate(results),
        "latch_rate": latch_rate(results),
    }
