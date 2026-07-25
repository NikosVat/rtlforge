"""Metric math over a synthetic graded-results list (no EDA tools needed)."""
import math

from eval.harness import (
    coverage,
    latch_rate,
    metrics,
    overall_pass,
    pass_at_1,
    synth_clean_rate,
)


def _result(id, *, functional_pass=False, synth_clean=False,
            latch=False, abstained=False):
    return {
        "id": id,
        "signals": {
            "compiles": functional_pass,
            "simulates": functional_pass,
            "tests_passed": functional_pass,
            "synthesizes": synth_clean,
            "latches_inferred": latch,
        },
        "timed_out": False,
        "functional_pass": functional_pass,
        "synth_clean": synth_clean,
        "abstained": abstained,
    }


# 5 problems: 2 pass (one with a latch), 1 fail, 2 abstain.
RESULTS = [
    _result("p1", functional_pass=True, synth_clean=True),
    _result("p2", functional_pass=True, synth_clean=False, latch=True),
    _result("p3", functional_pass=False, synth_clean=True),
    _result("p4", abstained=True),
    _result("p5", abstained=True),
]


def test_coverage():
    # 3 attempted of 5.
    assert coverage(RESULTS) == 3 / 5


def test_pass_at_1_over_attempted():
    # 2 functional passes among 3 attempted.
    assert pass_at_1(RESULTS) == 2 / 3


def test_overall_pass_counts_abstention_against():
    # 2 functional passes among all 5.
    assert overall_pass(RESULTS) == 2 / 5


def test_synth_clean_rate_over_attempted():
    # p1 clean, p2 not (latch), p3 clean -> 2 of 3 attempted.
    assert synth_clean_rate(RESULTS) == 2 / 3


def test_latch_rate_over_attempted():
    # only p2 inferred a latch, among 3 attempted.
    assert latch_rate(RESULTS) == 1 / 3


def test_metrics_bundle_consistent():
    m = metrics(RESULTS)
    assert m["n"] == 5 and m["attempted"] == 3
    assert math.isclose(m["pass_at_1"], 2 / 3)
    assert math.isclose(m["overall_pass"], 2 / 5)


def test_empty_is_zero_not_crash():
    assert pass_at_1([]) == 0.0
    assert coverage([]) == 0.0
    assert overall_pass([]) == 0.0
    # All-abstain: no attempted -> rates are 0, coverage 0.
    allna = [_result("a", abstained=True)]
    assert coverage(allna) == 0.0
    assert pass_at_1(allna) == 0.0
