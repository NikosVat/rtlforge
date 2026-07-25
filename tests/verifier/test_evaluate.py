import shutil
import time
from pathlib import Path

import pytest

from rtlforge.verifier import VerifierResult, evaluate

FIX = Path(__file__).parent / "fixtures"
_TOOLS = ["iverilog", "vvp", "yosys"]
_MISSING = [t for t in _TOOLS if shutil.which(t) is None]

# On a host without the EDA tools, SKIP (don't fail). The real run is in-container.
pytestmark = pytest.mark.skipif(
    bool(_MISSING),
    reason=f"EDA tools not on PATH: {_MISSING} (run inside the Docker container)",
)

EXPECTED = {
    "good": dict(compiles=True, simulates=True, tests_passed=True,
                 synthesizes=True, latches_inferred=False, timed_out=False),
    "bad_compile": dict(compiles=False, simulates=False, tests_passed=False,
                        synthesizes=False, latches_inferred=False, timed_out=False),
    "bad_sim": dict(compiles=True, simulates=False, tests_passed=False,
                    synthesizes=True, latches_inferred=False, timed_out=False),
    "bad_test": dict(compiles=True, simulates=True, tests_passed=False,
                     synthesizes=True, latches_inferred=False, timed_out=False),
    "bad_latch": dict(compiles=True, simulates=True, tests_passed=True,
                      synthesizes=True, latches_inferred=True, timed_out=False),
    "timeout": dict(compiles=True, simulates=False, tests_passed=False,
                    synthesizes=True, latches_inferred=False, timed_out=True),
}


def _load(name):
    d = FIX / name
    return (d / "design.v").read_text(), (d / "tb.v").read_text()


def _signals(r: VerifierResult):
    return dict(
        compiles=r.compiles,
        simulates=r.simulates,
        tests_passed=r.tests_passed,
        synthesizes=r.synthesizes,
        latches_inferred=r.latches_inferred,
        timed_out=r.timed_out,
    )


@pytest.mark.parametrize("name", list(EXPECTED))
def test_fixture_signals(name):
    rtl, tb = _load(name)
    r = evaluate(rtl, tb, timeout_s=5.0)
    got = _signals(r)
    assert got == EXPECTED[name], (
        f"\n{name} signal mismatch\n got={got}\n exp={EXPECTED[name]}\n"
        f"--- compile ---\n{r.compile_log}\n--- sim ---\n{r.sim_log}\n--- synth ---\n{r.synth_log}"
    )


def test_timeout_is_bounded():
    """The hard timeout must actually fire; the call must not hang."""
    rtl, tb = _load("timeout")
    start = time.monotonic()
    r = evaluate(rtl, tb, timeout_s=2.0)
    elapsed = time.monotonic() - start
    assert r.timed_out is True
    assert r.simulates is False
    assert elapsed < 15.0, f"timeout did not fire promptly ({elapsed:.1f}s)"


def test_idempotent():
    """Same inputs -> same signals across repeated calls (no shared state)."""
    rtl, tb = _load("good")
    r1 = _signals(evaluate(rtl, tb, timeout_s=5.0))
    r2 = _signals(evaluate(rtl, tb, timeout_s=5.0))
    assert r1 == r2 == EXPECTED["good"]
