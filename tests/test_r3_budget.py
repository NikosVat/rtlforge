"""R3-2c STEP 2 — throughput probe + hard budget abort. The R2f eval log clocked ~31.5 s/
completion; unbatched, 2800 candidates project to ~24.5h, well past a Kaggle session. The kernel
must measure its own throughput early and ABORT (non-zero) with a resumable-sharding remediation
before committing a doomed session. Pure-function tests (no GPU/model). Part of the docker gate.
"""
import pytest

from sft.kaggle import kernel_r3 as K


def test_budget_constants_are_preregistered():
    # frozen in docs/DECISIONS before any real timing — must not drift
    assert K.GEN_BUDGET_HOURS == 9.0
    assert K.PROBE_CANDIDATES == 16
    assert K.PROBE_SAFETY_FACTOR == 1.5      # D52: probe underestimated 21.5 vs realized 31.8 s/cand


def test_probe_line_format_and_verdict():
    line, ok = K._budget_probe(elapsed_s=16 * 2.0, done=16, total=2800)
    assert ok
    for token in ("[budget]", "observed=2.0s/cand", "adjusted=3.0s/cand", "factor=1.5", "batch=",
                  "projected_total=", "budget=", "verdict=OK"):
        assert token in line


def test_slow_run_projects_abort():
    # 31.5 s/cand observed, adjusted 31.5*1.5=47.25, over 2800 == 36.8h > 9h budget
    line, ok = K._budget_probe(elapsed_s=16 * 31.5, done=16, total=2800)
    assert not ok
    assert "adjusted=47.2s/cand" in line and "projected_total=36.8h" in line
    assert "verdict=ABORT" in line


def test_projection_that_passes_raw_but_fails_adjusted_aborts():
    # 120 s/cand raw over 197 == 6.6h (would pass at 9h); adjusted 180 == 9.9h -> ABORT (D52).
    raw_h = 120.0 * 197 / 3600.0
    assert raw_h < K.GEN_BUDGET_HOURS                       # raw projection alone would NOT abort
    line, ok = K._budget_probe(elapsed_s=120.0, done=1, total=197)
    assert not ok and "verdict=ABORT" in line              # the safety factor catches it
    with pytest.raises(SystemExit) as ei:
        K._budget_or_abort(elapsed_s=120.0, done=1, total=197)
    assert ei.value.code != 0


def test_abort_exits_nonzero_with_budget_line_and_shard_remediation():
    with pytest.raises(SystemExit) as ei:
        K._budget_or_abort(elapsed_s=16 * 31.5, done=16, total=2800)
    msg = str(ei.value)
    assert ei.value.code != 0                      # SystemExit(str) -> non-zero exit
    assert msg.splitlines()[0].startswith("[budget]") and "verdict=ABORT" in msg
    # remediation names the exact sharded commands + the merge step
    assert "SHARD=0/" in msg and "build_and_push.sh" in msg
    assert "merge_candidates" in msg and "--strict" in msg


def test_fast_run_returns_line_without_aborting():
    line = K._budget_or_abort(elapsed_s=16 * 2.0, done=16, total=2800)
    assert "verdict=OK" in line     # no SystemExit raised


def test_abort_recommends_enough_shards_to_fit():
    # 24.5h / 9h -> at least 3 shards; the remediation must list that many SHARD= sessions
    with pytest.raises(SystemExit) as ei:
        K._budget_or_abort(elapsed_s=16 * 31.5, done=16, total=2800)
    msg = str(ei.value)
    n_sessions = msg.count("PUSH=1 bash sft/kaggle/build_and_push.sh")
    assert n_sessions >= 3
