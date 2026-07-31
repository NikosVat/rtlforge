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


def test_probe_line_format_and_verdict():
    line, ok = K._budget_probe(elapsed_s=16 * 2.0, done=16, total=2800)
    assert ok
    for token in ("[budget]", "observed=", "s/cand", "batch=", "projected_total=",
                  "budget=", "verdict=OK"):
        assert token in line


def test_slow_run_projects_abort():
    # 31.5 s/cand over 2800 == 24.5h > 9h budget
    line, ok = K._budget_probe(elapsed_s=16 * 31.5, done=16, total=2800)
    assert not ok
    assert "projected_total=24.5h" in line and "verdict=ABORT" in line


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
