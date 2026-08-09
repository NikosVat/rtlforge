"""Guard regression for the ## HUMAN ACTION operator guide (R3-2t-a).

ORCHESTRATOR.md requires a COMPACT do-this-now checklist, not a prose sentence — the screen's
pip_freeze.txt was lost to exactly that gap. check_state.check_human_action fails STATE with a
NAMED reason unless the section is either 'HUMAN ACTION: none' or a conforming guide (>= 2
numbered steps, each with cmd:/expect:, a DONE WHEN: line, <= 30 lines). These tests pin the real
STATE as passing and every failure mode as a non-zero exit carrying the naming message."""
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("check_state", ROOT / "scripts" / "check_state.py")
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)

# A minimal conforming guide — the base every mutation below starts from.
GOOD = """## HUMAN ACTION — do the thing (one session)
1. First step.
   cmd:      echo one
   expect:   ONE
2. Second step.
   cmd:      echo two
   expect:   TWO
DONE WHEN: both echoed.
## SESSION
"""

# The pre-fix prose one-liner, kept as a fixture: it must be rejected.
PROSE = ("## HUMAN ACTION — CONFIRM THE ARM DEFINITION before spending another T4 session. If the "
         "intent was always to generate candidates, R3-2t armed the wrong kernel.\n## SESSION\n")

# The BAKED flag line a guide names -> the artifacts that push produces and the guide must enumerate.
# R3-3p: the rule below was written for ONE push (R3-2v's candidate run) and hardcoded its five
# tokens, so the first guide describing any OTHER push failed on tokens it must NOT contain — a
# CAND guide now would aim the operator at exactly the repeat this test's own note forbids. The rule
# is unchanged ("name every artifact of the run you describe"); it is the table that gained a row.
PUSH_ARTIFACTS = {
    "CAND_FLAG_LINE": ("r3_cand_preds.jsonl", "cand_env.json", "cand_banner.txt",
                       "cand_pip_freeze.txt"),
    # The PREFERENCE-TRAINING push. Its PROBE session writes ONE artifact and trains nothing; the
    # TRAIN session is a separate, later staging act (D105 c), so it is not this guide's business.
    "PROBE_FLAG_LINE": ("probe_receipt.json", "r3_pref_probe.py"),
}


def _expect_fail(text):
    """check_human_action must sys.exit(1)."""
    with pytest.raises(SystemExit) as e:
        cs.check_human_action(text)
    assert e.value.code == 1


def test_real_state_passes():
    cs.check_human_action((ROOT / "docs" / "STATE.md").read_text())  # no raise


def test_good_fixture_passes():
    cs.check_human_action(GOOD)  # no raise


def test_none_alone_passes():
    cs.check_human_action("HUMAN ACTION: none\n")  # no raise


def test_section_absent_fails(capsys):
    _expect_fail("## SESSION\nclear code chat: YES\n")
    assert "absent" in capsys.readouterr().out


def test_prose_oneliner_fails(capsys):
    _expect_fail(PROSE)
    assert "numbered step" in capsys.readouterr().out


def test_step_missing_cmd_fails(capsys):
    bad = GOOD.replace("   cmd:      echo one\n", "")
    _expect_fail(bad)
    out = capsys.readouterr().out
    assert "cmd:" in out and "step 1" in out


def test_step_missing_expect_fails(capsys):
    bad = GOOD.replace("   expect:   TWO\n", "")
    _expect_fail(bad)
    out = capsys.readouterr().out
    assert "expect:" in out and "step 2" in out


def test_no_done_when_fails(capsys):
    bad = GOOD.replace("DONE WHEN: both echoed.\n", "")
    _expect_fail(bad)
    assert "DONE WHEN" in capsys.readouterr().out


def test_bloat_over_30_lines_fails(capsys):
    filler = "".join(f"   note line {i}\n" for i in range(40))
    bad = GOOD.replace("DONE WHEN: both echoed.\n", filler + "DONE WHEN: both echoed.\n")
    _expect_fail(bad)
    assert "30-line" in capsys.readouterr().out


def test_none_plus_steps_is_contradictory(capsys):
    bad = "HUMAN ACTION: none\n" + GOOD
    _expect_fail(bad)
    assert "contradictory" in capsys.readouterr().out


def test_guide_names_all_four_artifacts_and_flag():
    """The rendered guide must enumerate every artifact of the run it describes, plus the flag-line
    abort token for that run's push.

    R3-2v: the guide now describes the CANDIDATE push. The retired base-arm push (r3_arm_*,
    ARM_FLAG_LINE) is history — R3-2u ran it, and a guide that still named it would send the
    operator at a session that must not be repeated (D71).

    R3-2y: this asserts what a guide must CONTAIN, never that one must EXIST. The candidate
    sessions have now RUN; a STATE that still carried a CAND push guide would aim the operator at
    exactly the repeat this test's own R3-2v note forbids. When there is no operator step, STATE
    takes the no-op form scripts/check_state.check_human_action already accepts, and this test has
    nothing to check. Restoring the guide is a decision about the NEXT push, not a way to make this
    test pass.

    R3-3r: the rule is about guides that describe A PUSH, and until now every human action was one.
    Ratifying an artifact already on disk is an operator step with NO staging, NO Kaggle session and
    therefore NO flag line to bake or abort on. Demanding one would force a ratification guide to
    name PROBE_FLAG_LINE, aiming the operator at a re-push of a session that has already run — the
    exact failure the R3-2v note above forbids. So the flag-line rule is now CONDITIONAL on the guide
    describing a push, and a non-push guide must name NO flag line at all (it must not half-aim the
    operator at one). Deliberately NOT a skip: the skip count is a tracked number."""
    state = (ROOT / "docs" / "STATE.md").read_text()
    if re.search(r"(?m)^(?:##\s*)?HUMAN ACTION:\s*none\s*$", state):
        pytest.skip("STATE carries the no-op HUMAN ACTION form — no push guide to check")
    sec = state[state.index("## HUMAN ACTION"):]
    flags = [f for f in PUSH_ARTIFACTS if f in sec]
    if "build_and_push.sh" not in sec:
        assert flags == [], (
            f"the guide stages nothing, yet names {flags} — a non-push guide carrying a flag line "
            "half-aims the operator at a session it is not asking for")
        return
    assert len(flags) == 1, (
        f"the guide must name EXACTLY ONE baked flag line, found {flags or 'none'} of "
        f"{sorted(PUSH_ARTIFACTS)} — an operator cannot be aimed at two pushes at once")
    for tok in PUSH_ARTIFACTS[flags[0]]:
        assert tok in sec, f"HUMAN ACTION guide must name {tok}"


if __name__ == "__main__":
    test_real_state_passes()
    test_good_fixture_passes()
    test_none_alone_passes()
    test_guide_names_all_four_artifacts_and_flag()
    print("human-action guard: OK")
