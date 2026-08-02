"""R3-2n-a — session-hygiene verdicts (clear code chat? / new brain chat?).

Synthetic fixtures, no git, no I/O: exercise the pure compute() over the scenarios that decide the
two verdicts, and assert the never-YES-above-NO invariant. scripts/ is not a package, load by path.
"""
import importlib.util
from pathlib import Path

_SH = Path(__file__).resolve().parent.parent / "scripts" / "session_hygiene.py"
_spec = importlib.util.spec_from_file_location("session_hygiene", _SH)
SH = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SH)

# all-green inputs; individual tests flip one field
GREEN = dict(state_ok=True, host_green=True, gate_green=True, flags_none=True,
             tree_clean=True, head_is_unit=True, next_action_nonempty=True,
             results_entry_nonempty=True, last_unit_matches=True)


def _v(**over):
    return SH.compute(**{**GREEN, **over})


def test_all_green_both_yes():
    r = _v()
    assert r["clear"][0] == "YES"
    assert r["brain"][0] == "YES"


def test_dirty_tree_clear_no():
    r = _v(tree_clean=False)
    assert r["clear"][0] == "NO"
    assert "uncommitted" in r["clear"][1]
    assert r["brain"] == ("NO", "paste this block into the brain chat first")


def test_flag_present_clear_no():
    r = _v(flags_none=False)
    assert r["clear"][0] == "NO"
    assert "FLAGS" in r["clear"][1]
    assert r["brain"][0] == "NO"


def test_gate_red_clear_no_keeps_context():
    r = _v(gate_green=False)
    assert r["clear"][0] == "NO"
    assert "gate red" in r["clear"][1]
    assert r["brain"][0] == "NO"


def test_head_not_this_unit_clear_no():
    r = _v(head_is_unit=False)
    assert r["clear"] == ("NO", "HEAD is not this unit's commit")
    assert r["brain"][0] == "NO"


def test_empty_results_entry_clear_yes_brain_no():
    r = _v(results_entry_nonempty=False)
    assert r["clear"][0] == "YES"        # commit hygiene is fine...
    assert r["brain"][0] == "NO"         # ...but STATE is not self-sufficient
    assert "RESULTS" in r["brain"][1]


def test_last_unit_mismatch_brain_no():
    r = _v(last_unit_matches=False)
    assert r["clear"][0] == "YES"
    assert r["brain"][0] == "NO"
    assert "Last unit" in r["brain"][1]


def test_first_failing_condition_wins_the_reason():
    # state_ok False AND tree dirty -> the earlier condition (STATE) names the reason
    r = _v(state_ok=False, tree_clean=False)
    assert r["clear"] == ("NO", "STATE not OK")


def test_never_yes_above_no_invariant():
    # brute-force every combination of the clear-gating booleans: brain YES => clear YES, always.
    import itertools
    keys = ["state_ok", "host_green", "gate_green", "flags_none", "tree_clean", "head_is_unit"]
    for combo in itertools.product([True, False], repeat=len(keys)):
        over = dict(zip(keys, combo))
        r = SH.compute(**{**GREEN, **over})
        if r["brain"][0] == "YES":
            assert r["clear"][0] == "YES", f"invariant broken for {over}"


# ------------------------------------------------------------------ file-derived helpers
def test_results_entry_nonempty_detects_empty_and_full():
    full = "## 2026-08-02 - R3-2n-a some unit\nbody line with content\n"
    header_only = "## 2026-08-02 - R3-2n-a some unit\n\n"
    assert SH.results_entry_nonempty(full) is True
    assert SH.results_entry_nonempty(header_only) is False
    assert SH.results_entry_nonempty("") is False


def test_last_unit_matches_cross_file():
    state = "Last unit: R3-2n-a — session hygiene\n"
    results = "## 2026-07-01 - old\nx\n\n## 2026-08-02 - R3-2n-a session hygiene\ny\n"
    assert SH.last_unit_matches(state, results) is True
    stale = "## 2026-07-01 - R3-2m older\nx\n"
    assert SH.last_unit_matches(state, stale) is False


def test_parse_session_roundtrip_and_malformed():
    ok = "## SESSION\nclear code chat: YES — ok\nnew brain chat:  NO — nope\n"
    assert SH.parse_session(ok) == ("YES", "NO")
    assert SH.parse_session("## HUMAN ACTION\nnone\n") is None
    assert SH.parse_session("## SESSION\nclear code chat: YES — ok\n") is None  # missing brain line
