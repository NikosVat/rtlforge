"""R3-2t — the BRAIN INQUIRIES channel: docs/inquiries.txt read by scripts/report_back.py.

Two levels. read_inquiries() is unit-tested for every flag; main() is driven END TO END with the
subprocess chokepoint `run` stubbed, so block PLACEMENT and the EXIT CODE are asserted against the
real printing path rather than against a source-code shape. scripts/ is not a package, so load by
path (same as tests/test_report_back.py).
"""
import importlib.util
from pathlib import Path

import pytest

_RB = Path(__file__).resolve().parent.parent / "scripts" / "report_back.py"
_spec = importlib.util.spec_from_file_location("report_back", _RB)
report_back = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report_back)

UNIT = "R9-9z"
BODY = ["audit.diff: note", "p1.hand: 0.021484375"]


def _write(tmp_path, *lines):
    p = tmp_path / "inquiries.txt"
    p.write_text("".join(f"{ln}\n" for ln in lines), encoding="utf-8", newline="\n")
    return p


# ---------------------------------------------------------------- read_inquiries (unit)
def test_happy_body_is_returned_verbatim(tmp_path):
    p = _write(tmp_path, f"unit: {UNIT}", *BODY)
    assert report_back.read_inquiries(p, UNIT) == (BODY, None)


def test_none_body_prints_nothing_and_does_not_flag(tmp_path):
    p = _write(tmp_path, f"unit: {UNIT}", "none")
    assert report_back.read_inquiries(p, UNIT) == ([], None)


def test_absent_file_flags(tmp_path):
    body, flag = report_back.read_inquiries(tmp_path / "nope.txt", UNIT)
    assert (body, flag) == ([], "inquiries: ABSENT")


def test_stale_unit_flags_and_names_both_sides(tmp_path):
    p = _write(tmp_path, "unit: R9-9y", *BODY)
    body, flag = report_back.read_inquiries(p, UNIT)
    assert body == [] and flag == f"inquiries: STALE (file=R9-9y state={UNIT})"


@pytest.mark.parametrize("bad", [
    "Audit.diff: x",              # capital in the key
    "audit diff: x",              # no colon
    "audit.diff:x",               # colon not followed by a space
    "audit.diff: ",               # empty value
    "",                           # blank line
    "# a comment",                # prose / markdown
    "audit.diff: " + "x" * 200,   # value over the 116-char cap
    "a" * 41 + ": x",             # key over the 40-char cap
])
def test_malformed_body_line_flags(tmp_path, bad):
    p = _write(tmp_path, f"unit: {UNIT}", bad)
    body, flag = report_back.read_inquiries(p, UNIT)
    assert body == [] and flag == "inquiries: MALFORMED (line 2)"


def test_malformed_line_number_points_at_the_offender(tmp_path):
    p = _write(tmp_path, f"unit: {UNIT}", "ok.one: a", "ok.two: b", "BAD: c")
    assert report_back.read_inquiries(p, UNIT)[1] == "inquiries: MALFORMED (line 4)"


def test_missing_unit_line_flags_line_1(tmp_path):
    p = _write(tmp_path, "audit.diff: x")
    assert report_back.read_inquiries(p, UNIT)[1] == "inquiries: MALFORMED (line 1)"


def test_empty_body_flags(tmp_path):
    p = _write(tmp_path, f"unit: {UNIT}")
    assert report_back.read_inquiries(p, UNIT)[1] == "inquiries: MALFORMED (line 2)"


def test_twelve_body_lines_is_the_ceiling_not_a_violation(tmp_path):
    lines = [f"k{i}: v" for i in range(12)]
    p = _write(tmp_path, f"unit: {UNIT}", *lines)
    assert report_back.read_inquiries(p, UNIT) == (lines, None)


def test_overlong_body_flags(tmp_path):
    p = _write(tmp_path, f"unit: {UNIT}", *[f"k{i}: v" for i in range(13)])
    body, flag = report_back.read_inquiries(p, UNIT)
    assert body == [] and flag == "inquiries: OVERLONG"


# ---------------------------------------------------------------- main() end to end
def _fake_run(cmd, timeout=600):
    """Every subprocess main() shells out to, all green. `run` is the single chokepoint."""
    joined = " ".join(str(c) for c in cmd)
    if "check_state.py" in joined:
        return 0, "STATE OK\n", ""
    if "rev-parse" in joined:
        return 0, "abc1234\n", ""
    if "log" in joined:
        return 0, f"{UNIT}: work\n", ""
    if "porcelain" in joined:
        return 0, "", ""
    if "unit_gate" in joined:
        return 0, "1200 passed, 6 deselected\n", ""
    return 0, "437 passed\n", ""      # pytest


def _main(monkeypatch, capsys, inq_path):
    monkeypatch.setattr(report_back, "run", _fake_run)
    monkeypatch.setattr(report_back, "INQUIRIES", inq_path)
    monkeypatch.setattr(report_back.session_hygiene, "last_unit_token", lambda _t: UNIT)
    with pytest.raises(SystemExit) as exc:
        report_back.main()
    return capsys.readouterr().out.splitlines(), exc.value.code


def test_block_sits_immediately_above_the_auto_block_with_the_body_verbatim(
        monkeypatch, capsys, tmp_path):
    p = _write(tmp_path, f"unit: {UNIT}", *BODY)
    out, code = _main(monkeypatch, capsys, p)
    i, j = out.index("=== BRAIN INQUIRIES ==="), out.index("=== REPORT BACK (auto) ===")
    assert out[i:j] == ["=== BRAIN INQUIRIES ==="] + BODY + ["======================="]
    assert j == i + len(BODY) + 2                      # no blank line before the auto block
    assert code == 0 and "FLAGS:  none" in out


def test_none_body_suppresses_the_block_entirely(monkeypatch, capsys, tmp_path):
    p = _write(tmp_path, f"unit: {UNIT}", "none")
    out, code = _main(monkeypatch, capsys, p)
    assert "=== BRAIN INQUIRIES ===" not in out
    assert code == 0 and "FLAGS:  none" in out


@pytest.mark.parametrize("lines, expect", [
    (["unit: R9-9y", *BODY], f"inquiries: STALE (file=R9-9y state={UNIT})"),
    ([f"unit: {UNIT}", "NOPE"], "inquiries: MALFORMED (line 2)"),
    ([f"unit: {UNIT}", *[f"k{i}: v" for i in range(13)]], "inquiries: OVERLONG"),
])
def test_a_bad_channel_flags_prints_no_block_and_exits_non_zero(
        monkeypatch, capsys, tmp_path, lines, expect):
    p = _write(tmp_path, *lines)
    out, code = _main(monkeypatch, capsys, p)
    assert code == 1
    assert "=== BRAIN INQUIRIES ===" not in out
    assert any(expect in ln for ln in out if ln.startswith("FLAGS:"))


def test_absent_file_flags_non_zero_through_main(monkeypatch, capsys, tmp_path):
    out, code = _main(monkeypatch, capsys, tmp_path / "nope.txt")
    assert code == 1
    assert any("inquiries: ABSENT" in ln for ln in out if ln.startswith("FLAGS:"))


def test_report_back_never_writes_the_file(monkeypatch, capsys, tmp_path):
    """Idempotency: the reporter reads the channel, it does not author it."""
    p = _write(tmp_path, f"unit: {UNIT}", *BODY)
    before = p.read_bytes()
    _main(monkeypatch, capsys, p)
    _main(monkeypatch, capsys, p)
    assert p.read_bytes() == before
