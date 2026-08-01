"""report_back's `unit:` label must come from STATE.md's stable 'Last unit:' line,
not HEAD's commit subject — otherwise a housekeeping follow-up commit
('R3-2x: compact STATE.md ...') relabels the unit whose work the close-out reports
(the 700acbc and 9038ea4 mislabels). scripts/ is not a package, so load by path."""
import importlib.util
from pathlib import Path

_RB = Path(__file__).resolve().parent.parent / "scripts" / "report_back.py"
_spec = importlib.util.spec_from_file_location("report_back", _RB)
report_back = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report_back)


def test_last_unit_line_wins_over_commit_subject():
    state = (
        "Updated: 2026-08-01\n"
        "Phase: whatever\n"
        "Last unit: R3-2h — bootstrap resolves the nested Kaggle mount\n"
    )
    housekeeping_subject = "R3-2h: compact STATE.md back under the 60-line ceiling"
    assert report_back.unit_label(state, housekeeping_subject) == (
        "R3-2h — bootstrap resolves the nested Kaggle mount"
    )


def test_falls_back_to_commit_subject_when_no_last_unit_line():
    assert report_back.unit_label("Phase: whatever\n", "R3-2g: real work") == "R3-2g: real work"
