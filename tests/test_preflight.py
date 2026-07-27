"""Host check: the pre-push preflight passes on the repo and reports the row count.

Pure structural — no EDA tools, no network, no ML stack.
"""
from sft.kaggle import preflight


def test_structural_checks_pass_and_report_rows():
    ok, lines = preflight.structural_checks()
    assert ok, "structural preflight failed:\n" + "\n".join(lines)
    # The row count must be reported (e.g. "train.jsonl: 501 rows").
    assert any(ln.startswith("train.jsonl:") and ln.endswith("rows") for ln in lines), lines


def test_default_run_exits_zero():
    # Default mode: a placeholder slug would only WARN, so a clean repo exits 0.
    assert preflight.run(strict=False) == 0
