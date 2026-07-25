from common.paths import REPO_ROOT


def test_context_files_exist():
    for rel in (
        "CLAUDE.md",
        "docs/STATE.md",
        "docs/RESULTS.md",
        "docs/DECISIONS.md",
        "docs/PROJECT.md",
        "docs/ORCHESTRATOR.md",
    ):
        assert (REPO_ROOT / rel).is_file(), rel


def test_state_headers_present():
    text = (REPO_ROOT / "docs/STATE.md").read_text(encoding="utf-8")
    for header in ("## Gates", "## Locked decisions", "## NEXT ACTION"):
        assert header in text, header


def test_state_is_compact():
    lines = (REPO_ROOT / "docs/STATE.md").read_text(encoding="utf-8").splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    assert len(non_empty) <= 60, len(non_empty)


def test_orchestrator_contract_present():
    text = (REPO_ROOT / "docs/ORCHESTRATOR.md").read_text(encoding="utf-8")
    for token in ("PROJECT_STATE", "CLAUDE CODE PROMPT"):
        assert token in text, token
