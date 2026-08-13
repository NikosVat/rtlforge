"""R3-3t-prov artifact-side provenance recon tests -- pure Python, ZERO new skips.

Prove the recon is provably network-free (stdlib-only, t1), structurally read-only (no write path
anywhere in the source, t2), structurally excludes every pairs artifact by the D109 (g) rule
(no forbidden substring in any string constant, t3), idempotent (byte-identical stdout, t4),
inert over docs/ and sft/runs/ (t5), and emits exactly the four verdict lines + one
HF_CACHE_SNAPSHOTS line in an allowed form (t6), every line <= 300 chars (t7).
"""
import ast
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "r3_3t_prov_recon.py"

ALLOWED_STDLIB = {"ast", "json", "os", "pathlib", "sys", "hashlib"}
FORBIDDEN_ROOTS = {"transformers", "torch", "trl", "peft", "datasets",
                   "huggingface_hub", "requests", "urllib"}
FORBIDDEN_SUBSTR = ("pairs", "yield_result", "seq_provenance", "seq_reachability")

VERDICT_FORMS = {
    "RENDERED_PROMPT_IN_ARTIFACT": r"(ABSENT|PRESENT \S+ len=\d+ sha256=[0-9a-f]{64})",
    "TOKENIZER_PROVENANCE_IN_ARTIFACT": r"(ABSENT|PRESENT \S+ = .*)",
    "ADD_SPECIAL_TOKENS_IN_ARTIFACT": r"(ABSENT|PRESENT \S+ = .*)",
    "TOKEN_COUNT_FIELD_IN_ARTIFACT": r"(ABSENT|PRESENT \S+)",
}


def _tree():
    return ast.parse(SCRIPT.read_text(encoding="utf-8"))


def _run_bytes():
    return subprocess.run([sys.executable, str(SCRIPT)], cwd=ROOT,
                          capture_output=True, check=True).stdout


def _run_text():
    return _run_bytes().decode("utf-8")


def _load_module():
    spec = importlib.util.spec_from_file_location("r3_3t_prov_recon", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# t1 -----------------------------------------------------------------------------------------
def test_assert_pure_stdlib_passes_and_roots_subset():
    mod = _load_module()
    mod._assert_pure_stdlib()   # must not raise
    roots = set()
    for node in ast.walk(_tree()):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= ALLOWED_STDLIB, f"non-stdlib import(s): {sorted(roots - ALLOWED_STDLIB)}"
    assert not (roots & FORBIDDEN_ROOTS), f"forbidden import(s): {sorted(roots & FORBIDDEN_ROOTS)}"


# t2 -----------------------------------------------------------------------------------------
def test_no_write_path_anywhere():
    """No open(...) in a write mode and no filesystem-mutating call in the source."""
    mutators = {"remove", "unlink", "rename", "mkdir", "makedirs", "rmdir", "replace",
                "write_text", "write_bytes", "writelines", "touch", "symlink_to"}
    for node in ast.walk(_tree()):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == "open":
            mode = ""
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                mode = node.args[1].value or ""
            for kw in node.keywords:
                if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                    mode = kw.value.value or ""
            assert not any(c in mode for c in "wax+"), f"write-mode open() at line {node.lineno}"
        if isinstance(func, ast.Attribute):
            assert func.attr not in mutators, f"mutating call {func.attr} at line {node.lineno}"
            if isinstance(func.value, ast.Name):
                assert func.value.id != "shutil", f"shutil.* call at line {node.lineno}"


# t3 -----------------------------------------------------------------------------------------
def test_no_forbidden_substring_in_any_string_constant():
    """The D109 (g) pairs exclusion is STRUCTURAL: no string constant names a pairs artifact."""
    for node in ast.walk(_tree()):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for bad in FORBIDDEN_SUBSTR:
                assert bad not in node.value, \
                    f"forbidden substring {bad!r} in constant at line {node.lineno}: {node.value!r}"


# t4 -----------------------------------------------------------------------------------------
def test_two_runs_byte_identical():
    assert _run_bytes() == _run_bytes(), "recon stdout is not byte-identical across runs"


# t5 -----------------------------------------------------------------------------------------
def _tree_snapshot():
    snap = {}
    for base in (ROOT / "docs", ROOT / "sft" / "runs"):
        for p in base.rglob("*"):
            if p.is_file():
                snap[str(p.relative_to(ROOT))] = p.stat().st_mtime_ns
    return snap


def test_repo_tree_unchanged_across_run():
    before = _tree_snapshot()
    _run_bytes()
    after = _tree_snapshot()
    assert before == after, "a recon run changed the tree under docs/ or sft/runs/"


# t6 -----------------------------------------------------------------------------------------
def test_exactly_one_of_each_verdict_and_hf_line_in_allowed_form():
    lines = _run_text().splitlines()
    for name, form in VERDICT_FORMS.items():
        matched = [ln for ln in lines if ln.startswith(name + ":")]
        assert len(matched) == 1, f"expected exactly one {name} line, got {matched}"
        assert re.fullmatch(rf"{name}: {form}", matched[0]), \
            f"{name} line not in an allowed form: {matched[0]!r}"
    hf = [ln for ln in lines if ln.startswith("HF_CACHE_SNAPSHOTS:")]
    assert len(hf) == 1, f"expected exactly one HF_CACHE_SNAPSHOTS line, got {hf}"


# t7 -----------------------------------------------------------------------------------------
def test_every_line_within_300_chars():
    for ln in _run_text().splitlines():
        assert len(ln) <= 300, f"line exceeds 300 chars ({len(ln)}): {ln[:80]!r}..."


# extra: the premise line and the load-bearing ABSENT finding are present ---------------------
def test_premise_yes_and_rendered_prompt_absent():
    out = _run_text()
    assert "OPEN_ITEMS_STILL_NULL: YES" in out
    assert "RENDERED_PROMPT_IN_ARTIFACT: ABSENT" in out, \
        "the rendered prompt must be reported ABSENT -- no artifact captured the post-_render prompt"
