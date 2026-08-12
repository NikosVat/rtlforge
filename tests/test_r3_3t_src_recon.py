"""R3-3t-src recon tests — pure Python, ZERO new skips.

Prove the recon is provably network-free (stdlib-only), read-only (no write under docs/specs/,
no receipt), locates _render, and is idempotent, and that its stdout carries the two open items
verbatim and exactly one TOKENIZER_OFFLINE line.
"""
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "r3_3t_src_recon.py"
CONTRACT_01 = ROOT / "docs" / "specs" / "r3_train_contract_01.json"
CONTRACT_02 = ROOT / "docs" / "specs" / "r3_train_contract_02.json"

ALLOWED_STDLIB = {"ast", "json", "os", "pathlib", "sys", "hashlib"}
FORBIDDEN = {"transformers", "torch", "trl", "huggingface_hub", "requests", "urllib"}


def _run():
    return subprocess.run([sys.executable, str(SCRIPT)], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout


def _script_tree():
    return ast.parse(SCRIPT.read_text(encoding="utf-8"))


def test_recon_imports_only_named_stdlib():
    roots = set()
    for node in ast.walk(_script_tree()):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= ALLOWED_STDLIB, f"non-stdlib import(s): {sorted(roots - ALLOWED_STDLIB)}"
    assert not (roots & FORBIDDEN), f"forbidden import(s): {sorted(roots & FORBIDDEN)}"


def test_recon_writes_no_file():
    """No open(...,'w'/'a') and no Path.write_* anywhere in the script — it is read-only."""
    for node in ast.walk(_script_tree()):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "open":
                mode = ""
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                    mode = node.args[1].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                        mode = kw.value.value
                assert "w" not in mode and "a" not in mode and "x" not in mode, \
                    f"write-mode open() at line {node.lineno}"
            if isinstance(func, ast.Attribute) and func.attr in (
                    "write_text", "write_bytes", "writelines", "mkdir", "touch"):
                raise AssertionError(f"file-mutating call {func.attr} at line {node.lineno}")


def test_contracts_mtime_unchanged_across_run():
    before = (CONTRACT_01.stat().st_mtime_ns, CONTRACT_02.stat().st_mtime_ns)
    _run()
    after = (CONTRACT_01.stat().st_mtime_ns, CONTRACT_02.stat().st_mtime_ns)
    assert before == after, "a recon run changed a contract's st_mtime_ns"


def test_contract01_names_render_and_render_is_located():
    pc = json.loads(CONTRACT_01.read_text(encoding="utf-8"))[
        "derived"]["arm_eval"]["prompt_construction"]
    assert pc["path"] == "sft.kaggle.kernel_r3._render"
    mod = ROOT / Path(pc["defined_in"])
    names = [n.name for n in ast.walk(ast.parse(mod.read_text(encoding="utf-8")))
             if isinstance(n, ast.FunctionDef) and n.name == "_render"]
    assert names == ["_render"], "expected exactly one _render FunctionDef"


def test_stdout_has_open_items_and_one_tokenizer_line():
    out = _run()
    b = json.loads(CONTRACT_02.read_text(encoding="utf-8"))["dataset_prompt_budget"]
    for item in b["open_items"]:
        assert item in out, "open_item missing verbatim from stdout"
    assert len(b["open_items"]) == 2
    tok_lines = [ln for ln in out.splitlines() if ln.startswith("TOKENIZER_OFFLINE:")]
    assert len(tok_lines) == 1, f"expected exactly one TOKENIZER_OFFLINE line, got {tok_lines}"


def test_two_runs_identical_stdout():
    assert _run() == _run(), "recon stdout is not idempotent"
