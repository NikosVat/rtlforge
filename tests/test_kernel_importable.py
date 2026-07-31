"""R3-2f — every Kaggle entrypoint must be LOADABLE on Kaggle, where the repo does not exist.

THE FAILURE THIS REPRODUCES (R3-2d SMOKE session, verbatim):
    File "/kaggle/src/script.py", line 45, in <module>
      from sft.kaggle.kernel_r2f import (...)
  ModuleNotFoundError: No module named 'sft'
kernel_r3_baseline.py imported sft.* at MODULE level while sys.path.insert(0, DATASET) happened
inside main(). Every host test imported the kernels with the repo root already on sys.path, so the
whole suite was green against a kernel that could not start on the machine it was written for.

Two independent checks per entrypoint, because either alone can be fooled:
  (i)  AST — a module-level `import sft.*` is legal only AFTER the bootstrap call that puts the
       payload on sys.path. Structure, not string matching.
  (ii) SUBPROCESS — actually run the file with the repo NOT importable (cwd=tmp_path, PYTHONPATH
       cleared, isolated mode). It MUST still fail (no /kaggle/input, no CUDA, no torch), but it
       must fail with a DIAGNOSABLE, named error — never `No module named 'sft'`.
"""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
KAGGLE = ROOT / "sft" / "kaggle"
# The Kaggle entrypoints: files pushable as kernel-metadata.json's code_file. payload.py,
# preflight.py and parse_baseloss.py are HOST tools (run from the repo), not kernels.
ENTRYPOINTS = sorted(p.name for p in KAGGLE.glob("kernel*.py"))
BOOTSTRAP_CALL = "_bootstrap_payload"

# Failing with any of these means the kernel STARTED and reported something actionable:
#   [bootstrap] ...  — our own path resolver, off-Kaggle (the expected message for the r3 kernels)
#   STALE DATASET    — _preflight ran and found no payload
#   No module named 'torch'/'transformers' — a third-party dep absent on a laptop: self-explanatory
#     and NOT the repo-package failure this test exists to catch
DIAGNOSABLE = ("[bootstrap] payload root not found", "STALE DATASET",
               "No module named 'torch'", "No module named 'transformers'")


def test_entrypoints_discovered():
    # a rename must not silently empty this suite
    assert set(ENTRYPOINTS) >= {"kernel_r2f.py", "kernel_r3.py", "kernel_r3_baseline.py"}, ENTRYPOINTS


def _module_level_sft_imports(tree):
    """[(body_index, module_name)] for every top-level `import sft…` / `from sft… import`."""
    out = []
    for i, node in enumerate(tree.body):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "sft":
            out.append((i, node.module))
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == "sft":
                    out.append((i, a.name))
    return out


def _bootstrap_index(tree):
    """Body index of the top-level `_bootstrap_payload()` CALL (not its def), or None."""
    for i, node in enumerate(tree.body):
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == BOOTSTRAP_CALL):
            return i
    return None


@pytest.mark.parametrize("name", ENTRYPOINTS)
def test_no_module_level_sft_import_before_bootstrap(name):
    tree = ast.parse((KAGGLE / name).read_text(encoding="utf-8"))
    sft_imports = _module_level_sft_imports(tree)
    if not sft_imports:
        return                      # defers every sft import into a function — also correct
    boot = _bootstrap_index(tree)
    assert boot is not None, (
        f"{name} imports sft at module level {sft_imports} but never calls {BOOTSTRAP_CALL}() — "
        "on Kaggle the repo does not exist, so this is ModuleNotFoundError at import time")
    first = min(i for i, _ in sft_imports)
    assert boot < first, (
        f"{name}: {BOOTSTRAP_CALL}() runs at body index {boot} but an sft import is at {first} — "
        "the payload must be on sys.path BEFORE the first sft import")


@pytest.mark.parametrize("name", ENTRYPOINTS)
def test_running_without_the_repo_does_not_die_on_missing_sft(name, tmp_path):
    """Run the kernel exactly as Kaggle would: repo not importable, no /kaggle/input."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONSTARTUP")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # -I: isolated (ignores PYTHONPATH and the user site-dir). cwd=tmp_path so the '' entry on
    # sys.path is an empty dir — the repo root is unreachable, which is the whole point.
    p = subprocess.run([sys.executable, "-I", str(KAGGLE / name)], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=120)
    err = p.stderr + p.stdout
    assert p.returncode != 0, f"{name} unexpectedly SUCCEEDED off-Kaggle:\n{err}"
    assert "No module named 'sft'" not in err, (
        f"{name} still dies on the R3-2d failure (repo package unreachable from Kaggle):\n{err}")
    assert any(m in err for m in DIAGNOSABLE), (
        f"{name} failed with a non-diagnosable error; expected one of {DIAGNOSABLE}:\n{err}")


# --- the resolver itself: exactly one payload root, or a named error ---------
# On the host `sft` is already importable, so the bootstrap short-circuits before globbing; these
# stub that check out to exercise the Kaggle branch, where the repo does NOT exist.

class _NoSft:
    class util:
        @staticmethod
        def find_spec(name):
            return None


def _payload_dir(root, slug_suffix=""):
    from sft.kaggle import kernel_r3 as kr
    d = root / (kr.PAYLOAD_SLUG + slug_suffix)
    (d / "sft").mkdir(parents=True)
    return d


def test_bootstrap_inserts_the_one_matching_payload_root(tmp_path, monkeypatch):
    from sft.kaggle import kernel_r3 as kr
    monkeypatch.setattr(kr, "importlib", _NoSft)
    monkeypatch.setattr(sys, "path", list(sys.path))
    d = _payload_dir(tmp_path)
    assert kr._bootstrap_payload(input_root=str(tmp_path)) == str(d)
    assert sys.path[0] == str(d)


@pytest.mark.parametrize("n_roots", [0, 2])
def test_bootstrap_refuses_zero_or_many_payload_roots(tmp_path, monkeypatch, n_roots):
    from sft.kaggle import kernel_r3 as kr
    monkeypatch.setattr(kr, "importlib", _NoSft)
    for i in range(n_roots):
        _payload_dir(tmp_path, f"-v{i}")          # >1 must NEVER be silently narrowed to one
    with pytest.raises(RuntimeError, match=r"\[bootstrap\] payload root not found"):
        kr._bootstrap_payload(input_root=str(tmp_path))


@pytest.mark.parametrize("name", ["kernel_r3.py", "kernel_r3_baseline.py"])
def test_identity_is_printed_before_the_bootstrap_and_any_sft_import(name):
    """An import-time crash must still name the kernel that crashed (STEP 2)."""
    tree = ast.parse((KAGGLE / name).read_text(encoding="utf-8"))
    printed = [i for i, n in enumerate(tree.body)
               if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
               and isinstance(n.value.func, ast.Name) and n.value.func.id == "print"
               and any(isinstance(a, ast.Name) and a.id == "KERNEL_IDENTITY"
                       for a in n.value.args)]
    assert printed, f"{name} never prints KERNEL_IDENTITY at module level"
    boot = _bootstrap_index(tree)
    first_sft = min((i for i, _ in _module_level_sft_imports(tree)), default=len(tree.body))
    assert printed[0] < boot < first_sft, (
        f"{name}: identity print at {printed[0]}, bootstrap at {boot}, first sft import at "
        f"{first_sft} — the identity must come first of the three")
