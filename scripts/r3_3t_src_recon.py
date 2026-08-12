"""R3-3t-src — READ-ONLY SOURCE + OFFLINE-TOKENIZER RECON for contract 02's two open items.

RESOLVES NOTHING, RECEIPTS NOTHING, COUNTS NOTHING, opens NO contract for writing. It only
surfaces evidence so the operator can name two sources (the chat template and add_special_tokens)
and settles whether the base tokenizer is available offline.

PURE STDLIB ONLY. `_assert_pure_stdlib()` re-parses THIS file and proves — by ast, over every
import at any level — that nothing outside the named stdlib set is imported, so the module is
provably network-free and never constructs a tokenizer. Contracts are opened mode "r" only; the
script writes no file and prints to stdout alone (idempotent: two runs are byte-identical).
"""
import ast
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPECS = ROOT / "docs" / "specs"
CONTRACT_01 = SPECS / "r3_train_contract_01.json"
CONTRACT_02 = SPECS / "r3_train_contract_02.json"
KAGGLE = ROOT / "sft" / "kaggle"

ALLOWED_STDLIB = {"ast", "json", "os", "pathlib", "sys", "hashlib"}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json",
                   "merges.txt", "special_tokens_map.json")


def _assert_pure_stdlib():
    """Prove, by ast over this file, that every imported root module is in ALLOWED_STDLIB.
    A network-capable or tokenizer-constructing import (transformers/torch/trl/requests/urllib/
    huggingface_hub/...) would fail here BEFORE any recon runs."""
    tree = ast.parse(pathlib.Path(__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    bad = roots - ALLOWED_STDLIB
    assert not bad, f"non-stdlib import(s) in recon script: {sorted(bad)}"


def _read_json(path):
    with open(path, encoding="utf-8") as f:   # mode "r" — never opened for writing
        return json.load(f)


def _jnull(v):
    """Render a JSON literal null as the token `null` so a None reads unambiguously."""
    return "null" if v is None else repr(v)


def _open_items(out):
    """[1] CONTRACT 02 OPEN ITEMS — the HUMAN ACTION diagnostic, mirrored."""
    c = _read_json(CONTRACT_02)
    b = c["dataset_prompt_budget"]
    mo = b["measured_over"]
    pba = b["post_bound_admission"]
    out.append("[1] CONTRACT 02 OPEN ITEMS")
    out.append(f"remedy: {c['remedy']}")
    out.append(f"decision: {c['decision']}")
    out.append(f"dataset_prompt_budget.side: {b['side']}")
    out.append(f"dataset_prompt_budget.budget_tokens: {b['budget_tokens']}")
    assert isinstance(b["budget_tokens"], int) and not isinstance(b["budget_tokens"], bool), \
        "budget_tokens must be int"
    assert b["budget_tokens"] == 512, "budget_tokens must be 512"
    out.append(f"dataset_prompt_budget.action_on_violation: {b['action_on_violation']}")
    assert b["action_on_violation"] == "EXCLUDE"
    out.append(f"measured_over.chat_template: {_jnull(mo['chat_template'])}")
    out.append(f"measured_over.add_special_tokens: {_jnull(mo['add_special_tokens'])}")
    assert mo["chat_template"] is None and mo["add_special_tokens"] is None, \
        "both measured_over fields must be literal null"
    for i, item in enumerate(b["open_items"]):
        out.append(f"open_item[{i}]: {item}")
    out.append(f"post_bound_admission: {pba['min_retained_pairs']}/{pba['of_pairs']} pairs, "
               f"{pba['min_retained_problems']}/{pba['of_problems']} problems")


def _find_render(module_path):
    """Locate the single _render FunctionDef by ast; return (node, source, lineno)."""
    src = module_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_render":
            return node, src, node.lineno
    return None, src, None


def _render_path(out):
    """[2] RENDER PATH — confirm contract 01 names sft.kaggle.kernel_r3._render, then print the
    _render source segment (OUR OWN repo code) so the operator sees whether it applies a chat
    template or returns a raw prompt string."""
    c01 = _read_json(CONTRACT_01)
    pc = c01["derived"]["arm_eval"]["prompt_construction"]
    out.append("[2] RENDER PATH")
    out.append(f"contract01.derived.arm_eval.prompt_construction.path: {pc['path']}")
    out.append(f"contract01.derived.arm_eval.prompt_construction.defined_in: {pc['defined_in']}")
    assert pc["path"] == "sft.kaggle.kernel_r3._render", "contract 01 must name _render"
    mod = ROOT / pathlib.Path(pc["defined_in"])
    node, src, lineno = _find_render(mod)
    assert node is not None, "_render FunctionDef not located"
    rel = mod.relative_to(ROOT).as_posix()
    out.append(f"located: {rel}:{lineno}")
    out.append("--- _render source (repo code, not a third-party quotation) ---")
    out.append(ast.get_source_segment(src, node))
    out.append("--- end _render source ---")


class _SiteScanner(ast.NodeVisitor):
    """Track the enclosing FunctionDef and collect tokenization-site occurrences."""

    def __init__(self):
        self.stack = []
        self.hits = []   # (lineno, fn, pattern, value)

    def _fn(self):
        return self.stack[-1] if self.stack else "<module>"

    def visit_FunctionDef(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Attribute(self, node):
        if node.attr in ("apply_chat_template", "from_pretrained"):
            self.hits.append((node.lineno, self._fn(), f".{node.attr}", "dynamic/absent"))
        self.generic_visit(node)

    def visit_Name(self, node):
        if node.id == "AutoTokenizer":
            self.hits.append((node.lineno, self._fn(), "AutoTokenizer", "dynamic/absent"))
        self.generic_visit(node)

    def visit_alias(self, node):
        if node.name == "AutoTokenizer":
            self.hits.append((node.lineno, self._fn(), "AutoTokenizer", "dynamic/absent"))

    def visit_Call(self, node):
        # bare `tokenizer(` call — the tokenizer object invoked directly (var is `tok`/`tokenizer`)
        if isinstance(node.func, ast.Name) and node.func.id in ("tokenizer", "tok"):
            self.hits.append((node.lineno, self._fn(), f"{node.func.id}(...) call", "dynamic/absent"))
        for kw in node.keywords:
            if kw.arg == "add_special_tokens":
                v = (repr(kw.value.value) if isinstance(kw.value, ast.Constant)
                     else "dynamic/absent")
                self.hits.append((node.lineno, self._fn(), "add_special_tokens=", v))
        self.generic_visit(node)


def _scan_targets():
    """sft/kaggle/*.py plus the module contract 01 names (already under sft/kaggle)."""
    files = sorted(KAGGLE.glob("*.py"))
    pc = _read_json(CONTRACT_01)["derived"]["arm_eval"]["prompt_construction"]
    named = ROOT / pathlib.Path(pc["defined_in"])
    if named not in files and named.exists():
        files.append(named)
    return files


def _tokenization_sites(out):
    """[3] TOKENIZATION SITES — sites only; no value is resolved or picked."""
    out.append("[3] TOKENIZATION SITES")
    any_ast = False
    for f in _scan_targets():
        sc = _SiteScanner()
        sc.visit(ast.parse(f.read_text(encoding="utf-8")))
        rel = f.relative_to(ROOT).as_posix()
        for lineno, fn, pattern, value in sorted(sc.hits):
            out.append(f"{rel}:{lineno} fn={fn} pattern={pattern} value={value}")
            if pattern == "add_special_tokens=":
                any_ast = True
    if not any_ast:
        out.append("add_special_tokens=: ABSENT -- never passed at any scanned site; the "
                   "tokenizer default applies. Naming its source is the operator's open item.")


def _cache_roots():
    """ast-located HF_HOME/cache_dir/snapshot literals in kernel_r3*.py, plus HF_HOME env and
    ~/.cache/huggingface/hub. os.path checks only — no import, no network."""
    roots = []
    for f in sorted(KAGGLE.glob("kernel_r3*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value
                if ("huggingface" in s or "HF_HOME" in s or "hf_home" in s
                        or "/snapshots/" in s or "cache_dir" in s):
                    roots.append(s)
    env = os.environ.get("HF_HOME")
    if env:
        roots.append(str(pathlib.Path(env) / "hub"))
    roots.append(str(pathlib.Path.home() / ".cache" / "huggingface" / "hub"))
    # de-dup preserving order
    seen, uniq = set(), []
    for r in roots:
        if r not in seen:
            seen.add(r)
            uniq.append(r)
    return uniq


def _offline_tokenizer_gate(out):
    """[4] OFFLINE TOKENIZER GATE — filesystem-only. Uses the EXACT base id from contract 01
    (Instruct-vs-base NOT hardcoded). Ends in exactly one TOKENIZER_OFFLINE: line."""
    base_id = _read_json(CONTRACT_01)["training"]["base_model_locked"]
    out.append("[4] OFFLINE TOKENIZER GATE")
    out.append(f"base id (contract01.training.base_model_locked): {base_id}")
    repo_dirname = "models--" + base_id.replace("/", "--")
    out.append(f"HF cache repo-dir candidate: {repo_dirname}")
    resolved = None
    for root in _cache_roots():
        out.append(f"cache root checked: {root}")
        repo = pathlib.Path(root) / repo_dirname
        if resolved is None and repo.is_dir():
            snaps = sorted(p for p in (repo / "snapshots").glob("*") if p.is_dir()) \
                if (repo / "snapshots").is_dir() else []
            if snaps:
                resolved = snaps[0]
    if resolved is None:
        out.append(f"resolved repo dir: NONE (no {repo_dirname}/snapshots/* under any root)")
        out.append("TOKENIZER_OFFLINE: ABSENT")
        return
    out.append(f"resolved snapshot dir: {resolved}")
    present = {}
    for name in TOKENIZER_FILES:
        ok = (resolved / name).is_file()
        present[name] = ok
        out.append(f"  {name}: {'PRESENT' if ok else 'ABSENT'}")
    if present["tokenizer.json"]:
        out.append(f"TOKENIZER_OFFLINE: PRESENT {resolved}")
    else:
        out.append("TOKENIZER_OFFLINE: ABSENT")


def main():
    _assert_pure_stdlib()
    out = ["=== R3-3t-src RECON (READ-ONLY, stdlib-only) ==="]
    _open_items(out)
    out.append("")
    _render_path(out)
    out.append("")
    _tokenization_sites(out)
    out.append("")
    _offline_tokenizer_gate(out)
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
