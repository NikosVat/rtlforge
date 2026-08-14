"""R3-3t apply-bound (retention) tests -- pure Python, tmp_path stand-ins ONLY, ZERO new skips.

No test downloads a tokenizer or touches the network: the token counter is INJECTED as a fake that
returns a per-prompt count. Covers the strictly-greater exclusion boundary, retained pair/problem
counts, the two admission-floor refusals, idempotent byte-identical rebuild + differing-rebuild
hard-fail, the provenance guards (wrong contract sha, wrong pairs sha, wrong row count), and
stdlib-only module imports.
"""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "r3_3t_apply_bound.py"


def _load():
    spec = importlib.util.spec_from_file_location("r3_3t_apply_bound", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load()
R = MOD.R


def _counter_factory(tokmap):
    def make(receipt, hub):
        return lambda prompt: tokmap[prompt]
    return make


def _setup(tmp_path, rows, tokmap, *, budget=512, min_pairs=165, min_probs=60):
    """rows: list of {"problem_id","prompt"}. tokmap: prompt->token count."""
    d = tmp_path
    pairs = d / "pairs.jsonl"
    pairs.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    pairs_sha = hashlib.sha256(pairs.read_bytes()).hexdigest()
    of_problems = len({r["problem_id"] for r in rows})
    c02 = d / "c02.json"
    c02.write_text(json.dumps({
        "dataset_prompt_budget": {
            "budget_tokens": budget,
            "comparison": "strictly greater than the budget -> EXCLUDED",
            "post_bound_admission": {"min_retained_pairs": min_pairs,
                                     "min_retained_problems": min_probs,
                                     "of_pairs": len(rows), "of_problems": of_problems},
        },
        "derived": {"inputs": {"pairs": {"sha256": pairs_sha}}},
    }, indent=2), encoding="utf-8")
    c02_sha = R._sha_text(c02)
    receipt = d / "resolution.json"
    receipt.write_text(json.dumps({
        "contract_02_sha256": c02_sha, "chat_template_sha256": "deadsha",
        "chat_template_key": "chat_template", "add_special_tokens_declared": True,
        "snapshot_path_relative_to_cache": "models--acme--x/snapshots/rev",
        "model_id": "acme/x", "model_revision": "rev",
    }, indent=2), encoding="utf-8")
    return MOD.ApplyCtx(pairs=pairs, contract_02=c02, resolution=receipt,
                        hf_cache_hub=d / "hub", receipt_out=d / "retention.json",
                        make_counter=_counter_factory(tokmap))


def test_strictly_greater_boundary_and_counts(tmp_path):
    # p1 == budget (retained), p2 == budget+1 (excluded), p3 small (retained)
    rows = [{"problem_id": "a", "prompt": "p1"}, {"problem_id": "a", "prompt": "p1"},
            {"problem_id": "b", "prompt": "p2"}, {"problem_id": "c", "prompt": "p3"}]
    tok = {"p1": 512, "p2": 513, "p3": 10}
    ctx = _setup(tmp_path, rows, tok, budget=512, min_pairs=1, min_probs=1)
    admitted, out = MOD.apply_bound(ctx)
    assert out["retained_pairs"] == 3 and out["excluded_pairs"] == 1
    assert out["retained_problems"] == 2 and out["excluded_problems"] == 1   # a,c kept; b dropped
    assert out["max_prompt_tokens"] == 513
    assert admitted is True and out["admitted"] is True


def test_refuses_when_below_min_pairs(tmp_path):
    rows = [{"problem_id": "a", "prompt": "big"}, {"problem_id": "b", "prompt": "ok"}]
    ctx = _setup(tmp_path, rows, {"big": 999, "ok": 5}, min_pairs=2, min_probs=1)
    admitted, out = MOD.apply_bound(ctx)
    assert out["retained_pairs"] == 1 and admitted is False   # 1 < 2


def test_refuses_when_below_min_problems(tmp_path):
    rows = [{"problem_id": "a", "prompt": "ok"}, {"problem_id": "b", "prompt": "big"}]
    ctx = _setup(tmp_path, rows, {"ok": 5, "big": 999}, min_pairs=1, min_probs=2)
    admitted, out = MOD.apply_bound(ctx)
    assert out["retained_problems"] == 1 and admitted is False   # 1 < 2


def test_receipt_is_lf_sorted_and_idempotent(tmp_path):
    rows = [{"problem_id": "a", "prompt": "ok"}]
    ctx = _setup(tmp_path, rows, {"ok": 5}, min_pairs=1, min_probs=1)
    MOD.apply_bound(ctx)
    b1 = ctx.receipt_out.read_bytes()
    assert b1.endswith(b"}\n") and b"\r\n" not in b1
    MOD.apply_bound(ctx)                       # byte-identical rebuild = NO-OP
    assert ctx.receipt_out.read_bytes() == b1


def test_differing_rebuild_hard_fails(tmp_path):
    rows = [{"problem_id": "a", "prompt": "ok"}]
    ctx = _setup(tmp_path, rows, {"ok": 5}, min_pairs=1, min_probs=1)
    MOD.apply_bound(ctx)
    ctx.receipt_out.write_bytes(ctx.receipt_out.read_bytes() + b"tampered")
    with pytest.raises(RuntimeError):
        MOD.apply_bound(ctx)


def test_wrong_contract_sha_raises(tmp_path):
    rows = [{"problem_id": "a", "prompt": "ok"}]
    ctx = _setup(tmp_path, rows, {"ok": 5}, min_pairs=1, min_probs=1)
    r = json.loads(ctx.resolution.read_text(encoding="utf-8"))
    r["contract_02_sha256"] = "0" * 64
    ctx.resolution.write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(SystemExit):
        MOD.apply_bound(ctx)


def test_wrong_pairs_sha_raises(tmp_path):
    rows = [{"problem_id": "a", "prompt": "ok"}]
    ctx = _setup(tmp_path, rows, {"ok": 5}, min_pairs=1, min_probs=1)
    ctx.pairs.write_text(ctx.pairs.read_text(encoding="utf-8") + '{"problem_id":"z","prompt":"x"}\n',
                         encoding="utf-8")   # sha now != contract-pinned
    with pytest.raises(SystemExit):
        MOD.apply_bound(ctx)


def test_row_count_mismatch_raises(tmp_path):
    # contract claims of_pairs via len(rows); patch it to a wrong number after setup
    rows = [{"problem_id": "a", "prompt": "ok"}, {"problem_id": "b", "prompt": "ok2"}]
    ctx = _setup(tmp_path, rows, {"ok": 5, "ok2": 5}, min_pairs=1, min_probs=1)
    c = json.loads(ctx.contract_02.read_text(encoding="utf-8"))
    c["dataset_prompt_budget"]["post_bound_admission"]["of_pairs"] = 99
    ctx.contract_02.write_text(json.dumps(c, indent=2), encoding="utf-8")
    # receipt sha no longer matches -> realign it so we reach the row-count guard, not the sha guard
    r = json.loads(ctx.resolution.read_text(encoding="utf-8"))
    r["contract_02_sha256"] = R._sha_text(ctx.contract_02)
    ctx.resolution.write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(SystemExit):
        MOD.apply_bound(ctx)


def test_toplevel_imports_are_stdlib_only():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    allowed = {"dataclasses", "hashlib", "importlib", "json", "pathlib", "sys"}
    roots = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= allowed, f"non-stdlib top-level import(s): {sorted(roots - allowed)}"
    for banned in ("transformers", "torch", "trl"):
        assert banned not in roots, f"{banned} must not be a top-level import"
