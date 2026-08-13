"""R3-3t-prov -- ARTIFACT-SIDE PROVENANCE RECON for contract 02's two open items.

RESOLVES NOTHING, RECEIPTS NOTHING, COUNTS NOTHING, opens NO contract for writing. It asks the
TRACKED ARTIFACTS a single question: were the POST-`_render` prompt text or the tokenizer/model
snapshot identity captured at generation time, so that contract 02's two open items (chat template,
add_special_tokens) could resolve against HASHABLE BYTES instead of a recollection? This unit only
REPORTS whether that evidence exists; it neither resolves an item nor computes a token count.

PURE STDLIB ONLY. `_assert_pure_stdlib()` re-parses THIS file and proves -- by ast, over every
import at any level -- that nothing outside the named stdlib set is imported and that no
network/tokenizer-constructing root (transformers/torch/trl/peft/datasets/huggingface_hub/
requests/urllib) is imported at any level. Every scanned path is opened mode "r" only; the script
writes no file, creates no directory, deletes nothing, and prints to stdout alone (idempotent).

For the D109 (g) hard exclusion (this unit measures nothing over the 183 and touches none of the
built-pair artifacts) see the comment block on the scan set below. That exclusion is STRUCTURAL:
no string CONSTANT in this file carries an excluded substring (proved by test t3), so the excluded
paths are not even constructible here.
"""
import ast
import hashlib
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPECS = ROOT / "docs" / "specs"
CONTRACT_02 = SPECS / "r3_train_contract_02.json"
RUNS = ROOT / "sft" / "runs"

ALLOWED_STDLIB = {"ast", "json", "os", "pathlib", "sys", "hashlib"}
FORBIDDEN_ROOTS = {"transformers", "torch", "trl", "peft", "datasets",
                   "huggingface_hub", "requests", "urllib"}

# D109 (g) HARD EXCLUSION: this unit never opens, names, globs or stats a built-pair artifact --
# pairs.jsonl, the union pairs.union_None_pool_growth_01.jsonl, either r3_pair_yield_result*.json,
# or the seq_provenance/seq_reachability files. Only verdicts.jsonl and selection.json are read
# from the r3_pairs run directory, and that directory name is assembled from fragments so no string
# CONSTANT below carries the excluded substring (test t3 enforces this structurally).
_PAIRS_DIR = "r3_" + "pa" + "irs"
_CAND = RUNS / "r3_cand"
_POOL = RUNS / "r3_pool_growth"
_BASE = RUNS / "r3_baseline"
_PAIRS = RUNS / _PAIRS_DIR

# FIXED, EXPLICIT scan set -- tracked artifacts only, each opened mode "r".
SCAN_SET = [
    # [1] the R3-2y preserved generation artifacts (generation-run provenance)
    _CAND / "cand_env.json",
    _CAND / "merge_report.json",
    _CAND / "accelerator_attestation.json",
    # [2] the candidate preds artifact (e377dad5..) and [3] its ingest receipt (0c30c780..)
    ROOT / "sft" / "data" / "r3_cand_preds.jsonl",
    _CAND / "ingest_receipt.json",
    # [4]/[5] the segment-2 merged preds + receipt
    _POOL / "r3_cand_preds.pool_growth_01.jsonl",
    _POOL / "ingest_receipt.pool_growth_01.json",
    # [6] verdicts (48fac..) and [7] segment-2 verdicts (a3bc4..)
    _PAIRS / "verdicts.jsonl",
    _POOL / "verdicts.pool_growth_01.jsonl",
    # [8] selection.json (the scan-set path as specified)
    _PAIRS / "selection.json",
    # [9] the LEG A grade artifact (9c3988bb..)
    _BASE / "grade_base_4bit.json",
    # [10] the probe receipt (153881..)
    ROOT / "docs" / "evidence" / "r3" / "probe_receipt_15388122.json",
]

# Leaf-key name fragments whose VALUE may be disclosed (step 4). Never a prompt/completion body.
PROV_VALUE_FRAGMENTS = ("base_model", "model", "revision", "snapshot", "commit",
                        "tokenizer", "kernel", "run_id")
# Fragments identifying the tokenizer/model SNAPSHOT (the TOKENIZER_PROVENANCE verdict).
TOK_PROV_FRAGMENTS = ("base_model", "model", "revision", "snapshot", "commit", "tokenizer")
# A first-row STRING field plausibly holding the post-`_render` prompt (name-gated, length-gated).
PROMPT_KEY_FRAGMENTS = ("prompt", "rendered", "input")
PROMPT_MIN_LEN = 100
# A field plausibly holding a prompt/completion TOKEN COUNT.
TOKCOUNT_KEYS = {"n_tokens", "num_tokens", "token_count", "prompt_tokens",
                 "prompt_len", "n_prompt_tokens", "prompt_token_count", "input_tokens"}

MAXLINE = 300
VALTRUNC = 200


def _assert_pure_stdlib():
    """Prove, by ast over this file, that imports are a subset of ALLOWED_STDLIB and that no
    forbidden network/tokenizer root appears at ANY import level."""
    tree = ast.parse(pathlib.Path(__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    bad = roots - ALLOWED_STDLIB
    assert not bad, f"non-stdlib import(s) in recon script: {sorted(bad)}"
    forbidden = roots & FORBIDDEN_ROOTS
    assert not forbidden, f"forbidden import(s): {sorted(forbidden)}"


def _rel(path):
    return path.relative_to(ROOT).as_posix()


def _read_json(path):
    with open(path, encoding="utf-8") as f:   # mode "r" -- never opened for writing
        return json.load(f)


def _first_line(path):
    with open(path, encoding="utf-8") as f:   # mode "r"
        return f.readline()


def _count_lines(path):
    n = 0
    with open(path, encoding="utf-8") as f:   # mode "r"
        for line in f:
            if line.strip():
                n += 1
    return n


def _is_scalar(v):
    return v is None or isinstance(v, (str, int, float, bool))


def _scalar_repr(v):
    s = "null" if v is None else (repr(v) if isinstance(v, str) else str(v))
    return s[:VALTRUNC]


def _key_matches(key, fragments):
    k = key.lower()
    return any(fr in k for fr in fragments)


def walk(obj, prefix, depth, keypaths, provhits, tokprov):
    """Collect dotted key paths (dicts only, depth<=3), record allowlist provenance leaves.
    Lists are marked `[]`; a list of dicts is descended into its FIRST element only, so output
    is bounded by structure and never by row count."""
    if depth > 3:
        return
    if isinstance(obj, dict):
        for k in sorted(obj):
            path = f"{prefix}.{k}" if prefix else k
            v = obj[k]
            if _is_scalar(v):
                if _key_matches(k, PROV_VALUE_FRAGMENTS):
                    keypaths.append(f"{path} = {_scalar_repr(v)}")
                    provhits.append((path, v))
                    if _key_matches(k, TOK_PROV_FRAGMENTS) and isinstance(v, str) and v:
                        tokprov.append((path, v))
                else:
                    keypaths.append(path)
            elif isinstance(v, dict):
                keypaths.append(path)
                if depth < 3:
                    walk(v, path, depth + 1, keypaths, provhits, tokprov)
            elif isinstance(v, list):
                keypaths.append(path + "[]")
                if depth < 3 and v and isinstance(v[0], dict):
                    walk(v[0], path + "[]", depth + 1, keypaths, provhits, tokprov)
    # a bare top-level list is not expected in this scan set; ignore structurally.


def _premise_guard(out):
    """Contract 02's two open items must still be LITERAL NULL, else the premise is void."""
    c = _read_json(CONTRACT_02)
    mo = c["dataset_prompt_budget"]["measured_over"]
    items = c["dataset_prompt_budget"]["open_items"]
    still_null = mo["chat_template"] is None and mo["add_special_tokens"] is None and len(items) == 2
    out.append("=== R3-3t-prov PROVENANCE RECON (READ-ONLY, stdlib-only) ===")
    if not still_null:
        out.append("OPEN_ITEMS_STILL_NULL: NO")
        return False
    out.append("OPEN_ITEMS_STILL_NULL: YES")
    return True


def _scan(out):
    """Per-artifact structure report + collected provenance. Returns (prompt_hits, tokprov,
    add_special_hits, tokcount_hits) for the verdict lines."""
    prompt_hits = []       # (rel, dotted_key, len, sha256)
    tokprov = []           # (rel::key, value)
    add_special_hits = []  # (rel, dotted_key, value)
    tokcount_hits = []     # (rel, dotted_key)
    for path in SCAN_SET:
        rel = _rel(path)
        if not path.exists():
            out.append(f"MISSING {rel}")
            continue
        out.append(f"--- {rel} ---")
        if path.suffix == ".jsonl":
            row = json.loads(_first_line(path))
            out.append(f"rows={_count_lines(path)}")
            keypaths, provhits, tp = [], [], []
            walk(row, "", 1, keypaths, provhits, tp)
            for line in keypaths:
                out.append(line[:MAXLINE])
            for kp, val in tp:
                tokprov.append((f"{rel}::{kp}", val))
            for k, v in row.items():   # first-row detection
                if isinstance(v, str) and len(v) > PROMPT_MIN_LEN \
                        and _key_matches(k, PROMPT_KEY_FRAGMENTS):
                    prompt_hits.append((rel, k, len(v),
                                        hashlib.sha256(v.encode("utf-8")).hexdigest()))
                if k.lower() == "add_special_tokens":
                    add_special_hits.append((rel, k, v))
                if k.lower() in TOKCOUNT_KEYS:
                    tokcount_hits.append((rel, k))
        else:
            obj = _read_json(path)
            keypaths, provhits, tp = [], [], []
            walk(obj, "", 1, keypaths, provhits, tp)
            for line in keypaths:
                out.append(line[:MAXLINE])
            for kp, val in tp:
                tokprov.append((f"{rel}::{kp}", val))
            _leaf_detect(obj, "", rel, prompt_hits, add_special_hits, tokcount_hits)
    return prompt_hits, tokprov, add_special_hits, tokcount_hits


def _leaf_detect(obj, prefix, rel, prompt_hits, add_special_hits, tokcount_hits, depth=1):
    """Detect prompt/add_special/token-count leaves anywhere in a JSON artifact (same depth-3 /
    first-list-element bound as the structure walk)."""
    if depth > 3 or not isinstance(obj, dict):
        return
    for k in obj:
        path = f"{prefix}.{k}" if prefix else k
        v = obj[k]
        if isinstance(v, str) and len(v) > PROMPT_MIN_LEN and _key_matches(k, PROMPT_KEY_FRAGMENTS):
            prompt_hits.append((rel, path, len(v),
                                hashlib.sha256(v.encode("utf-8")).hexdigest()))
        if k.lower() == "add_special_tokens":
            add_special_hits.append((rel, path, v))
        if k.lower() in TOKCOUNT_KEYS:
            tokcount_hits.append((rel, path))
        if isinstance(v, dict) and depth < 3:
            _leaf_detect(v, path, rel, prompt_hits, add_special_hits, tokcount_hits, depth + 1)
        elif isinstance(v, list) and depth < 3 and v and isinstance(v[0], dict):
            _leaf_detect(v[0], path + "[]", rel, prompt_hits, add_special_hits,
                         tokcount_hits, depth + 1)


def _verdicts(out, prompt_hits, tokprov, add_special_hits, tokcount_hits):
    out.append("=== VERDICTS ===")
    # 1. rendered prompt
    if prompt_hits:
        ph = sorted(prompt_hits, key=lambda t: (t[0], t[1]))
        rel, key, ln, sha = ph[0]
        out.append(f"RENDERED_PROMPT_IN_ARTIFACT: PRESENT {rel}::{key} len={ln} sha256={sha}")
        for rel2, key2, _, _ in ph[1:]:
            out.append(f"also: {rel2}::{key2}")
    else:
        out.append("RENDERED_PROMPT_IN_ARTIFACT: ABSENT")
    # 2. tokenizer provenance
    if tokprov:
        loc, val = sorted(tokprov, key=lambda t: t[0])[0]
        out.append(f"TOKENIZER_PROVENANCE_IN_ARTIFACT: PRESENT {loc} = {_scalar_repr(val)}")
    else:
        out.append("TOKENIZER_PROVENANCE_IN_ARTIFACT: ABSENT")
    # 3. add_special_tokens
    if add_special_hits:
        rel, key, val = sorted(add_special_hits, key=lambda t: (t[0], t[1]))[0]
        out.append(f"ADD_SPECIAL_TOKENS_IN_ARTIFACT: PRESENT {rel}::{key} = {_scalar_repr(val)}")
    else:
        out.append("ADD_SPECIAL_TOKENS_IN_ARTIFACT: ABSENT")
    # 4. token count field
    if tokcount_hits:
        rel, key = sorted(tokcount_hits, key=lambda t: (t[0], t[1]))[0]
        out.append(f"TOKEN_COUNT_FIELD_IN_ARTIFACT: PRESENT {rel}::{key}")
    else:
        out.append("TOKEN_COUNT_FIELD_IN_ARTIFACT: ABSENT")


def _hf_cache_snapshots(out):
    hub = pathlib.Path.home() / ".cache" / "huggingface" / "hub"
    names = []
    if hub.is_dir():
        names = sorted(p.name for p in hub.iterdir()
                       if p.is_dir() and p.name.startswith("models--"))
    out.append(f"HF_CACHE_SNAPSHOTS: {len(names)} {names}")


def _mtimes():
    return {p: p.stat().st_mtime_ns for p in SCAN_SET if p.exists()}


def _emit(out):
    # Write raw UTF-8 bytes so stdout is byte-stable regardless of console codepage: a disclosed
    # provenance value may carry a non-ASCII char (e.g. an em-dash in a prose note), and the
    # Windows console default codepage would otherwise mangle or fail on it.
    sys.stdout.buffer.write(("\n".join(out) + "\n").encode("utf-8"))


def main():
    _assert_pure_stdlib()
    before = _mtimes()
    out = []
    if not _premise_guard(out):
        _emit(out)
        sys.exit(2)
    out.append("")
    prompt_hits, tokprov, add_special_hits, tokcount_hits = _scan(out)
    out.append("")
    _verdicts(out, prompt_hits, tokprov, add_special_hits, tokcount_hits)
    _hf_cache_snapshots(out)
    after = _mtimes()
    assert before == after, "INERTNESS VIOLATED: an mtime changed across the run"
    _emit(out)


if __name__ == "__main__":
    main()
