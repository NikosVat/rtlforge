"""R3-3t-res2 -- the NAMING PREFLIGHT: read-only, stdlib-only, writes NOTHING.

After R3-3t-res refused at O1 (the naming file named the chat template by the CODE symbol
"_render", which O1 reads as a KEY in the snapshot's tokenizer_config.json -- which carries
"chat_template", not "_render"), the operator RE-AUTHORED docs/specs/r3_open_items_naming_01.json.
This preflight proves the naming file now names a REAL key that the trainer APPLIES, BEFORE the
resolver runs -- so a second refusal, if one comes, is a genuine result and not a surprise. It
counts nothing, bounds nothing, pins nothing.

It reuses BY IMPORT from scripts.r3_3t_resolve_open_items every path, the naming-file reader
`_read_json`, the structural validator `validate_naming`, `read_model_identity`, and `snapshot_dir()`
-- re-deriving no path and re-implementing no gate. It imports transformers NOWHERE, opens nothing
for writing, and its stdout is idempotent.

STATUS BOARD (N1..N4):
  N1  the naming file exists AND validates structurally (the resolver's own validator).
  N2  the named chat-template key is PRESENT (as a string key) in the pinned snapshot's
      tokenizer_config.json. Reports len + sha256 ONLY -- the template text is NEVER embedded.
  N3  CORRESPONDENCE: by `ast` over sft/kaggle/kernel_r3.py, the `_render` function reaches a call
      to `apply_chat_template` -- i.e. the key the naming file documents is the one the trainer
      APPLIES. A key that merely EXISTS in tokenizer_config.json is not automatically applied (D114 c);
      if the correspondence fails, the preflight is UNSATISFIED and no receipt is owed.
  N4  the named key is NOT the carried-over code symbol "_render" (the exact R3-3t-res defect).

Default run prints the board and EXITs 0; `--require` EXITs 2 if any line is UNSATISFIED.
"""
import ast
import dataclasses
import hashlib
import importlib.util
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
RESOLVER = HERE / "r3_3t_resolve_open_items.py"


def _load_resolver():
    """Import the resolver module by file path. Its module-level imports are STDLIB ONLY (asserted
    by the resolver's own test), so this pulls in NO training library and touches no network."""
    spec = importlib.util.spec_from_file_location("r3_3t_resolve_open_items", RESOLVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load_resolver()
KERNEL_R3 = R.ROOT / "sft" / "kaggle" / "kernel_r3.py"
RENDER_FN = "_render"
APPLY_CALL = "apply_chat_template"
CARRIED_SYMBOL = "_render"


@dataclasses.dataclass
class PreflightCtx:
    naming_file: pathlib.Path = R.NAMING_FILE
    model_identity: pathlib.Path = R.MODEL_IDENTITY
    cand_env: pathlib.Path = R.CAND_ENV
    hf_cache_hub: pathlib.Path = R.HF_CACHE_HUB
    kernel_path: pathlib.Path = KERNEL_R3


def _naming_or_reason(ctx):
    """(naming_dict, None) if the naming file exists and validates structurally; (None, reason)
    otherwise. Uses the resolver's OWN reader + validator (no re-implementation)."""
    CU = R._cu()
    if not ctx.naming_file.exists():
        return None, f"naming file ABSENT at {R._rel(ctx.naming_file)}"
    try:
        naming = R._read_json(ctx.naming_file)
        R.validate_naming(naming, CU)
    except CU as e:
        return None, str(e)
    return naming, None


def check_n1(ctx):
    naming, reason = _naming_or_reason(ctx)
    if reason:
        return False, reason
    return True, f"{R._rel(ctx.naming_file)} validates (unit={naming['unit']})"


def _resolve_snapshot(ctx):
    """(model_id, revision, snapshot_dir) or a reason string. Locates the SAME snapshot the resolver
    would (read_model_identity validates the declaration against cand_env; snapshot_dir() by import)."""
    CU = R._cu()
    rctx = R.ResolveCtx(model_identity=ctx.model_identity, cand_env=ctx.cand_env,
                        hf_cache_hub=ctx.hf_cache_hub)
    try:
        decl = R.read_model_identity(rctx)
    except CU as e:
        return f"model identity: {e}"
    revision = R._read_json(ctx.cand_env).get("model_revision")
    model_id = decl["hf_repo_id"]
    snap = R.snapshot_dir(ctx.hf_cache_hub, model_id, revision)
    if not snap.is_dir():
        return f"no local snapshot for {model_id!r} at revision {revision!r}"
    return model_id, revision, snap


def check_n2(ctx):
    naming, reason = _naming_or_reason(ctx)
    if reason:
        return False, "naming did not validate (see N1)"
    ct_key = naming["chat_template"]["source_key_or_symbol"]
    res = _resolve_snapshot(ctx)
    if isinstance(res, str):
        return False, res
    _model_id, _revision, snap = res
    tconf_path = snap / "tokenizer_config.json"
    if not tconf_path.exists():
        return False, f"{R._rel(tconf_path)} absent"
    tconf = R._read_json(tconf_path)
    if ct_key not in tconf:
        return False, f"key {ct_key!r} NOT present in snapshot tokenizer_config.json"
    text = tconf[ct_key]
    if not isinstance(text, str):
        return False, f"key {ct_key!r} is {type(text).__name__}, not a string"
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()   # len + sha only; text NEVER embedded
    return True, f"key {ct_key!r} PRESENT as a string: len={len(text)} sha256={sha[:16]}.."


def _render_reaches_apply(kernel_src):
    """ast: does the FunctionDef named `_render` contain a Call to <x>.apply_chat_template?
    Returns the lineno of that call, or None. This is the CORRESPONDENCE from the parse tree
    (D114 c): the documented key is the one the trainer APPLIES, not merely one that exists."""
    tree = ast.parse(kernel_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == RENDER_FN:
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == APPLY_CALL):
                    return sub.lineno
    return None


def check_n3(ctx):
    if not ctx.kernel_path.exists():
        return False, f"{R._rel(ctx.kernel_path)} absent"
    lineno = _render_reaches_apply(ctx.kernel_path.read_text(encoding="utf-8"))
    if lineno is None:
        return False, (f"{RENDER_FN}() does not reach a call to {APPLY_CALL} in "
                       f"{R._rel(ctx.kernel_path)} -- the named key is not what the trainer applies")
    return True, f"{RENDER_FN}() reaches {APPLY_CALL} at {R._rel(ctx.kernel_path)}:{lineno}"


def check_n4(ctx):
    naming, reason = _naming_or_reason(ctx)
    if reason:
        return False, "naming did not validate (see N1)"
    ct_key = naming["chat_template"]["source_key_or_symbol"]
    if ct_key == CARRIED_SYMBOL:
        return False, f"source_key_or_symbol is the carried-over code symbol {CARRIED_SYMBOL!r}"
    return True, f"source_key_or_symbol {ct_key!r} is not the code symbol {CARRIED_SYMBOL!r}"


CHECKS = [("N1", check_n1), ("N2", check_n2), ("N3", check_n3), ("N4", check_n4)]


def run(ctx=None):
    ctx = ctx or PreflightCtx()
    return [(name, *fn(ctx)) for name, fn in CHECKS]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    require = "--require" in argv
    results = run()
    for name, ok, msg in results:
        sys.stdout.write(f"{name} {'SATISFIED' if ok else 'UNSATISFIED'}: {msg}\n")
    if require and not all(ok for _, ok, _ in results):
        sys.exit(2)


if __name__ == "__main__":
    main()
