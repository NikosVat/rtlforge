"""R3-3t-obs -- the OPEN-ITEMS RESOLVER, refusal-first and UNRUN (the D105 PROBE discipline).

Contract 02 (docs/specs/r3_train_contract_02.json) carries a dataset-side prompt budget whose two
`measured_over` items are LITERAL NULL: the chat template applied before tokenization, and
`add_special_tokens`. D109 (d) forbids guessing either -- each must be resolved against a NAMED
source and RECEIPTED, and a resolution invented at application time without a receipt VOIDS the
count. This module OBSERVES those two items and writes docs/evidence/r3/open_items_resolution_01.json
-- but ONLY after five independent refusal gates clear. Today NONE of them can clear (the operator's
naming file does not exist yet), so the observer is built while the observation cannot be made and
cannot be fitted to the answer.

REFUSAL GATES (each raises the EXISTING ContractUnsatisfiable, reused from sft.kaggle.kernel_r3_pref,
with the failing fact in the message; NOTHING is written unless ALL pass):
  R1  the operator's naming file exists AND validates structurally (a FILE, not a chat message).
  R2  contract 02's two measured_over items are STILL null (else the resolution happened elsewhere).
  R3  cand_env's recorded model id == contract 01's base_model_locked, and model_revision is set.
  R4  a local HF snapshot exists for that id AT THAT REVISION (matched on the revision string).
  R5  the installed transformers version == the version recorded in the probe receipt.
Only past all five does it OBSERVE (O1 chat template text off the pinned snapshot's
tokenizer_config.json; O2 the add_special_tokens default off the installed tokenizer call path --
a contradiction with the naming file HARD-FAILS) and write the idempotent receipt.

MODULE-LEVEL IMPORTS ARE STDLIB ONLY. `ContractUnsatisfiable` is imported inside `_cu()` (it lives
in a first-party module, not stdlib); transformers + inspect are imported INSIDE the single
observation function `_observe_add_special_default` alone, after every refusal gate above it has
passed -- exactly as kernel_r3_pref.py routes its introspection. This module NEVER opens either
contract for writing: the open items are closed BESIDE the frozen bytes by a receipt, the same way
D105/D106 close the library fields.
"""
import dataclasses
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPECS = ROOT / "docs" / "specs"
EVID = ROOT / "docs" / "evidence" / "r3"

NAMING_FILE = SPECS / "r3_open_items_naming_01.json"
NAMING_TEMPLATE = SPECS / "r3_open_items_naming_01.template.json"
MODEL_IDENTITY = SPECS / "r3_model_identity_01.json"
MODEL_IDENTITY_TEMPLATE = SPECS / "r3_model_identity_01.template.json"
CONTRACT_01 = SPECS / "r3_train_contract_01.json"
CONTRACT_02 = SPECS / "r3_train_contract_02.json"
CAND_ENV = ROOT / "sft" / "runs" / "r3_cand" / "cand_env.json"
PROBE_RECEIPT = EVID / "probe_receipt_15388122.json"
HF_CACHE_HUB = pathlib.Path.home() / ".cache" / "huggingface" / "hub"
RECEIPT_OUT = EVID / "open_items_resolution_01.json"

# ---- the NAMING-GATE schema (A). Structural: exact key sets, no null, no coercion, no extra key.
NAMING_UNIT = "R3-3t"
NAMING_TOP_KEYS = {"unit", "authored_by_operator", "chat_template", "add_special_tokens",
                   "resolves_only"}
CHAT_KEYS = {"source_file", "source_key_or_symbol", "applied_through"}
ADD_KEYS = {"value", "source_file", "source_symbol"}
RESOLVES_ONLY = ["measured_over.chat_template", "measured_over.add_special_tokens"]

# cand_env records the pinned snapshot commit under model_revision. It records NO base_model_id
# (an ABSENCE, D111 b / D112 c) -- so R3 no longer reads this key for the identity; the identity
# comes from the operator's declaration below. Kept only for the env preflight's disclosure line.
CAND_ENV_MODEL_ID_KEY = "base_model_id"

# ---- the MODEL-IDENTITY declaration (D112). An OPERATOR INPUT that supplies an ADDRESS, not an
# answer: the base model's fetchable HF repo id, re-verified against frozen bytes on every read.
# Never an edit to cand_env, never a literal id in code. Structural: exact key set, no null answer.
IDENTITY_TOP_KEYS = {"hf_repo_id", "base_model_locked", "model_revision", "provenance",
                     "authored_by_operator", "schema", "counts_nothing", "applies_no_bound",
                     "pins_nothing"}
IDENTITY_ANSWER_KEYS = ("hf_repo_id", "base_model_locked", "model_revision", "provenance")
# a proper HF repo id is <owner>/<name>; a bare slug (no slash) carries no fetchable address.
HF_REPO_ID_RE = r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"

_CU_CACHE = None


def _cu():
    """The EXISTING ContractUnsatisfiable, imported lazily so module-level imports stay stdlib-only.
    Its home module imports stdlib only at module level, so this is cheap and network-free."""
    global _CU_CACHE
    if _CU_CACHE is None:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from sft.kaggle.kernel_r3_pref import ContractUnsatisfiable
        _CU_CACHE = ContractUnsatisfiable
    return _CU_CACHE


def _rel(path):
    try:
        return pathlib.Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _read_json(path):
    with open(path, encoding="utf-8") as f:   # mode "r" -- a contract is never opened for writing
        return json.load(f)


def _sha_text(path):
    """Universal-newline decoded text sha -- the CRLF-immune rule the freeze registries use."""
    return hashlib.sha256(
        pathlib.Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def snapshot_dir(hf_cache_hub, model_id, revision):
    """The local HF snapshot directory for (model_id, revision). R4 matches on it being a dir.
    Extracted so callers (e.g. the R3-3t-env preflight) locate the SAME path by import rather than
    re-deriving it; behaviour of R4 is unchanged."""
    cache_dir = pathlib.Path(hf_cache_hub) / ("models--" + model_id.replace("/", "--"))
    return cache_dir / "snapshots" / revision


# ---- the three OBSERVATIONS (defaults; tests inject stand-ins so nothing is downloaded) ----------

def _observe_transformers_version():
    """The INSTALLED transformers version, read off distribution metadata -- NOT by importing
    transformers (importlib.metadata does not import the package)."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("transformers")
    except PackageNotFoundError:
        return None


def _observe_python_version():
    import platform
    return platform.python_version()


def _observe_add_special_default(model_id, snapshot_path):
    """THE observation function: the ONLY place transformers/inspect are imported, and only reached
    after every refusal gate has cleared. Reads the add_special_tokens default off the installed
    tokenizer's call path for the pinned snapshot. Never called by any test (all inject a fake)."""
    import inspect

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snapshot_path))
    return inspect.signature(tok.__call__).parameters["add_special_tokens"].default


@dataclasses.dataclass
class ResolveCtx:
    naming_file: pathlib.Path = NAMING_FILE
    model_identity: pathlib.Path = MODEL_IDENTITY
    contract_01: pathlib.Path = CONTRACT_01
    contract_02: pathlib.Path = CONTRACT_02
    cand_env: pathlib.Path = CAND_ENV
    probe_receipt: pathlib.Path = PROBE_RECEIPT
    hf_cache_hub: pathlib.Path = HF_CACHE_HUB
    receipt_out: pathlib.Path = RECEIPT_OUT
    observe_transformers_version: object = _observe_transformers_version
    observe_python_version: object = _observe_python_version
    observe_add_special_default: object = _observe_add_special_default


def validate_naming(naming, CU):
    """STRUCTURAL validation (A): any missing key, any null, any extra key, any wrong type REFUSES.
    Raises ContractUnsatisfiable naming the exact violation."""
    if not isinstance(naming, dict):
        raise CU("R1: naming file is not a JSON object", [f"type={type(naming).__name__}"])
    keys = set(naming)
    if keys != NAMING_TOP_KEYS:
        raise CU(f"R1: naming top-level keys {sorted(keys)} != required {sorted(NAMING_TOP_KEYS)} "
                 f"(missing {sorted(NAMING_TOP_KEYS - keys)}, extra {sorted(keys - NAMING_TOP_KEYS)})",
                 sorted(keys))
    if naming["unit"] != NAMING_UNIT:
        raise CU(f"R1: naming unit {naming['unit']!r} != {NAMING_UNIT!r}", [str(naming["unit"])])
    if naming["authored_by_operator"] is not True:
        raise CU(f"R1: authored_by_operator must be literal true, got "
                 f"{naming['authored_by_operator']!r}", [repr(naming["authored_by_operator"])])
    ct = naming["chat_template"]
    if not isinstance(ct, dict) or set(ct) != CHAT_KEYS:
        got = sorted(ct) if isinstance(ct, dict) else type(ct).__name__
        raise CU(f"R1: chat_template keys {got} != {sorted(CHAT_KEYS)}", [str(got)])
    for k in sorted(CHAT_KEYS):
        if ct[k] is None:
            raise CU(f"R1: chat_template.{k} is null -- an answer field cannot be null (D109 d)", [k])
    add_blk = naming["add_special_tokens"]
    if not isinstance(add_blk, dict) or set(add_blk) != ADD_KEYS:
        got = sorted(add_blk) if isinstance(add_blk, dict) else type(add_blk).__name__
        raise CU(f"R1: add_special_tokens keys {got} != {sorted(ADD_KEYS)}", [str(got)])
    if not isinstance(add_blk["value"], bool):
        raise CU(f"R1: add_special_tokens.value must be a bool (no coercion), got "
                 f"{type(add_blk['value']).__name__}", [repr(add_blk["value"])])
    for k in ("source_file", "source_symbol"):
        if add_blk[k] is None:
            raise CU(f"R1: add_special_tokens.{k} is null", [k])
    if naming["resolves_only"] != RESOLVES_ONLY:
        raise CU(f"R1: resolves_only {naming['resolves_only']!r} != {RESOLVES_ONLY!r}",
                 [str(naming["resolves_only"])])


def validate_model_identity(decl, cand_revision, CU):
    """STRUCTURAL + semantic validation of the operator's model-identity declaration (D112),
    mirroring validate_naming: any missing key, extra key, null answer field, non-True
    authored_by_operator, a counts/bounds/pins flag that is not literal true, a bare-slug
    hf_repo_id, or a model_revision that is empty / 'main' / != cand_env's REFUSES. It supplies an
    ADDRESS, not an answer -- it cannot change what is measured (D112 b)."""
    import re   # lazy: module-level imports stay stdlib-only per the imports test
    if not isinstance(decl, dict):
        raise CU("R3: model identity declaration is not a JSON object",
                 [f"type={type(decl).__name__}"])
    keys = set(decl)
    if keys != IDENTITY_TOP_KEYS:
        raise CU(f"R3: model identity keys {sorted(keys)} != required {sorted(IDENTITY_TOP_KEYS)} "
                 f"(missing {sorted(IDENTITY_TOP_KEYS - keys)}, extra {sorted(keys - IDENTITY_TOP_KEYS)})",
                 sorted(keys))
    for k in IDENTITY_ANSWER_KEYS:
        if decl[k] is None:
            raise CU(f"R3: model identity {k} is null -- an answer field cannot be null (D112 a)",
                     [k])
    if decl["authored_by_operator"] is not True:
        raise CU(f"R3: authored_by_operator must be literal true, got "
                 f"{decl['authored_by_operator']!r}", [repr(decl["authored_by_operator"])])
    for k in ("counts_nothing", "applies_no_bound", "pins_nothing"):
        if decl[k] is not True:
            raise CU(f"R3: model identity {k} must be literal true (it counts/bounds/pins nothing, "
                     f"D112 e), got {decl[k]!r}", [repr(decl[k])])
    if not isinstance(decl["schema"], str) or not decl["schema"]:
        raise CU(f"R3: model identity schema must be a non-empty string, got {decl['schema']!r}",
                 [repr(decl["schema"])])
    repo = decl["hf_repo_id"]
    if not isinstance(repo, str) or not re.match(HF_REPO_ID_RE, repo):
        raise CU(f"R3: hf_repo_id {repo!r} is not an <owner>/<name> repo id -- a bare slug carries "
                 "no fetchable address (D112 d)", [repr(repo)])
    rev = decl["model_revision"]
    if not isinstance(rev, str) or not rev:
        raise CU(f"R3: model identity model_revision is not a non-empty string: {rev!r}", [repr(rev)])
    if rev == "main":
        raise CU("R3: model identity model_revision is the literal 'main' -- a moving ref is not a "
                 "pin", [rev])
    if rev != cand_revision:
        raise CU(f"R3: model identity model_revision {rev!r} != cand_env model_revision "
                 f"{cand_revision!r} -- the declaration must address the revision the run used",
                 [repr(rev), repr(cand_revision)])


def read_model_identity(ctx):
    """Read + validate the operator's declaration against cand_env's recorded revision. Returns the
    declaration dict on success. Raises ContractUnsatisfiable (declaration absent or invalid) so the
    resolver writes nothing. NEVER reads cand_env.base_model_id (it does not exist -- D112 c)."""
    CU = _cu()
    if not ctx.model_identity.exists():
        raise CU(f"R3: model identity declaration absent at {_rel(ctx.model_identity)} -- the "
                 "operator must NAME the base model in a file (never edit cand_env, never hardcode "
                 "an id); nothing resolved (D112 a)", [_rel(ctx.model_identity)])
    revision = _read_json(ctx.cand_env).get("model_revision")
    decl = _read_json(ctx.model_identity)
    validate_model_identity(decl, revision, CU)
    return decl


def _write_receipt_idempotent(path, obj):
    """Written ONLY on the all-clear path. Idempotent: a byte-identical rebuild is a NO-OP; a
    differing rebuild HARD-FAILS (the receipt is not editable in place)."""
    blob = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    data = blob.encode("utf-8")
    if path.exists():
        existing = path.read_bytes()
        if existing == data:
            return blob
        raise RuntimeError(
            f"IDEMPOTENCY VIOLATED: {_rel(path)} exists with different bytes than this rebuild. A "
            "differing rebuild is a HARD FAIL -- an open-items receipt is written once and never "
            "edited in place.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)   # LF, no console-codepage translation
    return blob


def resolve_open_items(ctx):
    """Run the five refusal gates, then the two observations, then write the receipt. Returns the
    receipt blob on the all-clear path; raises ContractUnsatisfiable (writing nothing) otherwise."""
    CU = _cu()

    # R1 -- the operator's answer must be a FILE that validates structurally.
    if not ctx.naming_file.exists():
        raise CU(f"R1: naming file ABSENT at {_rel(ctx.naming_file)} -- the operator must NAME the "
                 f"two sources in a file, not a chat message; nothing resolved, nothing counted "
                 "(D109 d)", [_rel(ctx.naming_file)])
    naming = _read_json(ctx.naming_file)
    validate_naming(naming, CU)

    # R2 -- contract 02's two open items must STILL be null.
    c02 = _read_json(ctx.contract_02)
    mo = c02["dataset_prompt_budget"]["measured_over"]
    if mo["chat_template"] is not None or mo["add_special_tokens"] is not None:
        raise CU(f"R2: contract 02 measured_over already resolved elsewhere (chat_template="
                 f"{mo['chat_template']!r}, add_special_tokens={mo['add_special_tokens']!r}); this "
                 "unit refuses to re-resolve an item that is no longer open",
                 [repr(mo["chat_template"]), repr(mo["add_special_tokens"])])

    # R3 -- the identity is closed by the operator's declaration (D112): a THREE-WAY agreement among
    # sources that EXIST -- contract 01 base_model_locked (READ), cand_env model_revision (READ),
    # and the declaration. cand_env.base_model_id is NOT read (it is absent, D112 c). The declaration
    # supplies the hf_repo_id ADDRESS used for the snapshot; R4 still proves it by the revision SHA.
    base_locked = _read_json(ctx.contract_01)["training"]["base_model_locked"]
    revision = _read_json(ctx.cand_env).get("model_revision")
    decl = read_model_identity(ctx)   # declaration exists + validates (incl. revision == cand_env's)
    if decl["base_model_locked"] != base_locked:
        raise CU(f"R3: declaration base_model_locked {decl['base_model_locked']!r} != contract 01 "
                 f"base_model_locked {base_locked!r} -- the declaration names a different base than "
                 "the locked one", [repr(decl["base_model_locked"]), repr(base_locked)])
    model_id = decl["hf_repo_id"]

    # R4 -- a local HF snapshot must exist for that id AT THAT REVISION (match on the revision).
    snapshot = snapshot_dir(ctx.hf_cache_hub, model_id, revision)
    snapshots = snapshot.parent
    if not snapshot.is_dir():
        found = sorted(p.name for p in snapshots.iterdir()) if snapshots.is_dir() else []
        raise CU(f"R4: no local HF snapshot for {model_id!r} at revision {revision!r} (expected "
                 f"{snapshots.parent.name}/snapshots/{revision}); snapshots found: {found}",
                 [revision] + found)

    # R5 -- the installed library must be the one the trainer will run under.
    tv_observed = ctx.observe_transformers_version()
    tv_expected = _read_json(ctx.probe_receipt)["env"]["versions"]["transformers"]
    if tv_observed != tv_expected:
        raise CU(f"R5: installed transformers {tv_observed!r} != probe receipt {tv_expected!r} "
                 f"({_rel(ctx.probe_receipt)}) -- a tokenization rule observed under a different "
                 "library is not an observation of the trainer",
                 [repr(tv_observed), repr(tv_expected)])

    # ---- OBSERVE (all five gates clear) --------------------------------------------------------
    # O1 -- chat template TEXT off the pinned snapshot's tokenizer_config.json at the NAMED key.
    ct_key = naming["chat_template"]["source_key_or_symbol"]
    tconf = _read_json(snapshot / "tokenizer_config.json")
    text = tconf.get(ct_key)
    if not isinstance(text, str):
        raise CU(f"O1: chat template key {ct_key!r} is not a string in the snapshot "
                 f"tokenizer_config.json (got {type(text).__name__}); the naming file names a key "
                 "the snapshot does not carry", [ct_key])
    ct_len = len(text)
    ct_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()   # NEVER embed the text itself

    # O2 -- add_special_tokens default off the installed tokenizer call path. Contradiction => STOP.
    declared = naming["add_special_tokens"]["value"]
    observed = ctx.observe_add_special_default(model_id, snapshot)
    if observed != declared:
        raise CU(f"O2: observed add_special_tokens default {observed!r} CONTRADICTS the naming "
                 f"file's declared value {declared!r} -- hard-fail, no repair, no 'prefer the "
                 "observation'", [repr(observed), repr(declared)])

    receipt = {
        "add_special_tokens_declared": declared,
        "add_special_tokens_observed": observed,
        "applies_no_bound": True,
        "chat_template_key": ct_key,
        "chat_template_len": ct_len,
        "chat_template_sha256": ct_sha,
        "contract_02_sha256": _sha_text(ctx.contract_02),
        "counts_nothing": True,
        "model_id": model_id,
        "model_revision": revision,
        "naming_file_sha256": _sha_text(ctx.naming_file),
        "pins_nothing": True,
        "python_version_observed": ctx.observe_python_version(),
        "snapshot_path_relative_to_cache": snapshot.relative_to(ctx.hf_cache_hub).as_posix(),
        "transformers_version_expected": tv_expected,
        "transformers_version_observed": tv_observed,
        "unit": naming["unit"],
    }
    return _write_receipt_idempotent(ctx.receipt_out, receipt)


def main():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    CU = _cu()
    try:
        blob = resolve_open_items(ResolveCtx())
    except CU as e:
        sys.stderr.write(str(e) + "\n")
        sys.exit(2)
    sys.stdout.write(blob)


if __name__ == "__main__":
    main()
