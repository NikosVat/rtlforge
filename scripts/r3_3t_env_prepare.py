"""R3-3t-env -- the R4/R5 PREFLIGHT. Reports, and (via --fetch / Part B, at unit time) makes
satisfiable, the two gates that are the APPLYING unit's to satisfy: R4 (a local HF tokenizer
snapshot at the pinned revision) and R5 (installed transformers == the probe receipt's version).
It touches NOTHING of the answer: R1 (the operator's naming file) stays shut, so no environment
work can be fitted to the retention count (D105 PROBE discipline, the same reason R3-3t-obs shipped
UNRUN). This module RESOLVES nothing, WRITES no resolution receipt, never reads or persists the
chat-template TEXT, and PINS nothing.

Everything -- every path constant, every reader, the R1 validator, the R4 snapshot lookup -- is
REUSED BY IMPORT from scripts.r3_3t_resolve_open_items: no path is re-derived and no gate is
re-implemented here. The resolver is imported LAZILY inside `_R()` (exactly as the resolver imports
ContractUnsatisfiable inside `_cu()`), so this module's own top-level imports stay stdlib-only.
Anything from huggingface_hub is imported INSIDE `do_fetch` alone.
"""
import argparse
import pathlib
import sys

# Tokenizer files ONLY -- never weights. Passed verbatim to snapshot_download's allow_patterns.
ALLOW_PATTERNS = [
    "tokenizer_config.json", "tokenizer.json", "tokenizer.model", "vocab.json",
    "merges.txt", "special_tokens_map.json", "added_tokens.json",
]
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf")

_R_CACHE = None


def _R():
    """The resolver module, imported lazily so top-level imports stay stdlib-only. It imports stdlib
    only at module level, so this is cheap and network-free."""
    global _R_CACHE
    if _R_CACHE is None:
        d = str(pathlib.Path(__file__).resolve().parent)
        if d not in sys.path:
            sys.path.insert(0, d)
        import r3_3t_resolve_open_items as R
        _R_CACHE = R
    return _R_CACHE


def evaluate_gates(ctx):
    """Evaluate R1..R5 INDEPENDENTLY (the resolver short-circuits; a board needs all five). Reuses
    the resolver's readers/validator/snapshot lookup. Returns (gates, values) where gates[g] is
    (satisfied: bool, reason: str) and values holds the literal reads for the board."""
    R = _R()
    CU = R._cu()
    gates = {}

    # R1 -- the operator's answer must be a FILE that validates structurally.
    if not ctx.naming_file.exists():
        gates["R1"] = (False, f"naming file ABSENT at {R._rel(ctx.naming_file)} "
                              "(the operator's to author; this unit must not)")
    else:
        try:
            R.validate_naming(R._read_json(ctx.naming_file), CU)
            gates["R1"] = (True, "")
        except CU as e:
            gates["R1"] = (False, str(e))
        except Exception as e:  # unreadable/invalid JSON -- still a refusal, named
            gates["R1"] = (False, f"naming file unreadable: {e}")

    # R2 -- contract 02's two open items must STILL be null.
    try:
        mo = R._read_json(ctx.contract_02)["dataset_prompt_budget"]["measured_over"]
        if mo["chat_template"] is None and mo["add_special_tokens"] is None:
            gates["R2"] = (True, "")
        else:
            gates["R2"] = (False, f"measured_over already resolved elsewhere "
                                  f"(chat_template={mo['chat_template']!r}, "
                                  f"add_special_tokens={mo['add_special_tokens']!r})")
    except Exception as e:
        gates["R2"] = (False, f"contract 02 unreadable: {e}")

    # R3 -- identity closed by the operator's declaration (D112): the three-way agreement among
    # contract 01 base_model_locked (READ), cand_env model_revision (READ), and the declaration.
    # cand_env.base_model_id is NOT read (it is absent). Reuses the resolver's validator by import.
    base_locked = model_id = revision = declared_repo_id = None
    try:
        base_locked = R._read_json(ctx.contract_01)["training"]["base_model_locked"]
    except Exception:
        pass
    try:
        revision = R._read_json(ctx.cand_env).get("model_revision")
    except Exception:
        pass
    if not ctx.model_identity.exists():
        gates["R3"] = (False, "model identity declaration absent")
    else:
        try:
            decl = R._read_json(ctx.model_identity)
            declared_repo_id = decl.get("hf_repo_id")
            R.validate_model_identity(decl, revision, CU)
            if decl["base_model_locked"] != base_locked:
                gates["R3"] = (False, f"declaration base_model_locked {decl['base_model_locked']!r} "
                                      f"!= contract 01 base_model_locked {base_locked!r}")
            else:
                model_id = decl["hf_repo_id"]
                gates["R3"] = (True, "")
        except CU as e:
            gates["R3"] = (False, str(e))
        except Exception as e:
            gates["R3"] = (False, f"model identity declaration unreadable: {e}")

    # R4 -- a local HF snapshot must exist for that id AT THAT REVISION (resolver's exact match).
    snap = None
    if model_id and isinstance(revision, str) and revision:
        snap = R.snapshot_dir(ctx.hf_cache_hub, model_id, revision)
        gates["R4"] = ((True, "") if snap.is_dir()
                       else (False, f"no local snapshot at {R._rel(snap)}"))
    elif not ctx.model_identity.exists():
        gates["R4"] = (False, "model identity declaration absent")   # same read as R3 (D112)
    else:
        gates["R4"] = (False, "no model id/revision to locate a snapshot (blocked by R3)")

    # R5 -- installed transformers must be the one the trainer will run under.
    tv_installed = ctx.observe_transformers_version()
    tv_required = None
    try:
        tv_required = R._read_json(ctx.probe_receipt)["env"]["versions"]["transformers"]
    except Exception:
        pass
    if tv_installed is None:
        gates["R5"] = (False, f"transformers not installed (required {tv_required!r})")
    elif tv_installed != tv_required:
        gates["R5"] = (False, f"installed transformers {tv_installed!r} != required {tv_required!r}")
    else:
        gates["R5"] = (True, "")

    values = {
        "hf_repo_id": declared_repo_id if declared_repo_id is not None else "ABSENT",
        "base_model_locked": base_locked,
        "model_revision": revision,
        "transformers_required": tv_required,
        "transformers_installed": tv_installed if tv_installed is not None else "ABSENT",
        "snapshot_path": (R._rel(snap) if (snap is not None and snap.is_dir()) else "ABSENT"),
    }
    return gates, values


def render_board(gates, values):
    """Deterministic, timestamp-free board so a rerun is byte-identical (idempotent)."""
    lines = ["R3-3t-env PREFLIGHT -- R1..R5 status board (a report, not a gate)"]
    for g in ("R1", "R2", "R3", "R4", "R5"):
        ok, reason = gates[g]
        lines.append(f"  {g}: SATISFIED" if ok else f"  {g}: UNSATISFIED: {reason}")
    lines.append("  ---- values read ----")
    lines.append(f"  hf_repo_id (declaration):        {values['hf_repo_id']!r}")
    lines.append(f"  base_model_locked (contract 01): {values['base_model_locked']!r}")
    lines.append(f"  model_revision (cand_env):       {values['model_revision']!r}")
    lines.append(f"  transformers required (receipt): {values['transformers_required']!r}")
    lines.append(f"  transformers installed:          {values['transformers_installed']}")
    lines.append(f"  resolved snapshot path:          {values['snapshot_path']}")
    return "\n".join(lines) + "\n"


def do_fetch(ctx, download=None):
    """Fetch ONLY the tokenizer files for base_model_id at the EXACT revision READ from cand_env,
    then VERIFY the resolved snapshot is the one whose revision matches the pin (the resolver's R4
    match) and re-print the board. Refuses (exit 2) on an empty/'main' revision, a weight file, an
    absent id/library, or a revision mismatch. Idempotent: a second fetch is a no-op, same board.
    Returns an exit code; every refusal names the gate and the missing thing, and repairs nothing."""
    R = _R()
    if not ctx.model_identity.exists():
        sys.stderr.write(f"R4 --fetch REFUSED: model identity declaration absent at "
                         f"{R._rel(ctx.model_identity)} -- the operator must NAME the base model "
                         "(never edit cand_env, never hardcode an id); nothing to fetch (D112)\n")
        return 2
    try:
        model_id = R._read_json(ctx.model_identity).get("hf_repo_id")
    except Exception as e:
        sys.stderr.write(f"R4 --fetch REFUSED: model identity declaration unreadable: {e}\n")
        return 2
    try:
        revision = R._read_json(ctx.cand_env).get("model_revision")
    except Exception as e:
        sys.stderr.write(f"R4 --fetch REFUSED: cand_env unreadable: {e}\n")
        return 2

    if not (isinstance(revision, str) and revision):
        sys.stderr.write(f"R4 --fetch REFUSED: cand_env model_revision is empty ({revision!r}) "
                         "-- refusing to fetch without a pinned revision\n")
        return 2
    if revision == "main":
        sys.stderr.write("R4 --fetch REFUSED: revision is the literal 'main' -- a moving ref is "
                         "not a pin; refusing\n")
        return 2
    if not model_id:
        sys.stderr.write(f"R4 --fetch REFUSED: hf_repo_id absent in the declaration "
                         f"{R._rel(ctx.model_identity)} -- nothing to fetch\n")
        return 2

    if download is None:
        try:
            from huggingface_hub import snapshot_download as download
        except Exception as e:
            sys.stderr.write(f"R4 --fetch REFUSED: huggingface_hub is not importable in this "
                             f"environment ({e}) -- the snapshot cannot be fetched here\n")
            return 2

    resolved = pathlib.Path(download(
        repo_id=model_id, revision=revision,
        allow_patterns=list(ALLOW_PATTERNS), cache_dir=str(ctx.hf_cache_hub),
    ))

    weights = sorted(p.name for p in resolved.rglob("*") if p.suffix in WEIGHT_SUFFIXES)
    if weights:
        sys.stderr.write(f"R4 --fetch REFUSED: weight file(s) resolved despite allow_patterns "
                         f"({weights}) -- refusing to keep weights\n")
        return 2

    snap = R.snapshot_dir(ctx.hf_cache_hub, model_id, revision)
    if not snap.is_dir():
        sys.stderr.write(f"R4 --fetch REFUSED: revision SHA mismatch -- no snapshot dir at "
                         f"{R._rel(snap)} for pinned revision {revision!r} "
                         f"(download resolved to {resolved})\n")
        return 2

    gates, values = evaluate_gates(ctx)
    sys.stdout.write(render_board(gates, values))
    return 0


def main(argv=None, ctx=None):
    ap = argparse.ArgumentParser(description="R3-3t-env R4/R5 preflight (report; never resolves).")
    ap.add_argument("--require", nargs="+", metavar="GATE",
                    help="exit 2 unless every named gate is SATISFIED; accepts only R4 R5")
    ap.add_argument("--fetch", action="store_true",
                    help="fetch ONLY the pinned tokenizer snapshot, verify it, re-print the board")
    args = ap.parse_args(argv)

    R = _R()
    if ctx is None:               # tests inject a tmp_path ctx; the CLI uses the real paths
        ctx = R.ResolveCtx()

    if args.fetch:
        return do_fetch(ctx)

    gates, values = evaluate_gates(ctx)
    board = render_board(gates, values)

    if args.require is not None:
        bad = sorted(set(args.require) - {"R4", "R5"})
        if bad:
            sys.stderr.write(f"--require accepts only R4 R5, never {bad} -- the earlier gates are "
                             "not this unit's to satisfy\n")
            return 2
        sys.stdout.write(board)
        unmet = [g for g in ("R4", "R5") if g in set(args.require) and not gates[g][0]]
        if unmet:
            sys.stderr.write(f"--require UNSATISFIED: {unmet}\n")
            return 2
        return 0

    sys.stdout.write(board)   # default: a report, exit 0 always
    return 0


if __name__ == "__main__":
    sys.exit(main())
