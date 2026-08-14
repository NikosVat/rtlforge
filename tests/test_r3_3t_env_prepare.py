"""R3-3t-env preflight tests -- pure Python, NO network, ZERO new skips.

Every test uses hand-written tmp_path stand-ins; the --fetch download is INJECTED as a fake that
never touches the network. Covers: board rendering for each gate state; --require exit codes;
--fetch refusals (empty/'main' revision, weight suffix, revision-SHA mismatch); the allow_patterns
call-level assertion; idempotent second --fetch; stdout carries no injected chat-template body;
module-level imports are stdlib only; the naming/receipt paths are in no write context; both real
contracts are unchanged across a full run; and the Part-B pin equals the receipt (or the disclosure
file stands in for a reverted Part B -- no bare skip either way).
"""
import ast
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "r3_3t_env_prepare.py"
PROBE_RECEIPT = ROOT / "docs" / "evidence" / "r3" / "probe_receipt_15388122.json"
DISCLOSURE = ROOT / "docs" / "evidence" / "r3" / "env_r5_disclosure_01.txt"


def _load():
    spec = importlib.util.spec_from_file_location("r3_3t_env_prepare", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ENV = _load()
R = ENV._R()   # the resolver module, reused by import (readers, validator, snapshot_dir, ResolveCtx)

MODEL_ID = "acme/tok-7b"
REVISION = "deadbeefcafe0001deadbeefcafe0001deadbeef"
TVER = "9.9.9-test"
SENTINEL = "SENTINEL-CHAT-TEMPLATE-{%-body-<|im_start|>-should-never-print"


def _wj(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _valid_naming():
    return {
        "unit": "R3-3t",
        "authored_by_operator": True,
        "chat_template": {"source_file": "f", "source_key_or_symbol": "chat_template",
                          "applied_through": "x"},
        "add_special_tokens": {"value": True, "source_file": "f", "source_symbol": "s"},
        "resolves_only": ["measured_over.chat_template", "measured_over.add_special_tokens"],
    }


def _ctx(tmp_path, *, naming="MISSING", c02=(None, None), cand_id=MODEL_ID, revision=REVISION,
         c01_base=MODEL_ID, snapshot=True, tver_installed=TVER, tver_receipt=TVER, ct_body="X"):
    d = tmp_path
    nf = d / "naming.json"
    if naming == "VALID":
        _wj(nf, _valid_naming())
    elif naming != "MISSING":
        _wj(nf, naming)
    c01 = d / "c01.json"
    _wj(c01, {"training": {"base_model_locked": c01_base}})
    c02f = d / "c02.json"
    _wj(c02f, {"dataset_prompt_budget": {"measured_over":
              {"chat_template": c02[0], "add_special_tokens": c02[1]}}})
    cand = d / "cand.json"
    _wj(cand, {"model_revision": revision})   # cand_env records NO base_model_id (D112 c)
    ident = d / "identity.json"               # the operator's model-identity declaration
    if cand_id is not None:
        _wj(ident, {"hf_repo_id": cand_id, "base_model_locked": cand_id, "model_revision": revision,
                    "provenance": "t", "authored_by_operator": True, "schema": "r3_model_identity_01",
                    "counts_nothing": True, "applies_no_bound": True, "pins_nothing": True})
    elif ident.exists():                      # a prior call reused this tmp_path -> declaration absent
        ident.unlink()
    probe = d / "probe.json"
    _wj(probe, {"env": {"versions": {"transformers": tver_receipt}}})
    hub = d / "hub"
    hub.mkdir(parents=True, exist_ok=True)
    if snapshot and cand_id is not None and revision:
        snap = R.snapshot_dir(hub, cand_id, revision)
        snap.mkdir(parents=True, exist_ok=True)
        _wj(snap / "tokenizer_config.json", {"chat_template": ct_body})
    return R.ResolveCtx(
        naming_file=nf, model_identity=ident, contract_01=c01, contract_02=c02f, cand_env=cand,
        probe_receipt=probe, hf_cache_hub=hub, receipt_out=d / "receipt.json",
        observe_transformers_version=lambda: tver_installed,
        observe_python_version=lambda: "3.11.9",
        observe_add_special_default=lambda mid, sp: True)


def _fake_download(*, resolved_rev=None, weights=None, tokenizer=True):
    """A network-free stand-in for huggingface_hub.snapshot_download. Records its kwargs and lays
    files under <cache_dir>/models--<id>/snapshots/<rev>. resolved_rev forces a mismatch."""
    calls = {}

    def dl(**kwargs):
        calls.update(kwargs)
        rev = resolved_rev if resolved_rev is not None else kwargs["revision"]
        snap = R.snapshot_dir(kwargs["cache_dir"], kwargs["repo_id"], rev)
        snap.mkdir(parents=True, exist_ok=True)
        if tokenizer:
            _wj(snap / "tokenizer_config.json", {"chat_template": "X"})
            (snap / "tokenizer.json").write_text("{}", encoding="utf-8")
        for w in (weights or []):
            (snap / w).write_text("BINARY", encoding="utf-8")
        return str(snap)

    dl.calls = calls
    return dl


# ---- board rendering, one branch per gate ------------------------------------------------------

def test_board_r1_absent_rest_satisfiable(tmp_path):
    gates, values = ENV.evaluate_gates(_ctx(tmp_path))          # naming MISSING, R2..R5 clear
    assert gates["R1"][0] is False and "ABSENT" in gates["R1"][1]
    assert gates["R2"][0] and gates["R3"][0] and gates["R4"][0] and gates["R5"][0]
    board = ENV.render_board(gates, values)
    assert "R1: UNSATISFIED" in board and "R4: SATISFIED" in board and "R5: SATISFIED" in board
    assert values["snapshot_path"].replace("\\", "/").endswith("snapshots/" + REVISION)


def test_board_r1_satisfied_when_naming_valid(tmp_path):
    gates, _ = ENV.evaluate_gates(_ctx(tmp_path, naming="VALID"))
    assert gates["R1"][0] is True


def test_board_r2_unsatisfied_when_resolved(tmp_path):
    gates, _ = ENV.evaluate_gates(_ctx(tmp_path, c02=("already", None)))
    assert gates["R2"][0] is False and "already" in gates["R2"][1]


def test_board_r3_unsatisfied_on_mismatch_and_absent(tmp_path):
    # declaration disagrees with contract 01's locked base -> R3 names the disagreement
    g1, _ = ENV.evaluate_gates(_ctx(tmp_path, cand_id="wrong/model", snapshot=False))
    assert g1["R3"][0] is False and "wrong/model" in g1["R3"][1]
    # declaration absent (cand_id None -> _ctx writes none) -> R3 names the missing declaration
    g2, _ = ENV.evaluate_gates(_ctx(tmp_path, cand_id=None, snapshot=False))
    assert g2["R3"][0] is False and "declaration absent" in g2["R3"][1]


def test_board_r4_unsatisfied_without_snapshot(tmp_path):
    gates, values = ENV.evaluate_gates(_ctx(tmp_path, snapshot=False))
    assert gates["R4"][0] is False and "no local snapshot" in gates["R4"][1]
    assert values["snapshot_path"] == "ABSENT"


def test_board_r5_unsatisfied_absent_and_mismatch(tmp_path):
    g1, v1 = ENV.evaluate_gates(_ctx(tmp_path, tver_installed=None))
    assert g1["R5"][0] is False and "not installed" in g1["R5"][1] \
        and v1["transformers_installed"] == "ABSENT"
    g2, _ = ENV.evaluate_gates(_ctx(tmp_path, tver_installed="0.0.0-other"))
    assert g2["R5"][0] is False and "0.0.0-other" in g2["R5"][1]


# ---- --require exit codes ----------------------------------------------------------------------

def test_require_exit0_when_r4_r5_satisfied(tmp_path, capsys):
    rc = ENV.main(["--require", "R4", "R5"], ctx=_ctx(tmp_path))
    assert rc == 0
    assert "R4: SATISFIED" in capsys.readouterr().out


def test_require_exit2_when_r5_unsatisfied(tmp_path, capsys):
    rc = ENV.main(["--require", "R4", "R5"], ctx=_ctx(tmp_path, tver_installed=None))
    assert rc == 2
    assert "UNSATISFIED" in capsys.readouterr().err


def test_require_rejects_earlier_gates(tmp_path, capsys):
    rc = ENV.main(["--require", "R1"], ctx=_ctx(tmp_path))
    assert rc == 2
    assert "only R4 R5" in capsys.readouterr().err


# ---- --fetch: refusals, allow_patterns, mismatch, idempotency ----------------------------------

def test_fetch_refuses_empty_revision(tmp_path, capsys):
    rc = ENV.do_fetch(_ctx(tmp_path, revision="", snapshot=False), download=_fake_download())
    assert rc == 2 and "model_revision is empty" in capsys.readouterr().err


def test_fetch_refuses_main_revision(tmp_path, capsys):
    rc = ENV.do_fetch(_ctx(tmp_path, revision="main", snapshot=False), download=_fake_download())
    assert rc == 2 and "'main'" in capsys.readouterr().err


def test_fetch_success_uses_tokenizer_only_allow_patterns(tmp_path, capsys):
    ctx = _ctx(tmp_path, snapshot=False)
    dl = _fake_download()
    rc = ENV.do_fetch(ctx, download=dl)
    assert rc == 0
    assert "R4: SATISFIED" in capsys.readouterr().out
    # call-level: allow_patterns is exactly the tokenizer list and carries NO weight suffix
    assert dl.calls["allow_patterns"] == ENV.ALLOW_PATTERNS
    assert dl.calls["revision"] == REVISION and dl.calls["repo_id"] == MODEL_ID
    assert all(not p.endswith(ENV.WEIGHT_SUFFIXES) for p in dl.calls["allow_patterns"])


def test_fetch_refuses_weight_suffix(tmp_path, capsys):
    ctx = _ctx(tmp_path, snapshot=False)
    dl = _fake_download(weights=["model.safetensors"])
    rc = ENV.do_fetch(ctx, download=dl)
    assert rc == 2
    err = capsys.readouterr().err
    assert "weight file" in err and "model.safetensors" in err


def test_fetch_refuses_revision_mismatch(tmp_path, capsys):
    ctx = _ctx(tmp_path, snapshot=False)
    dl = _fake_download(resolved_rev="0000badsha0000badsha0000badsha0000badsha")
    rc = ENV.do_fetch(ctx, download=dl)
    assert rc == 2 and "revision SHA mismatch" in capsys.readouterr().err


def test_fetch_idempotent_byte_identical_board(tmp_path, capsys):
    ctx = _ctx(tmp_path, snapshot=False)
    assert ENV.do_fetch(ctx, download=_fake_download()) == 0
    first = capsys.readouterr().out
    assert ENV.do_fetch(ctx, download=_fake_download()) == 0
    second = capsys.readouterr().out
    assert first == second and "R4: SATISFIED" in first


def test_stdout_never_carries_chat_template_body(tmp_path, capsys):
    # Inject a sentinel chat-template body into the snapshot; neither the board nor a fetch reads it.
    ctx = _ctx(tmp_path, snapshot=True, ct_body=SENTINEL)
    ENV.main([], ctx=ctx)
    ENV.do_fetch(ctx, download=_fake_download())
    assert SENTINEL not in capsys.readouterr().out


# ---- provenance / discipline over the source ---------------------------------------------------

def test_toplevel_imports_are_stdlib_only():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    allowed = {"argparse", "pathlib", "sys"}
    roots = set()
    for node in tree.body:   # MODULE-LEVEL import nodes ONLY
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= allowed, f"non-stdlib top-level import(s): {sorted(roots - allowed)}"
    for banned in ("transformers", "huggingface_hub", "torch", "trl", "inspect",
                   "r3_3t_resolve_open_items"):
        assert banned not in roots, f"{banned} must not be a top-level import"


def test_naming_and_receipt_paths_in_no_write_context():
    """The preflight must never persist the operator's answer or the resolution receipt."""
    src = SCRIPT.read_text(encoding="utf-8")
    assert "open_items_resolution_01" not in src       # the receipt filename never appears here
    assert "r3_open_items_naming_01" not in src         # the naming file is reached only via ctx
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            assert name not in ("write_text", "write_bytes"), \
                f"unexpected write call at line {node.lineno}"
            if name == "open":
                for a in node.args[1:]:
                    if isinstance(a, ast.Constant) and "w" in str(a.value):
                        raise AssertionError(f"write-mode open at line {node.lineno}")


def test_both_contracts_unchanged_across_a_full_run(capsys):
    c01, c02 = R.CONTRACT_01, R.CONTRACT_02
    before = (c01.stat().st_mtime_ns, c02.stat().st_mtime_ns)
    rc = ENV.main([])          # default board over the REAL paths -- reads only
    capsys.readouterr()
    after = (c01.stat().st_mtime_ns, c02.stat().st_mtime_ns)
    assert rc == 0 and before == after, "a contract mtime changed across a preflight run"


def test_pyproject_pin_equals_receipt_or_disclosure_present():
    """Part B: if transformers=<receipt version> resolved, pyproject carries that exact pin; if it
    did NOT resolve, Part B reverted and left the verbatim-stderr disclosure file instead. No skip:
    exactly one branch holds and each asserts."""
    ver = json.loads(PROBE_RECEIPT.read_text(encoding="utf-8"))["env"]["versions"]["transformers"]
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if DISCLOSURE.exists():
        assert DISCLOSURE.read_text(encoding="utf-8").strip(), "disclosure file is empty"
        assert f"transformers=={ver}" not in pyproject, "reverted but the pin is still in pyproject"
    else:
        assert f'"transformers=={ver}"' in pyproject, \
            f"Part B landed but pyproject lacks transformers=={ver}"
