"""R3-2q-a — offline tests for the determinism-screen AUDIT, the consumer boundary and the
hardened kernel's provenance.

No GPU, no network, no verifier. The invariant under test: a screen that cannot be PROVEN to be an
independent, provenanced execution can never reach a consumer, and the audit says so in the one
verdict that must not be softened (SCHEMA_INSUFFICIENT).

The R3-2p suite (tests/test_r3_screen_ingest.py) is NOT touched by this file.
"""
import ast
import json
import sys
from pathlib import Path

import pytest

from sft import r3_config
from sft.eval import r3_p1_protocol as P
from sft.eval import r3_screen_audit as A
from sft.kaggle import kernel_r3 as K
from sft.kaggle import kernel_r3_baseline as B

ROOT = Path(__file__).resolve().parent.parent
KAGGLE = ROOT / "sft" / "kaggle"


# ---------------------------------------------------------------- fixtures
def _leg_a_rows(n=P.SCREEN_N):
    base = {r["id"]: r for r in P._read_jsonl(P.BASELINE_PREDS)
            if r.get("leg") == P.LEG_A and r["split"] == "public"}
    return [base[i] for i in A.expected_screen_ids(n)]


def _write(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _stamped(rows, run_id, started="2026-01-01T00:00:00Z"):
    """Rows as the HARDENED kernel emits them: every row carries the session's run stamp."""
    return [{**r, "run_id": run_id, "run_started_utc": started,
             "kernel_script": "kernel_r3_baseline.py"} for r in rows]


class _FakeTorch:
    """No-torch stand-in (the gate image has no torch): CUDA version + the VRAM release _run_leg
    performs at the end of a leg."""

    class version:            # noqa: N801 — mirrors torch.version.cuda
        cuda = "12.8"

    class cuda:               # noqa: N801
        @staticmethod
        def empty_cache():
            pass

        @staticmethod
        def memory_allocated():
            return 0


# ---------------------------------------------------------------- a. COPY CHECK verdicts
def test_copied_baseline_rows_read_copy_suspected(tmp_path):
    """Rows that carry a per-run field AND share it with Leg A cannot be two executions."""
    rows = _stamped(_leg_a_rows(), "11111111-1111-4111-8111-111111111111")
    base = _write(tmp_path / "base.jsonl", rows)
    screen = _write(tmp_path / "screen.jsonl", [dict(r) for r in rows])   # a literal copy
    rep = A.copy_check(screen, base)
    assert rep["verdict"] == A.COPY_SUSPECTED
    assert rep["raw_line_identical"] == rep["n_screen"] == P.SCREEN_N
    assert "run_id" in rep["distinguishing_fields_present"]


def test_distinct_run_stamps_read_independent(tmp_path):
    """Byte-identical COMPLETIONS with DIFFERENT run stamps is what a deterministic rerun looks
    like — the only evidence that separates a rerun from a copy."""
    rows = _leg_a_rows()
    base = _write(tmp_path / "base.jsonl", _stamped(rows, "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa"))
    screen = _write(tmp_path / "screen.jsonl",
                    _stamped(rows, "bbbbbbbb-2222-4222-8222-bbbbbbbbbbbb",
                             started="2026-01-02T03:04:05Z"))
    rep = A.copy_check(screen, base)
    assert rep["verdict"] == A.INDEPENDENT
    assert rep["completion_identical"] == P.SCREEN_N       # determinism is still visible
    assert rep["field_diffs"]["run_id"]["n_differ"] == P.SCREEN_N


def test_completion_and_task_id_only_rows_read_schema_insufficient(tmp_path):
    """The verdict that must NOT be softened into a pass: with no per-run field the artifact cannot
    answer the question at all."""
    rows = [{"id": r["id"], "completion": r["completion"], "split": "public", "leg": P.LEG_A}
            for r in _leg_a_rows()]
    base = _write(tmp_path / "base.jsonl", rows)
    screen = _write(tmp_path / "screen.jsonl", [dict(r) for r in rows])
    rep = A.copy_check(screen, base)
    assert rep["verdict"] == A.SCHEMA_INSUFFICIENT
    assert rep["distinguishing_fields_present"] == []
    assert "cannot answer the independence question" in rep["why"]


def test_the_committed_screen_reads_schema_insufficient():
    """The artifact actually on disk — R3-2r, the hardened SCREEN_N=30 run.

    The screen rows now DO carry run_id / run_started_utc / kernel_script, and 0/30 raw lines match
    Leg A, so this is demonstrably not `cp`. The verdict is STILL SCHEMA_INSUFFICIENT, because
    `distinguishing` intersects the run fields with the LEG-A key set, and the git-certified
    referent predates the hardened kernel and can never carry a run stamp. Check (a) is therefore
    unsatisfiable against this referent and NO rerun can change that. Pinned as the finding — the
    audit is NOT softened here; closing it is a decision, not a test edit."""
    rep = A.copy_check()
    assert rep["verdict"] == A.SCHEMA_INSUFFICIENT
    assert rep["completion_identical"] == P.SCREEN_N
    assert rep["raw_line_identical"] == 0
    assert rep["leg_a_key_set"] == ["completion", "id", "leg", "load_config", "split"]
    assert set(rep["screen_key_set"]) > set(rep["leg_a_key_set"])
    assert {"run_id", "run_started_utc", "kernel_script"} <= set(rep["screen_key_set"])
    assert rep["distinguishing_fields_present"] == []


# ---------------------------------------------------------------- b. SUBSET CHECK
def test_subset_check_passes_on_the_committed_screen():
    rep = A.subset_check()
    assert rep["pass"] and rep["same_set"] and rep["same_order"]
    assert rep["screen_ids"] == rep["expected_ids"] == A.expected_screen_ids()
    assert len(rep["screen_ids"]) == P.SCREEN_N


def test_wrong_30_ids_is_a_subset_hard_fail(tmp_path):
    rows = _leg_a_rows(P.SCREEN_N + 5)[5:]            # 30 rows, but the WRONG 30 tasks
    screen = _write(tmp_path / "screen.jsonl", rows)
    rep = A.subset_check(screen)
    assert not rep["pass"] and not rep["same_set"]
    assert rep["only_in_expected"] and rep["only_in_screen"]
    with pytest.raises(SystemExit, match="pre-registered task selection"):
        A.enforce_subset({"b_subset_check": rep})


def test_right_ids_in_the_wrong_order_still_fails(tmp_path):
    rows = list(reversed(_leg_a_rows()))
    rep = A.subset_check(_write(tmp_path / "screen.jsonl", rows))
    assert rep["same_set"] and not rep["same_order"] and not rep["pass"]
    with pytest.raises(SystemExit, match="pre-registered task selection"):
        A.enforce_subset({"b_subset_check": rep})


# ---------------------------------------------------------------- c. GRADE CROSS-CHECK
def test_grade_cross_check_agrees_on_the_committed_artifacts():
    rep = A.grade_check(A.expected_screen_ids())
    assert rep["pass"] and rep["disagreeing_ids"] == []
    assert rep["screen_pass_count"] == rep["leg_a_pass_count"] and rep["n_ids"] == P.SCREEN_N


def _grade_file(tmp_path, name, passes):
    p = tmp_path / name
    p.write_text(json.dumps({"splits": {"public": {
        "problems": [{"id": i, "functional_pass": v} for i, v in passes.items()]}}}),
        encoding="utf-8")
    return p


def test_grade_cross_check_reports_disagreeing_ids(tmp_path):
    ids = A.expected_screen_ids(5)
    a = {i: False for i in ids}
    b = dict(a, **{ids[2]: True})
    rep = A.grade_check(ids, _grade_file(tmp_path, "screen.json", b),
                        _grade_file(tmp_path, "lega.json", a))
    assert not rep["pass"] and rep["disagreeing_ids"] == [ids[2]]


# ---------------------------------------------------------------- d. PROVENANCE
def test_absent_screen_env_is_missing_provenance_and_creates_nothing(tmp_path):
    env = tmp_path / "screen_env.json"
    rep = A.provenance_check(env)
    assert rep["verdict"] == A.MISSING_PROVENANCE and rep["pass"] is False
    assert not env.exists(), "provenance must NEVER be auto-created — that would be inference"
    assert rep["missing_keys"] == list(A.ENV_KEYS)
    assert "INFERENCE, not measurement" in rep["why"]


def test_the_committed_screen_is_provenanced():
    """R3-2r: the operator's hardened run produced screen_env.json, so d. now PASSES.

    Updated exactly as the R3-2q-a version of this test instructed. The block was MEASURED by the
    kernel and placed byte-for-byte by r3_screen_place.py — never hand-written from the Leg A run,
    the host or the lockfile."""
    assert A.SCREEN_ENV.exists()
    rep = A.provenance_check()
    assert rep["verdict"] == A.PROVENANCED and rep["pass"]


def test_a_complete_env_block_passes(tmp_path):
    env = {k: "x" for k in A.ENV_KEYS}
    env.update(screen_n=P.SCREEN_N, kernel_script="kernel_r3_baseline.py")
    p = tmp_path / "screen_env.json"
    p.write_text(json.dumps(env), encoding="utf-8")
    assert A.provenance_check(p)["verdict"] == A.PROVENANCED


def test_a_partial_env_block_is_missing_provenance(tmp_path):
    env = {k: "x" for k in A.ENV_KEYS}
    env.update(screen_n=P.SCREEN_N, kernel_script="kernel_r3_baseline.py", bitsandbytes="")
    p = tmp_path / "screen_env.json"
    p.write_text(json.dumps(env), encoding="utf-8")
    rep = A.provenance_check(p)
    assert rep["verdict"] == A.MISSING_PROVENANCE and rep["missing_keys"] == ["bitsandbytes"]


def test_audit_env_keys_match_the_kernels():
    """The audit names the 11 keys instead of importing the kernel (R3-2q-a); they must agree."""
    assert A.ENV_KEYS == B.SCREEN_ENV_KEYS
    assert len(A.ENV_KEYS) == 11


# ---------------------------------------------------------------- e. OVERALL + idempotence
def test_overall_is_pending_rerun_and_names_every_failing_check():
    rep = A.audit()
    assert rep["overall"] == A.PENDING_RERUN
    # R3-2r: b, c and d now pass; a. is the SOLE remaining failing check.
    assert rep["failing_checks"] == [f"a.copy_check={A.SCHEMA_INSUFFICIENT}"]
    assert rep["selection_status"].startswith("PROVISIONAL")


def test_overall_is_certified_only_when_all_four_pass(tmp_path):
    rows = _leg_a_rows()
    base = _write(tmp_path / "base.jsonl", _stamped(rows, "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa"))
    screen = _write(tmp_path / "screen.jsonl",
                    _stamped(rows, "bbbbbbbb-2222-4222-8222-bbbbbbbbbbbb"))
    env = {k: "x" for k in A.ENV_KEYS}
    env.update(screen_n=P.SCREEN_N, kernel_script="kernel_r3_baseline.py")
    envp = tmp_path / "screen_env.json"
    envp.write_text(json.dumps(env), encoding="utf-8")
    rep = A.audit(screen_path=screen, baseline_path=base, env_path=envp)
    assert rep["overall"] == A.INDEPENDENT_PROVENANCED and rep["failing_checks"] == []


def test_audit_report_is_byte_for_byte_idempotent():
    """An audit that drifts between runs cannot certify anything."""
    assert A.AUDIT_OUT.exists(), "run: python sft/eval/r3_screen_audit.py --audit"
    before = A.AUDIT_OUT.read_bytes()
    assert A._render(A.audit()).encode("utf-8") == before
    assert A._render(A.audit()) == A._render(A.audit())
    assert A.main(["--check"]) == 0
    assert A.AUDIT_OUT.read_bytes() == before


# ---------------------------------------------------------------- the consumer boundary
def test_reading_the_selection_hard_fails_while_the_audit_is_pending():
    with pytest.raises(SystemExit, match="PROVISIONAL and must not be consumed"):
        A.require_certified_selection()


def test_reading_the_selection_hard_fails_when_no_audit_exists(tmp_path):
    with pytest.raises(SystemExit, match="may not be read until the screen has been audited"):
        A.require_certified_selection(audit_path=tmp_path / "nope.json")


def test_a_certified_audit_releases_the_selection(tmp_path):
    ok = tmp_path / "screen_audit.json"
    ok.write_text(json.dumps({"overall": A.INDEPENDENT_PROVENANCED, "failing_checks": []}),
                  encoding="utf-8")
    sel = A.require_certified_selection(audit_path=ok)
    assert sel["label"] == P.DETERMINISTIC_4BIT      # unchanged: R3-2p's file is left alone


def test_the_audit_module_is_the_only_reader_of_protocol_selected():
    """Any consumer must route through require_certified_selection(). A module that opens the file
    directly would bypass the certification gate entirely."""
    allowed = {"sft/eval/r3_screen_audit.py",       # defines the boundary
               "sft/eval/r3_screen_ingest.py"}      # WRITES it (SELECTED_OUT)
    offenders = []
    for p in list(ROOT.glob("sft/**/*.py")) + list(ROOT.glob("scripts/**/*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if rel in allowed:
            continue
        if "protocol_selected" in p.read_text(encoding="utf-8"):
            offenders.append(rel)
    assert offenders == [], (
        f"{offenders} reference protocol_selected.json directly — go through "
        "r3_screen_audit.require_certified_selection() so an uncertified screen cannot be consumed")


# ---------------------------------------------------------------- the HARDENED kernel
def test_screen_env_emits_all_eleven_keys(monkeypatch):
    """A mocked session: no GPU, no model. All 11 keys must RESOLVE."""
    import importlib.metadata as md
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())
    monkeypatch.setattr(md, "version", lambda name: f"{name}-9.9.9")
    monkeypatch.setitem(B.LAST_LOAD, "model_revision", "0123456789abcdef")
    env = B._screen_env(P.SCREEN_N)
    assert all(env.get(k) not in (None, "") for k in B.SCREEN_ENV_KEYS)
    assert env["cuda"] == "12.8" and env["torch"] == "torch-9.9.9"
    assert env["screen_n"] == P.SCREEN_N == 30
    assert env["kernel_script"] == "kernel_r3_baseline.py"
    assert env["kaggle_kernel_slug"] == "rtlforge-r3-2d-r3-baseline"   # build_and_push's rule
    assert env["run_started_utc"].endswith("Z") and env["run_id"]


def test_screen_env_refuses_partial_provenance(monkeypatch):
    """Never emit a block with a hole in it — that is the invitation to reconstruct."""
    import importlib.metadata as md
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())
    monkeypatch.setattr(md, "version", lambda name: f"{name}-9.9.9")
    monkeypatch.setitem(B.LAST_LOAD, "model_revision", None)     # unresolvable
    with pytest.raises(SystemExit, match="SCREEN PROVENANCE UNRESOLVED"):
        B._screen_env(P.SCREEN_N)


def test_every_emitted_row_carries_the_three_run_stamps(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())
    monkeypatch.setattr(B, "_load_base", lambda cfg: (None, None, dict(cfg)))
    monkeypatch.setattr(B, "_greedy", lambda m, t, p: "x")
    (tmp_path / "public.jsonl").write_text(
        "".join(json.dumps({"id": f"p{i}", "prompt": f"t{i}"}) + "\n" for i in range(3)),
        encoding="utf-8")
    out = tmp_path / "screen.jsonl"
    B._run_leg(B.LEG_A, str(tmp_path), str(out), (("public.jsonl", "public"),),
               limit=3, budget_total=3)
    rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 3
    assert all({"run_id", "run_started_utc", "kernel_script"} <= set(r) for r in rows)
    assert len({r["run_id"] for r in rows}) == 1                      # ONE id per session
    assert all(r["kernel_script"] == "kernel_r3_baseline.py" for r in rows)
    assert all(r["run_started_utc"].endswith("Z") for r in rows)


def test_the_screen_path_no_longer_skips_the_leg_guard_or_provenance():
    """R3-2o's early return skipped the LEG invariant and every artifact write after it
    (screen_skiplist.json). The guard is hoisted and the screen path writes its own provenance."""
    src = (KAGGLE / "kernel_r3_baseline.py").read_text(encoding="utf-8")
    body = src.split("def main()", 1)[1]
    assert body.index("bad LEG=") < body.index("if SCREEN_N:"), \
        "the LEG config invariant must be asserted BEFORE the screen branch, not after it"
    screen_block = body.split("if SCREEN_N:", 1)[1].split("out_path =", 1)[0]
    for token in ("_screen_env(", "SCREEN_ENV_NAME", "_dump_pip_freeze()",
                  "assert_arm_load_config("):
        assert token in screen_block, f"screen path no longer runs {token}"


def test_screen_path_provenance_and_pip_freeze_happen_BEFORE_the_return():
    """R3-2q-b: presence is not enough — ORDER is the property. The R3-2q-a return is kept (deleting
    it would fall through into legs A+B), so everything that makes a screen certifiable must sit
    ahead of it: the rows, the load-config assertion, the 11-key block, both provenance channels and
    _dump_pip_freeze()."""
    src = (KAGGLE / "kernel_r3_baseline.py").read_text(encoding="utf-8")
    block = src.split("def main()", 1)[1].split("if SCREEN_N:", 1)[1].split("out_path =", 1)[0]
    order = [block.index(t) for t in (
        "_run_leg(",                 # rows written (each stamped run_id/started/kernel_script)
        "assert_arm_load_config(",   # the load actually performed is still the arm's
        "_screen_env(",              # 11 keys resolved, or a loud abort
        "[screen_env] ",             # channel 1: stdout
        "SCREEN_ENV_NAME",           # channel 2: the file
        "_dump_pip_freeze()",        # the full lock, as the baseline path gets
        "\n        return",          # ... and only then the return
    )]
    assert order == sorted(order), f"screen-path statements are out of order: {order}"


def test_mode_banner_is_the_first_stdout_line_and_names_the_path():
    """R3-2q-b: run 2 executed the baseline path and the run page never said so in one line."""
    tree = ast.parse((KAGGLE / "kernel_r3_baseline.py").read_text(encoding="utf-8"))
    guard = next(n for n in tree.body
                 if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
                 and getattr(n.test.left, "id", "") == "__name__")
    printed = [a.id for s in guard.body if isinstance(s, ast.Expr)
               and isinstance(s.value, ast.Call) and getattr(s.value.func, "id", "") == "print"
               for a in s.value.args if isinstance(a, ast.Name)]
    assert printed[:2] == ["MODE_BANNER", "KERNEL_IDENTITY"], printed
    assert B.MODE_BANNER.startswith(
        f"[mode] SCREEN_N={B.SCREEN_N} path={B.RUN_PATH} kernel_script=kernel_r3_baseline.py "
        f"run_id={B.RUN_ID}")
    assert B.RUN_PATH == "baseline"                      # SCREEN_N=0 in the committed repo copy
    assert B._run_stamp()["run_id"] == B.RUN_ID          # banner and rows name ONE run


def test_the_row_writer_refuses_the_baseline_artifact_on_a_screen_run(tmp_path, monkeypatch):
    """Structural, not control-flow: _run_leg itself refuses, so a future reordering of main()
    cannot let a screen append 30 rows to the frozen Leg A referent."""
    monkeypatch.setattr(B, "SCREEN_N", 30)
    (tmp_path / "public.jsonl").write_text(
        json.dumps({"id": "p0", "prompt": "t0"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=f"REFUSING to write {B.OUT_NAME}"):
        B._run_leg(B.LEG_A, str(tmp_path), str(tmp_path / B.OUT_NAME),
                   (("public.jsonl", "public"),), limit=1, budget_total=1)


def test_wiring_trace_records_that_the_matcher_did_not_break():
    """The forensic finding this unit turns on — pinned so a future summary cannot soften it."""
    rep = json.loads((ROOT / "sft/runs/r3_baseline/screen_wiring_trace.json")
                     .read_text(encoding="utf-8"))
    assert rep["decisive_evidence"]["staged_lines"]["38"] == "SCREEN_N = 0   # SCREEN_N_LINE"
    assert rep["root_cause"]["verdict"].startswith("THE MATCHER DID NOT BREAK")
    assert rep["containment"]["run_2_ingested"] is False
    assert rep["containment"]["r3_baseline_preds_352_sha256"] == \
        P.IMMUTABLE_SHAS["r3_baseline_preds_352"]


def test_skiplist_records_no_row_stamping_or_validation_skip():
    rep = json.loads(A.SKIPLIST.read_text(encoding="utf-8"))
    assert rep["verdict"]["category_ii_row_stamping_or_validation_skipped"] == "NONE"
    cats = {s["category"] for s in rep["skipped_statements"]}
    assert "ii" not in cats
    assert any(s["category"] == "iii" and s["flag"] for s in rep["skipped_statements"])


# ---------------------------------------------------------------- the dtype migration
def _load_base_kwargs() -> set[str]:
    """The keys of the `kw = {...}` dict _load_base passes to from_pretrained. AST, not string
    search — the migration is documented in a comment that mentions the old name."""
    tree = ast.parse((KAGGLE / "kernel_r3.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "_load_base")
    for node in ast.walk(fn):
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
                and any(getattr(t, "id", "") == "kw" for t in node.targets)):
            return {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
    raise AssertionError("_load_base no longer builds a `kw` dict for from_pretrained")


def test_load_base_uses_dtype_not_the_deprecated_torch_dtype():
    kw = _load_base_kwargs()
    assert "dtype" in kw and "torch_dtype" not in kw, kw


def test_dtype_migration_preserves_nf4_and_double_quant_false():
    """The rename must not move the load — that would re-open the D39 confound."""
    assert K.R3_ARM_LOAD_CONFIG["quant_type"] == "nf4"
    assert K.R3_ARM_LOAD_CONFIG["load_in_4bit"] is True
    assert K.R3_ARM_LOAD_CONFIG["double_quant"] is False
    assert K.R3_ARM_LOAD_CONFIG["dtype"] == K.R3_ARM_LOAD_CONFIG["compute_dtype"] == "float16"
    assert K.assert_arm_load_config(dict(K.R3_ARM_LOAD_CONFIG)) == K.R3_ARM_LOAD_CONFIG
    for bad in ({"double_quant": True}, {"quant_type": "fp4"}, {"load_in_4bit": False},
                {"dtype": "bfloat16"}):
        with pytest.raises(SystemExit, match="ARM LOAD CONFIG DRIFT"):
            K.assert_arm_load_config({**K.R3_ARM_LOAD_CONFIG, **bad})


# ---------------------------------------------------------------- the shared constants module
def test_the_kernels_and_the_verifier_read_ONE_config():
    assert K.R3_ARM_LOAD_CONFIG is r3_config.R3_ARM_LOAD_CONFIG
    assert B.R3_ARM_LOAD_CONFIG is r3_config.R3_ARM_LOAD_CONFIG
    assert K.LOAD_CONFIG is r3_config.R3_ARM_LOAD_CONFIG
    assert B.LEG_A_SPLITS is r3_config.LEG_A_SPLITS


def test_the_offline_screen_modules_import_no_kernel_code():
    """The hermetic verifier must not execute kernel code: importing a kernel prints a banner, runs
    _bootstrap_payload(), sets PYTORCH_CUDA_ALLOC_CONF and reads SMOKE/LEG/SCREEN_N from env."""
    for mod in ("sft/eval/r3_screen_ingest.py", "sft/eval/r3_screen_audit.py"):
        tree = ast.parse((ROOT / mod).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):        # module level AND inside functions
            if isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
            elif isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
        offenders = sorted(m for m in imported if m.split(".")[:2] == ["sft", "kaggle"])
        assert offenders == [], f"{mod} still imports kernel code: {offenders}"


def test_r3_config_is_side_effect_free():
    """No prints, no calls, no env reads at module level — it is constants and nothing else."""
    tree = ast.parse((ROOT / "sft" / "r3_config.py").read_text(encoding="utf-8"))
    for node in tree.body:
        assert isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr)), type(node).__name__
        if isinstance(node, ast.Expr):
            assert isinstance(node.value, ast.Constant), "only the docstring may be a bare Expr"


def test_importing_a_kernel_prints_no_banner(capsys):
    """The double banner (R3-2q-a step 2): the identity print is now __main__-guarded."""
    import importlib
    capsys.readouterr()
    for mod in ("sft.kaggle.kernel_r3", "sft.kaggle.kernel_r3_baseline"):
        importlib.reload(sys.modules[mod])
    assert "[kernel] unit=" not in capsys.readouterr().out


# ---------------------------------------------------------------- immutability (DoD)
def test_grade_base_4bit_sha_unchanged_by_this_unit():
    assert P.immutable_shas()["grade_base_4bit"] == P.IMMUTABLE_SHAS["grade_base_4bit"]
    assert P.immutable_shas() == P.IMMUTABLE_SHAS


def test_this_unit_produced_no_r3_number():
    assert P.assert_no_r3_number() == []
