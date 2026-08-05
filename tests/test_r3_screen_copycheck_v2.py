"""R3-2s — ADVERSARIAL fixtures for copy-check SPEC v2 (D63).

Every row here is SYNTHETIC and every file is under tmp_path. Nothing in this module reads
sft/data/*.jsonl or any other live artifact: a spec exercised against the file it judges proves
nothing about that file, and this suite is the reason the v2 verdict on the real screen can be
believed. Enforced by test_no_audit_test_reads_the_live_screen_artifact, which also covers
tests/test_r3_screen_audit.py.

One fixture per v2 label, plus the two release shapes:

    SCHEMA_INSUFFICIENT | STAMP_INCOHERENT | STAMP_ENV_MISMATCH | COPY_SUSPECTED
    COPY_INDISTINGUISHABLE | KEYSET_DRIFT | DISTINGUISHABLE (30/30 and 28/30)
"""
import json
from pathlib import Path

import pytest

from sft.eval import r3_p1_protocol as P
from sft.eval import r3_screen_audit as A

RUN_A = "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa"
RUN_B = "bbbbbbbb-2222-4222-8222-bbbbbbbbbbbb"
STARTED = "2026-01-02T03:04:05Z"


# ---------------------------------------------------------------- synthetic artifacts
def _base_rows(n=P.SCREEN_N):
    """Leg-A-SHAPED rows: exactly the frozen referent's five keys, no run stamp. Synthetic."""
    return [{"id": f"Prob{i:03d}_syn", "split": "public", "completion": f"module m{i}; endmodule",
             "leg": P.LEG_A, "load_config": {"load_in_4bit": True, "quant_type": "nf4"}}
            for i in range(n)]


def _stamp(rows, run_id, started=STARTED):
    """Rows as the hardened kernel emits them — the stamp on every row."""
    return [{**r, "run_id": run_id, "run_started_utc": started,
             "kernel_script": "kernel_r3_baseline.py"} for r in rows]


def _write(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _env(tmp_path, run_id=RUN_B):
    p = tmp_path / "screen_env.json"
    p.write_text(json.dumps({"run_id": run_id, "screen_n": P.SCREEN_N,
                             "kernel_script": "kernel_r3_baseline.py"}), encoding="utf-8")
    return p


def _case(tmp_path, screen_rows, base_rows=None, env_run_id=RUN_B):
    """One synthetic (screen, Leg A, provenance) triple -> the v2 verdict."""
    base = _write(tmp_path / "base.jsonl", base_rows if base_rows is not None else _base_rows())
    screen = _write(tmp_path / "screen.jsonl", screen_rows)
    return A.copy_check(screen, base, _env(tmp_path, env_run_id))


# ---------------------------------------------------------------- 1. SCHEMA_INSUFFICIENT
def test_literal_cp_of_leg_a_is_schema_insufficient(tmp_path):
    """The base adversary: `cp` the referent onto the screen path. No stamps -> the artifact cannot
    answer the independence question at all, which is worse than answering 'no'."""
    rows = _base_rows()
    rep = _case(tmp_path, [dict(r) for r in rows], rows)
    assert rep["verdict"] == A.SCHEMA_INSUFFICIENT
    assert rep["missing_run_fields"] == sorted(A.RUN_FIELDS)
    assert rep["completion_identical"] is None, "no determinism signal off a failed copy check"
    assert rep["copy_check_spec"] == "v2"


def test_one_unstamped_row_among_thirty_is_still_schema_insufficient(tmp_path):
    """EVERY row must be stamped — a single hole is where a copied row hides."""
    rows = _stamp(_base_rows(), RUN_B)
    rows[17] = {k: v for k, v in rows[17].items() if k != "run_id"}
    rep = _case(tmp_path, rows)
    assert rep["verdict"] == A.SCHEMA_INSUFFICIENT and rep["missing_run_fields"] == ["run_id"]


def test_present_but_empty_stamp_is_schema_insufficient(tmp_path):
    """Present-but-empty is the same hole with a lid on it."""
    rows = _stamp(_base_rows(), RUN_B)
    rows[3]["run_started_utc"] = ""
    rep = _case(tmp_path, rows)
    assert rep["verdict"] == A.SCHEMA_INSUFFICIENT
    assert rep["missing_run_fields"] == ["run_started_utc"]


# ---------------------------------------------------------------- 2. STAMP_INCOHERENT
def test_two_distinct_run_ids_read_stamp_incoherent(tmp_path):
    """One file is one execution. Two run_ids means rows from two runs were merged."""
    rows = _stamp(_base_rows(), RUN_B)
    for r in rows[:10]:
        r["run_id"] = RUN_A
    rep = _case(tmp_path, rows)
    assert rep["verdict"] == A.STAMP_INCOHERENT
    assert rep["screen_run_ids"] == sorted([RUN_A, RUN_B])
    assert rep["completion_identical"] is None


# ---------------------------------------------------------------- 3. STAMP_ENV_MISMATCH
def test_rows_stamped_with_a_run_the_env_does_not_name(tmp_path):
    """The stamp is only evidence if it is tied to a provenance block the SAME session emitted."""
    rep = _case(tmp_path, _stamp(_base_rows(), RUN_A), env_run_id=RUN_B)
    assert rep["verdict"] == A.STAMP_ENV_MISMATCH
    assert rep["env_run_id"] == RUN_B and rep["screen_run_ids"] == [RUN_A]


def test_absent_screen_env_cannot_confirm_the_stamp(tmp_path):
    """No provenance file -> env_run_id is None -> the stamp confirms nothing. The audit still does
    NOT create the file (check d.'s invariant, restated here as a boundary)."""
    base = _write(tmp_path / "base.jsonl", _base_rows())
    screen = _write(tmp_path / "screen.jsonl", _stamp(_base_rows(), RUN_B))
    missing = tmp_path / "nope.json"
    rep = A.copy_check(screen, base, missing)
    assert rep["verdict"] == A.STAMP_ENV_MISMATCH and rep["env_run_id"] is None
    assert not missing.exists()


# ---------------------------------------------------------------- 4. COPY_SUSPECTED
def test_leg_a_row_carrying_the_screen_run_id_is_copy_suspected(tmp_path):
    """Two executions cannot share a run stamp. If the referent carries the screen's run_id, one
    file was made from the other."""
    base = _stamp(_base_rows(), RUN_B)          # the referent itself carries THAT run's stamp
    rep = _case(tmp_path, _stamp(_base_rows(), RUN_B), base)
    assert rep["verdict"] == A.COPY_SUSPECTED
    assert len(rep["leg_a_rows_with_screen_run_id"]) == P.SCREEN_N


def test_a_single_tainted_leg_a_row_is_enough(tmp_path):
    base = _base_rows()
    base[5] = {**base[5], "run_id": RUN_B}
    rep = _case(tmp_path, _stamp(_base_rows(), RUN_B), base)
    assert rep["verdict"] == A.COPY_SUSPECTED
    assert rep["leg_a_rows_with_screen_run_id"] == [base[5]["id"]]


# ---------------------------------------------------------------- 5. COPY_INDISTINGUISHABLE
def test_a_verbatim_leg_a_raw_line_spliced_into_a_stamped_file_is_caught(tmp_path):
    """A row emitted by the stamping kernel ALWAYS differs from the unstamped referent line, so a
    byte-identical raw line is a verbatim copy spliced into an otherwise stamped file. The
    unstamped splice trips check 1 first — first failure wins, and either label refuses the file."""
    base = _base_rows()
    basep = _write(tmp_path / "base.jsonl", base)
    lines = [json.dumps(r) for r in _stamp(base, RUN_B)]
    lines[9] = json.dumps(base[9])                       # <- literally the referent's line
    screen = tmp_path / "screen.jsonl"
    screen.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rep = A.copy_check(screen, basep, _env(tmp_path))
    assert rep["verdict"] == A.SCHEMA_INSUFFICIENT
    assert rep["raw_line_identical"] == 1


def test_a_stamped_referent_copied_verbatim_is_refused_by_check_4_first(tmp_path):
    """A byte-for-byte `cp` of a STAMPED referent. Check 5 is written to catch this, but check 4
    reaches it first — see the unreachability proof below. Either way the file is REFUSED, which is
    the property that matters; the label is recorded so a future reader is not surprised by it."""
    basep = _write(tmp_path / "base.jsonl", _stamp(_base_rows(), RUN_A))
    screen = tmp_path / "screen.jsonl"
    screen.write_text(basep.read_text(encoding="utf-8"), encoding="utf-8")
    rep = A.copy_check(screen, basep, _env(tmp_path, RUN_A))
    assert rep["verdict"] == A.COPY_SUSPECTED
    assert rep["raw_line_identical"] == P.SCREEN_N
    assert rep["completion_identical"] is None


def test_copy_indistinguishable_is_an_UNREACHABLE_residual_guard_under_the_frozen_order(tmp_path):
    """PROOF, recorded rather than papered over: under the D63 evaluation order, check 5 can never
    fire. A screen raw line identical to the Leg-A raw line implies the two rows carry the SAME
    run_id value, so either

      - that value is empty/absent  -> check 1 (SCHEMA_INSUFFICIENT) fires first, or
      - that value is a real run_id -> the Leg-A row carries the screen's run_id, and check 4
        (COPY_SUSPECTED) fires first.

    There is no third case, so COPY_INDISTINGUISHABLE is dead under this order. It is KEPT, not
    deleted: it is the guard that survives if the order is ever changed, and deleting a
    pre-registered check because the current ordering shadows it is how a check quietly stops
    existing. Both arms are exercised here."""
    base_unstamped = _base_rows()
    p1 = _write(tmp_path / "b1.jsonl", base_unstamped)
    s1 = _write(tmp_path / "s1.jsonl", [dict(r) for r in base_unstamped])
    r1 = A.copy_check(s1, p1, _env(tmp_path))
    assert r1["raw_line_identical"] == P.SCREEN_N and r1["verdict"] == A.SCHEMA_INSUFFICIENT

    p2 = _write(tmp_path / "b2.jsonl", _stamp(_base_rows(), RUN_A))
    s2 = tmp_path / "s2.jsonl"
    s2.write_text(p2.read_text(encoding="utf-8"), encoding="utf-8")
    r2 = A.copy_check(s2, p2, _env(tmp_path, RUN_A))
    assert r2["raw_line_identical"] == P.SCREEN_N and r2["verdict"] == A.COPY_SUSPECTED


# ---------------------------------------------------------------- 6. KEYSET_DRIFT
def test_extra_non_stamp_key_on_the_screen_is_keyset_drift(tmp_path):
    """The screen must be the referent's schema PLUS the stamps and nothing else, or the per-task
    comparison is not comparing like with like."""
    rows = [{**r, "temperature": 0.0} for r in _stamp(_base_rows(), RUN_B)]
    rep = _case(tmp_path, rows)
    assert rep["verdict"] == A.KEYSET_DRIFT
    assert "temperature" in rep["screen_keys_destamped"]


def test_missing_non_stamp_key_on_the_screen_is_keyset_drift(tmp_path):
    rows = [{k: v for k, v in r.items() if k != "load_config"}
            for r in _stamp(_base_rows(), RUN_B)]
    rep = _case(tmp_path, rows)
    assert rep["verdict"] == A.KEYSET_DRIFT
    assert "load_config" not in rep["screen_keys_destamped"]


# ---------------------------------------------------------------- 7. DISTINGUISHABLE + determinism
def test_genuine_shape_run_with_identical_completions_is_distinguishable_30_of_30(tmp_path):
    """Stamps present, coherent, env-matching, no shared run_id, no verbatim line, schema equal.
    Completions all identical -> the determinism signal is 30/30 and DETERMINISTIC_4BIT is
    REACHABLE. If this case cannot be reached, v2 is as vacuous as v1 was (D63)."""
    rep = _case(tmp_path, _stamp(_base_rows(), RUN_B))
    assert rep["verdict"] == A.DISTINGUISHABLE
    assert rep["completion_identical"] == P.SCREEN_N == 30
    assert rep["raw_line_identical"] == 0
    assert rep["run_id"] == RUN_B


def test_genuine_shape_run_with_two_divergences_is_distinguishable_28_of_30(tmp_path):
    """A released screen with divergence is a REAL non-deterministic result, not a failed audit —
    the audit says DISTINGUISHABLE and the determinism signal says 28/30."""
    rows = _stamp(_base_rows(), RUN_B)
    for i in (4, 21):
        rows[i]["completion"] = f"module m{i}; // regenerated differently\nendmodule"
    rep = _case(tmp_path, rows)
    assert rep["verdict"] == A.DISTINGUISHABLE
    assert rep["completion_identical"] == P.SCREEN_N - 2 == 28


def test_determinism_label_needs_release_and_a_clean_sweep(tmp_path):
    """DETERMINISTIC_4BIT = OVERALL release AND completion_identical == n. Both, never one."""
    rows = _stamp(_base_rows(), RUN_B)
    base = _write(tmp_path / "base.jsonl", _base_rows())
    envp = tmp_path / "screen_env.json"
    envp.write_text(json.dumps({**{k: "x" for k in A.ENV_KEYS}, "run_id": RUN_B,
                                "screen_n": P.SCREEN_N,
                                "kernel_script": "kernel_r3_baseline.py"}), encoding="utf-8")
    g = tmp_path / "g.json"
    g.write_text(json.dumps({"splits": {"public": {"problems": [
        {"id": r["id"], "functional_pass": True} for r in rows]}}}), encoding="utf-8")
    # a. and d. pass, but b. cannot pass on synthetic ids -> OVERALL must NOT release.
    rep = A.audit(screen_path=_write(tmp_path / "screen.jsonl", rows), baseline_path=base,
                  screen_grade=g, leg_a_grade=g, env_path=envp)
    assert rep["a_copy_check"]["verdict"] == A.DISTINGUISHABLE
    assert rep["a_copy_check"]["completion_identical"] == P.SCREEN_N   # clean sweep...
    assert rep["overall"] == A.PENDING_RERUN                           # ...but b. failed
    assert rep["determinism_verdict"] == "UNDECIDED"
    assert rep["copy_check_spec"] == "v2"


def test_release_stamps_the_spec_into_the_selection_and_only_on_release(tmp_path):
    """`copy_check_spec: v2` must reach protocol_selected.json ON RELEASE, and never otherwise."""
    sel = tmp_path / "protocol_selected.json"
    sel.write_text(json.dumps({"label": P.DETERMINISTIC_4BIT}), encoding="utf-8")
    assert A.stamp_selection({"overall": A.PENDING_RERUN}, sel) is False
    assert "copy_check_spec" not in json.loads(sel.read_text(encoding="utf-8"))
    assert A.stamp_selection({"overall": A.INDEPENDENT_PROVENANCED}, sel) is True
    assert json.loads(sel.read_text(encoding="utf-8"))["copy_check_spec"] == "v2"
    assert A.stamp_selection({"overall": A.INDEPENDENT_PROVENANCED}, sel) is False   # idempotent


# ---------------------------------------------------------------- the residual hole, stated
def test_post_hoc_stamped_copy_reaches_distinguishable_AND_WHY_THAT_IS_UNAVOIDABLE(tmp_path):
    """MANDATED ADVERSARY (R3-2s step 3, case 2): `cp` of Leg A with the stamps ADDED post-hoc and a
    run_id matching the env. The unit spec expects COPY_INDISTINGUISHABLE. v2 returns
    DISTINGUISHABLE, and NO in-file rule can do otherwise. The proof, in one step:

        this file is BYTE-FOR-BYTE the file a perfectly deterministic rerun produces —
        test_genuine_shape_run_with_identical_completions_is_distinguishable_30_of_30 constructs
        the same bytes — because a deterministic rerun's rows ARE the referent's rows plus a stamp.

    Any rule that labels this COPY_INDISTINGUISHABLE therefore labels the genuine 30/30 screen
    COPY_INDISTINGUISHABLE too, making `DISTINGUISHABLE and completion_identical == n` — i.e.
    DETERMINISTIC_4BIT — unreachable for every artifact that will ever exist. That is exactly the
    vacuity D63 was written to remove, re-entering from the other side.

    v2 therefore does NOT claim DISTINGUISHABLE proves independence from file content alone.
    Independence rests on the stamp being tied to evidence produced OUTSIDE this file: the 11
    MEASURED keys of screen_env.json (check d.), the same run_id printed as the mode banner on the
    Kaggle run page, and the pip freeze dumped by that session. A forger must forge all of them
    together; a fixture under tmp_path can, which is why this test exists and says so out loud
    rather than pretending the hole is closed."""
    rep = _case(tmp_path, _stamp(_base_rows(), RUN_B))
    assert rep["verdict"] == A.DISTINGUISHABLE
    assert rep["raw_line_identical"] == 0, "the stamps make every raw line differ — by construction"


# ---------------------------------------------------------------- de-circularisation invariant
LIVE_ARTIFACT = "sft/data/" + "r3_screen_preds.jsonl"


@pytest.mark.parametrize("name", ["test_r3_screen_audit.py", "test_r3_screen_copycheck_v2.py"])
def test_no_audit_test_reads_the_live_screen_artifact(name):
    """The audit's own suite must not assert against the file under audit — that is circular: the
    spec would then be tuned to whatever the artifact happens to contain. Both suites run on
    synthetic fixtures only."""
    src = (Path(__file__).parent / name).read_text(encoding="utf-8")
    hits = [ln for ln in src.splitlines() if LIVE_ARTIFACT in ln and "LIVE_ARTIFACT = " not in ln]
    assert hits == [], f"{name} references {LIVE_ARTIFACT}: {hits}"
