"""R3-2w-a STEP 6 — the shard partition, the seed-map proof, and the parity-gated merge.

Fixtures only: no GPU, no network, no Kaggle artifact. Every shard tree is built in tmp_path.

The proof this file exists for is STEP 1's: sharding must not change WHICH completion a
(problem, sample) draws. That holds only because kernel_r3._candidate_seed is a pure function of
candidate_idx — never of prompt order, a batch index, or a running row counter. test_seed_map_*
imports the REAL function and compares the whole 656-entry map, so a future edit that reintroduces
position dependence fails here instead of silently changing the generation distribution.
"""
from __future__ import annotations

import hashlib
import json
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_ingest as ING  # noqa: E402
import r3_cand_merge as MG  # noqa: E402
import r3_cand_protocol as PROTO  # noqa: E402
import r3_shard_plan as SP  # noqa: E402
from sft.kaggle import cand_rows as CR  # noqa: E402
from sft.kaggle.kernel_r3 import SAMPLING_SEED, _candidate_seed  # noqa: E402
from sft.r3_config import R3_ARM_LOAD_CONFIG  # noqa: E402

PIP_LINES = [f"pkg{i}==1.0.{i}" for i in range(ING.MIN_PIP_FREEZE_LINES + 20)]
EVAL_STUB = ["synthetic_problem_0", "eval_task_b"]


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _env(run_id: str, n_rows: int, **over) -> dict:
    env = {k: "measured" for k in CR.CAND_ENV_KEYS_ALL}
    env.update(torch="2.4.0", transformers="4.44.2", accelerate="0.34.2",
               bitsandbytes="0.43.3", tokenizers="0.19.1", cuda="12.4",
               model_revision="c03e6d358207e414f1eca0bb1891e29f1db0e242",
               kaggle_kernel_slug="rtlforge-r3-2v-r3-cand",
               kernel_script="kernel_r3_cand.py",
               run_started_utc="2026-08-06T00:00:00Z",
               screen_n=n_rows, run_id=run_id)
    env.update(over)
    return env


def build_shards(root: Path, ids, n_shards=2, *, env_over=None, row_over=None,
                 freeze_over=None, run_ids=None) -> MG.CandShardPaths:
    """A CONFORMING 2-shard tree. `env_over`/`row_over`/`freeze_over` are {shard_id: {...}} used by
    the parity fixtures to perturb exactly one field of exactly one shard."""
    paths = MG.CandShardPaths(root, n_shards)
    plan = SP.build_plan(list(ids), n_shards)
    run_ids = run_ids or [str(uuid.uuid4()) for _ in range(n_shards)]
    for i in range(n_shards):
        sp = paths.shard(i)
        for p in sp.values():
            p.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for pid in plan[i]["prompt_ids"]:
            for idx in range(CR.K):
                row = CR.cand_row(prompt_id=pid, candidate_idx=idx,
                                  completion=f"```verilog\nmodule {pid}_{idx}; endmodule\n```",
                                  source="original", family="combinational",
                                  run_id=run_ids[i], load_config=R3_ARM_LOAD_CONFIG)
                row.update((row_over or {}).get(i, {}))
                lines.append(CR.serialize(row))
        sp["preds"].write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        sp["env"].write_text(
            json.dumps(_env(run_ids[i], len(lines), **(env_over or {}).get(i, {})),
                       indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        sp["banner"].write_text(
            CR.banner(run_id=run_ids[i], n_rows=0, kernel_script="kernel_r3_cand.py") + "\n",
            encoding="utf-8", newline="\n")
        sp["pip_freeze"].write_text(
            "\n".join((freeze_over or {}).get(i, PIP_LINES)) + "\n",
            encoding="utf-8", newline="\n")
    return paths


@pytest.fixture
def ids():
    """Six synthetic problems -> two shards of three. Small on purpose: the partition and seed
    proofs run against the REAL 82 pinned ids; the merge fixtures only need shape."""
    return [f"synthetic_problem_{i}" for i in range(6)]


@pytest.fixture
def clean_eval():
    """Eval ids that do NOT collide with the synthetic pool — the conforming case."""
    return ["eval_task_a", "eval_task_b"]


# --- 1. PARTITION -------------------------------------------------------------------------------

def test_partition_of_the_real_pinned_pool_is_proven(clean_eval):
    real = SP.selected_ids()
    assert len(real) == 82, "POOL_CAP must stay 82 — sharding never shrinks the pool"
    plan = SP.build_plan(real, 2)
    assert [p["pool_index_range"] for p in plan] == [[0, 41], [41, 82]]
    assert [p["n_problems"] for p in plan] == [41, 41]
    assert [p["n_completions"] for p in plan] == [328, 328]
    proof = SP.prove(plan, real, clean_eval)
    assert proof["union_equals_pool"] and proof["pairwise_disjoint"]
    assert proof["order_preserved_vs_pinned"] and proof["eval_intersection_n"] == 0


def test_partition_rejects_a_41_42_split(ids, clean_eval):
    plan = SP.build_plan(ids, 2)
    plan[1]["prompt_ids"] = plan[1]["prompt_ids"] + [ids[0]]   # 3/4 over a 6-problem pool
    plan[1]["n_problems"] = len(plan[1]["prompt_ids"])
    with pytest.raises(SystemExit) as e:
        SP.prove(plan, ids, clean_eval)
    assert "[order]" in str(e.value) or "[disjoint]" in str(e.value)


def test_partition_rejects_a_duplicated_problem(ids, clean_eval):
    plan = SP.build_plan(ids, 2)
    plan[0]["prompt_ids"] = [ids[0]] * len(plan[0]["prompt_ids"])
    with pytest.raises(SystemExit) as e:
        SP.prove(plan, ids, clean_eval)
    assert "R3 SHARD PLAN FAILED" in str(e.value)


def test_partition_rejects_a_reordered_shard(ids, clean_eval):
    plan = SP.build_plan(ids, 2)
    plan[0]["prompt_ids"] = sorted(plan[0]["prompt_ids"], reverse=True)
    with pytest.raises(SystemExit) as e:
        SP.prove(plan, ids, clean_eval)
    assert "[order]" in str(e.value)


def test_partition_rejects_contamination(ids):
    plan = SP.build_plan(ids, 2)
    with pytest.raises(SystemExit) as e:
        SP.prove(plan, ids, [ids[0], "eval_task_b"])
    assert "[contamination]" in str(e.value)


def test_kernel_slice_and_plan_bounds_agree():
    """The kernel takes ITS slice and the operator reads THE PLAN. If the two arithmetics diverge,
    a session generates problems the merge does not expect. One import, one assertion."""
    from sft.kaggle.kernel_r3_cand import _shard_work
    real = SP.selected_ids()
    for i in range(2):
        got, sfx = _shard_work(real, (i, 2))
        lo, hi = SP.shard_bounds(len(real), i, 2)
        assert got == real[lo:hi] and sfx == f".shard{i}"
    assert _shard_work(real, None) == (real, "")


# --- 2. SEED MAP (STEP 1's proof, using the REAL seed function) ----------------------------------

def test_seed_is_position_independent_by_signature():
    import inspect
    assert list(inspect.signature(_candidate_seed).parameters) == ["idx"], (
        "the seed must depend on candidate_idx ALONE — a prompt/order/counter argument would make "
        "sharding change the generation distribution")


def test_seed_map_under_two_shards_equals_one_session():
    real = SP.selected_ids()
    single = {(pid, idx): _candidate_seed(idx) for pid in real for idx in range(CR.K)}
    plan = SP.build_plan(real, 2)
    sharded = {(pid, idx): _candidate_seed(idx)
               for p in plan for pid in p["prompt_ids"] for idx in range(CR.K)}
    assert sharded == single
    assert len(sharded) == 656


def test_every_sharded_seed_lies_in_the_pinned_band():
    lo, hi = SAMPLING_SEED, SAMPLING_SEED + CR.K
    assert (lo, hi) == (20260729, 20260737)
    plan = SP.build_plan(SP.selected_ids(), 2)
    seeds = [_candidate_seed(idx) for p in plan for _ in p["prompt_ids"] for idx in range(CR.K)]
    assert len(seeds) == 656 and all(lo <= s < hi for s in seeds)


def test_row_five_of_a_shard_seeds_like_row_five_of_the_full_session():
    """The concrete claim: position in the input file is irrelevant."""
    real = SP.selected_ids()
    shard0 = SP.build_plan(real, 2)[0]["prompt_ids"]
    assert shard0[5] == real[5]
    assert [_candidate_seed(i) for i in range(CR.K)] == [SAMPLING_SEED + i for i in range(CR.K)]


# --- 3. MERGE DETERMINISM ------------------------------------------------------------------------

def test_merge_is_byte_identical_in_either_shard_order(tmp_path, ids, clean_eval):
    rids = [str(uuid.uuid4()), str(uuid.uuid4())]
    a = build_shards(tmp_path / "a", ids, run_ids=rids)
    MG.merge(a, ids=ids, eval_ids=clean_eval)

    # The SAME two sessions supplied the other way round: merge sorts, so order must not matter.
    b = MG.CandShardPaths(tmp_path / "b", 2)
    src = build_shards(tmp_path / "src", ids, run_ids=rids)
    for i in (1, 0):
        for name, p in b.shard(i).items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(src.shard(i)[name].read_bytes())
    MG.merge(b, ids=ids, eval_ids=clean_eval)

    for name in ("preds", "env", "banner", "pip_freeze"):
        assert _sha(a.merged[name]) == _sha(b.merged[name]), f"{name} is order-dependent"


def test_merged_run_id_is_derived_and_order_independent():
    r0, r1 = str(uuid.uuid4()), str(uuid.uuid4())
    assert MG.merged_run_id([r0, r1]) == MG.merged_run_id([r1, r0])
    assert MG.merged_run_id([r0, r1]).startswith(MG.MERGED_RUN_ID_PREFIX)
    assert MG.merged_run_id([r0, r1]) != MG.merged_run_id([r0, str(uuid.uuid4())])


def test_merge_keeps_the_generating_session_on_every_row(tmp_path, ids, clean_eval):
    rids = [str(uuid.uuid4()), str(uuid.uuid4())]
    paths = build_shards(tmp_path, ids, run_ids=rids)
    rep = MG.merge(paths, ids=ids, eval_ids=clean_eval)
    rows = [json.loads(ln) for ln in paths.merged["preds"].read_text(encoding="utf-8").splitlines()]
    assert {r["run_id"] for r in rows} == {rep["merged"]["run_id"]}
    assert {r["shard_run_id"] for r in rows} == set(rids)      # provenance NOT laundered away
    env = json.loads(paths.merged["env"].read_text(encoding="utf-8"))
    assert env["shard_run_ids"] == rids and len(env["shard_env"]) == 2
    assert [r["prompt_id"] for r in rows[::CR.K]] == ids       # pinned pool order preserved


# --- 4. PARITY ------------------------------------------------------------------------------------

def _assert_refused_and_nothing_written(paths, ids, needle, eval_ids):
    with pytest.raises(SystemExit) as e:
        MG.merge(paths, ids=ids, eval_ids=eval_ids)
    msg = str(e.value)
    assert needle in msg, msg
    for name, p in paths.merged.items():
        assert not p.exists(), f"a refused merge wrote {name}"


@pytest.mark.parametrize("over,needle", [
    ({1: {"torch": "2.5.1"}}, "torch"),
    ({1: {"cuda": "12.1"}}, "cuda"),
    ({1: {"model_revision": "deadbeef"}}, "model_revision"),
    ({1: {"transformers": "4.45.0"}}, "transformers"),
])
def test_parity_env_mismatch_hard_fails(tmp_path, ids, clean_eval, over, needle):
    paths = build_shards(tmp_path, ids, env_over=over)
    _assert_refused_and_nothing_written(paths, ids, needle, clean_eval)


def test_parity_load_config_mismatch_hard_fails(tmp_path, ids, clean_eval):
    bad = dict(R3_ARM_LOAD_CONFIG)
    bad[sorted(bad)[0]] = "DIFFERENT"
    paths = build_shards(tmp_path, ids, row_over={1: {"load_config": bad}})
    _assert_refused_and_nothing_written(paths, ids, "load_config", clean_eval)


def test_parity_decode_mismatch_hard_fails(tmp_path, ids, clean_eval):
    paths = build_shards(tmp_path, ids,
                         row_over={1: {"decode": dict(CR.R3_SAMPLING_DECODE, temperature=0.7)}})
    _assert_refused_and_nothing_written(paths, ids, "decode", clean_eval)


def test_parity_k_mismatch_hard_fails(tmp_path, ids, clean_eval):
    """Shard 1 drops candidate_idx 7 from every problem: a different k, not a short file."""
    paths = build_shards(tmp_path, ids)
    sp = paths.shard(1)["preds"]
    rows = [json.loads(ln) for ln in sp.read_text(encoding="utf-8").splitlines()]
    kept = [r for r in rows if r["candidate_idx"] != CR.K - 1]
    sp.write_text("".join(CR.serialize(r) + "\n" for r in kept), encoding="utf-8", newline="\n")
    _assert_refused_and_nothing_written(paths, ids, "R3 CAND MERGE FAILED", clean_eval)


def test_parity_pip_freeze_mismatch_hard_fails(tmp_path, ids, clean_eval):
    paths = build_shards(tmp_path, ids, freeze_over={1: PIP_LINES[:-1] + ["extra-pkg==9.9.9"]})
    _assert_refused_and_nothing_written(paths, ids, "pip_freeze_package_set", clean_eval)


def test_parity_gpu_model_is_declared_unverifiable_not_silently_passed():
    """GPU model is NOT in the frozen 12-key env block, so the merge cannot check it. The amendment
    says so in writing and the merge report repeats it — naming the gap beats claiming the check."""
    am = json.loads((ROOT / "docs/specs/r3_cand_shard_amendment.json").read_text(encoding="utf-8"))
    attested = am["CROSS_SHARD_PARITY_REQUIRED"]["operator_attested_not_machine_verified"]
    assert "gpu_model" in attested and "gpu_model" not in CR.CAND_ENV_KEYS_ALL
    assert "ATTESTATION" in attested["gpu_model"]


# --- 5. SHAPE / BOUNDARY / CONTAMINATION ---------------------------------------------------------

def test_short_shard_hard_fails(tmp_path, ids, clean_eval):
    paths = build_shards(tmp_path, ids)
    sp = paths.shard(0)["preds"]
    rows = sp.read_text(encoding="utf-8").splitlines()[:-1]      # one row short
    sp.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    _assert_refused_and_nothing_written(paths, ids, "[shard_row_count]", clean_eval)


def test_straddled_problem_hard_fails(tmp_path, ids, clean_eval):
    """7 samples of one problem in shard 0, its 8th in shard 1 — the boundary D76 forbids. Counts
    stay 24/24, so ONLY the problem-alignment check can catch it."""
    paths = build_shards(tmp_path, ids)
    p0, p1 = paths.shard(0)["preds"], paths.shard(1)["preds"]
    r0 = [json.loads(ln) for ln in p0.read_text(encoding="utf-8").splitlines()]
    r1 = [json.loads(ln) for ln in p1.read_text(encoding="utf-8").splitlines()]
    r0.append(r1.pop())          # shard 0 gains shard 1's last sample
    r1.append(r0.pop(-2))        # shard 1 gains one of shard 0's — counts stay 24/24
    for path, rows in ((p0, r0), (p1, r1)):
        path.write_text("".join(CR.serialize(r) + "\n" for r in rows),
                        encoding="utf-8", newline="\n")
    _assert_refused_and_nothing_written(paths, ids, "[shard_id_set]", clean_eval)


def test_prompt_id_in_the_eval_splits_hard_fails(tmp_path, ids):
    """EVAL_STUB declares synthetic_problem_0 — a pool problem — as an eval id."""
    paths = build_shards(tmp_path, ids)
    _assert_refused_and_nothing_written(paths, ids, "[eval_disjoint]", EVAL_STUB)


def test_eval_disjoint_is_wired_to_the_real_referent_ids():
    """The stub above proves the check fires; this proves it reads the REAL 197 LEG_A ids."""
    import r3_cand_overlap as OV
    assert len(set(OV.eval_ids())) == 197
    assert not set(SP.selected_ids()) & set(OV.eval_ids())


def test_missing_quadruple_member_hard_fails(tmp_path, ids, clean_eval):
    paths = build_shards(tmp_path, ids)
    paths.shard(1)["pip_freeze"].unlink()
    _assert_refused_and_nothing_written(paths, ids, "[artifacts]", clean_eval)


def test_shared_run_id_across_shards_hard_fails(tmp_path, ids, clean_eval):
    rid = str(uuid.uuid4())
    paths = build_shards(tmp_path, ids, run_ids=[rid, rid])
    _assert_refused_and_nothing_written(paths, ids, "[shard_run_id]", clean_eval)


# --- 6. BLAST RADIUS ------------------------------------------------------------------------------

def test_merge_writes_nothing_outside_its_two_declared_locations(tmp_path, ids, clean_eval):
    paths = build_shards(tmp_path, ids)
    before = {p for p in tmp_path.rglob("*") if p.is_file()}
    MG.merge(paths, ids=ids, eval_ids=clean_eval)
    new = {p for p in tmp_path.rglob("*") if p.is_file()} - before
    assert new, "the merge wrote nothing at all"
    for p in new:
        rel = p.relative_to(tmp_path).as_posix()
        assert rel == "sft/data/r3_cand_preds.jsonl" or rel.startswith("sft/runs/r3_cand/"), rel


def test_merge_does_not_touch_the_referent_or_any_frozen_path(tmp_path, ids, clean_eval):
    watched = {"grade_base_4bit": ROOT / "sft/runs/r3_baseline/grade_base_4bit.json"}
    watched.update(PROTO.FROZEN_PATHS)
    before = {n: _sha(p) for n, p in watched.items() if p.exists()}
    assert "grade_base_4bit" in before, "the referent must exist for this guard to mean anything"
    MG.merge(build_shards(tmp_path, ids), ids=ids, eval_ids=clean_eval)
    assert {n: _sha(p) for n, p in watched.items() if p.exists()} == before
    assert PROTO.frozen_drift() == []


# --- 7. THE FROZEN INGEST ACCEPTS A MERGED ARTIFACT -----------------------------------------------

def test_merged_artifact_passes_the_frozen_ingest_unmodified(tmp_path, ids, clean_eval):
    """The whole point of the amendment: the merge feeds the FROZEN 9-check ingest, which is not
    edited. Its sha256 is asserted before and after."""
    ingest_sha_before = _sha(ROOT / "scripts/r3_cand_ingest.py")

    paths = build_shards(tmp_path, ids)
    MG.merge(paths, ids=ids, eval_ids=clean_eval)
    # The ingest reads the pinned selection from ITS root; the merged tree is that same tree.
    sel = ING.CandPaths.under(tmp_path).selected
    sel.parent.mkdir(parents=True, exist_ok=True)
    sel.write_text(json.dumps({"selection_seed": 20260806, "n_selected": len(ids),
                               "pool_sha256": "0" * 64, "ids": ids},
                              indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    rec = ING.ingest(ING.CandPaths.under(tmp_path), eval_ids=clean_eval)
    assert rec["checks_run"] == list(ING.CHECKS)
    assert rec["checks"]["row_count"]["rows"] == len(ids) * CR.K
    assert rec["checks"]["run_id"]["run_id"].startswith(MG.MERGED_RUN_ID_PREFIX)
    assert rec["checks"]["engagement"]["ok"] is True

    assert _sha(ROOT / "scripts/r3_cand_ingest.py") == ingest_sha_before
    assert PROTO.frozen_drift() == []


# --- 8. THE BAKED SHARD FLAG (mirrors the CAND guard) ---------------------------------------------

def test_push_script_asserts_and_reads_back_the_shard_marker():
    """An env-only SHARD never reaches a Kaggle session (the R3-2q-b lesson), so the flag is BAKED
    and the push aborts when the marker is absent — the same two-line guard CAND uses."""
    sh = (ROOT / "sft/kaggle/build_and_push.sh").read_text(encoding="utf-8")
    assert "assert_one_marker SHARD_FLAG_LINE" in sh
    assert "assert_readback SHARD_FLAG_LINE" in sh
    assert "SHARD_FLAG_LINE" in sh.rsplit("grep -n ", 1)[-1].splitlines()[0]


# The live staging run (bash + payload builder) lives in tests/test_r3_cand_kernel.py, next to the
# CAND/ARM staging tests that already resolve a Git-Bash binary and a tmp payload dir.


def test_the_amendment_is_frozen_and_declares_it_was_written_blind():
    am_path = ROOT / "docs/specs/r3_cand_shard_amendment.json"
    text = am_path.read_text(encoding="utf-8")
    am = json.loads(text)
    assert am["kind"] == "PRE_REGISTRATION_AMENDMENT"
    assert am["artifacts_present_at_preregistration"] is False
    assert am["unchanged"]["POOL_CAP"] == 82 and am["unchanged"]["k"] == 8
    assert am["unchanged"]["seed_band"] == [20260729, 20260737]
    assert am["merge_target"] == "sft/data/r3_cand_preds.jsonl"
    # sort_keys=True, as pre-registered — a re-serialization must be byte-identical.
    assert json.dumps(am, indent=2, sort_keys=True) + "\n" == text
    # it amends the contract BY SHA, and that sha is the one still pinned in the registry
    assert am["amends"]["sha256"] == PROTO.FROZEN_SHAS["docs/specs/r3_cand_contract.md@R3-2v"]
    assert "docs/specs/r3_cand_shard_amendment.json@R3-2w-a" in PROTO.FROZEN_SHAS
