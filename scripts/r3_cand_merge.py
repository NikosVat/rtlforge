#!/usr/bin/env python3
"""R3-2w-a STEP 5 — MERGE the per-shard candidate artifacts + CROSS-SHARD PARITY. Offline, no GPU.

Pre-registration: docs/specs/r3_cand_shard_amendment.json (written before any shard artifact existed,
pinned in scripts/r3_cand_protocol.FROZEN_SHAS). Partition: scripts/r3_shard_plan.py.

HARD-FAIL / NO-REPAIR, inherited from D60. Nothing is filled in, defaulted, back-derived or
transcribed. Every precondition is evaluated BEFORE a single byte is written, so a parity failure
leaves NO merged file — a cross-environment pool is a finding, not a mergeable artifact.

NOT sft/pref/merge_candidates.py. That one (R3-2c) concatenates r3_candidates.part<i>of<N>.jsonl
under the OLD 350-problem contract: 4-key rows, a meta.json sidecar, no provenance quadruple and no
parity. It cannot feed the frozen candidate ingest. It is left untouched.

WHY PARITY IS A HARD FAIL. The two shards are two Kaggle sessions on two machines. Preference pairs
are built WITHIN a problem, and the shard boundary is problem-aligned (D76), so no PAIR ever spans
sessions — but the POOL still would, and a pool whose halves ran on different torch/CUDA/model
revisions is a confounded pool in exactly the D39 way. Parity is what buys back the single-session
guarantee the frozen contract assumed.

THE MERGED run_id. The frozen ingest's check 5 requires ONE run_id across rows. Two sessions produce
two. The amendment resolves this WITHOUT restamping provenance away: the merged run_id is DERIVED
(a pure, order-independent uuid5 of the sorted shard run_ids, prefixed `merge:` so it can never be
mistaken for a session uuid4), every row KEEPS its generating session in `shard_run_id`, and the
merged env carries both full 12-key blocks. Under the amendment check 5 asserts "one
provenance-closed merge whose constituent executions are enumerated and parity-checked".

    python scripts/r3_cand_merge.py --strict
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_overlap as OV  # noqa: E402  — the eval-id reader, not a second declaration
import r3_shard_plan as SP  # noqa: E402  — ONE partition, shared with the plan
from sft.kaggle import cand_rows as CR  # noqa: E402  — the WRITER's row shape, never a second copy

AMENDMENT = ROOT / "docs/specs/r3_cand_shard_amendment.json"
MERGE_NAMESPACE = "r3-cand-merge|"
MERGED_RUN_ID_PREFIX = "merge:"

# Parity read from the per-shard env blocks. `run_started_utc`, `screen_n` and `run_id` are
# DELIBERATELY excluded: they are per-session by construction, and requiring them equal would fail
# every honest 2-session run. Everything that describes the STACK must match.
ENV_PARITY_KEYS = ("torch", "transformers", "accelerate", "bitsandbytes", "tokenizers", "cuda",
                   "model_revision", "kernel_script", "kaggle_kernel_slug")
# Parity read from the ROWS (D65 — screen-side, never from a grade file).
ROW_PARITY_KEYS = ("load_config", "decode")


class CandMergeError(SystemExit):
    """Hard fail. str(e) names the violated precondition first."""


def _refuse(what: str, msg: str):
    raise CandMergeError(
        f"R3 CAND MERGE FAILED [{what}] — {msg}\n"
        "REFUSING: no partial merge, no repair, no re-stamp (D60). NO merged file was written.")


SEGMENT_DIR = "sft/runs/r3_pool_growth"

# R3-3g — WHICH ids artifact each candidate segment is shape-checked against. `segment` is the SAME
# vocabulary CandShardPaths uses (None = segment 1), so one word names the paths AND the id list and
# they cannot be given different segments by accident.
SEGMENT_SELECTIONS: dict[str | None, Path] = {
    None: SP.SELECTED,                                                         # segment 1 — the 82
    "pool_growth_01": ROOT / "sft/data/r3_pool_growth_01_selected_ids.json",   # segment 2 — the 24
}
_IDS_REQUIRED = object()   # not None: None is a MEANINGFUL segment key above


@dataclass(frozen=True)
class CandShardPaths:
    """Contract section 1 paths with a `.shard{N}` infix, plus the merged targets. Tests point this
    at a tmpdir; nothing else may invent a path.

    R3-3f — SEGMENT NAMESPACING. Segment 2 pulls back the SAME four artifact kinds as segment 1, and
    until now they carried the SAME repo-side names: pulling shard 0 of pool_growth_01 would have
    landed on sft/data/r3_cand_preds.shard0.jsonl and overwritten the segment-1 half whose sha every
    downstream artifact records. `segment` moves the whole set under sft/runs/r3_pool_growth/ AND
    infixes the segment name, so the two segments cannot collide even by accident; segment=None
    reproduces segment 1's four names EXACTLY."""
    root: Path
    n_shards: int = 2
    segment: str | None = None

    def shard(self, i: int, segment: str | None = None) -> dict[str, Path]:
        seg = self.segment if segment is None else segment
        if seg is None:
            return {
                "preds": self.root / f"sft/data/r3_cand_preds.shard{i}.jsonl",
                "env": self.root / f"sft/runs/r3_cand/cand_env.shard{i}.json",
                "banner": self.root / f"sft/runs/r3_cand/cand_banner.shard{i}.txt",
                "pip_freeze": self.root / f"sft/runs/r3_cand/cand_pip_freeze.shard{i}.txt",
            }
        d = self.root / SEGMENT_DIR
        return {
            "preds": d / f"r3_cand_preds.{seg}.shard{i}.jsonl",
            "env": d / f"cand_env.{seg}.shard{i}.json",
            "banner": d / f"cand_banner.{seg}.shard{i}.txt",
            "pip_freeze": d / f"cand_pip_freeze.{seg}.shard{i}.txt",
        }

    @property
    def merged(self) -> dict[str, Path]:
        # The merged targets are namespaced too. Leaving them shared would move the collision one
        # step downstream: a segment-2 merge would land on sft/data/r3_cand_preds.jsonl, the frozen
        # 656-row segment-1 pool that verdicts.jsonl and every recorded sha describe.
        if self.segment is None:
            return {
                "preds": self.root / "sft/data/r3_cand_preds.jsonl",
                "env": self.root / "sft/runs/r3_cand/cand_env.json",
                "banner": self.root / "sft/runs/r3_cand/cand_banner.txt",
                "pip_freeze": self.root / "sft/runs/r3_cand/cand_pip_freeze.txt",
                "report": self.root / "sft/runs/r3_cand/merge_report.json",
            }
        d = self.root / SEGMENT_DIR
        return {
            "preds": d / f"r3_cand_preds.{self.segment}.jsonl",
            "env": d / f"cand_env.{self.segment}.json",
            "banner": d / f"cand_banner.{self.segment}.txt",
            "pip_freeze": d / f"cand_pip_freeze.{self.segment}.txt",
            "report": d / f"merge_report.{self.segment}.json",
        }

    @property
    def graded(self) -> dict[str, Path]:
        """R3-3j — the GRADING slot, in this map for the same reason `merged` is: segment 1's
        verdicts.jsonl is the frozen 656-row artifact pairs.jsonl and every recorded sha describe,
        and a grading driver that spells its own output literals is one typo away from landing on
        it. segment=None reproduces R3-3a's two paths EXACTLY."""
        if self.segment is None:
            return {
                "verdicts": self.root / "sft/runs/r3_pairs/verdicts.jsonl",
                "receipt": self.root / "sft/runs/r3_pairs/grade_receipt.json",
            }
        d = self.root / SEGMENT_DIR
        return {
            "verdicts": d / f"verdicts.{self.segment}.jsonl",
            "receipt": d / f"grade_receipt.{self.segment}.json",
        }


def merged_run_id(shard_run_ids) -> str:
    """DERIVED, never invented: a pure, ORDER-INDEPENDENT function of the session identities, so
    the merge is byte-deterministic whichever shard ran or was supplied first, and the derivation
    is checkable by recomputation."""
    key = MERGE_NAMESPACE + "|".join(sorted(shard_run_ids))
    return MERGED_RUN_ID_PREFIX + str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def _read_jsonl(path: Path) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        _refuse("read", f"{path.name}: non-UTF-8 at offset {e.start}")
    rows = []
    for lineno, ln in enumerate(text.splitlines(), 1):
        if not ln.strip():
            continue
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError as e:
            _refuse("read", f"{path.name} line {lineno}: not valid JSON ({e.msg})")
    return rows


def _packages(text: str) -> set[str]:
    return {ln.strip() for ln in text.splitlines() if ln.strip()}


# --- preconditions -----------------------------------------------------------------------------

def _precheck_absent(paths: CandShardPaths) -> None:
    """R3-3f — NEVER OVERWRITE. A merge landing on an existing destination is either a re-run of a
    merge already recorded or one segment writing over another segment's pool. Both are findings,
    and neither is worth a file whose sha256 a downstream artifact already names — segment 1's
    merged preds is the 656-row pool verdicts.jsonl was graded from.

    FIRST precondition, ahead of even reading the shards: the cheapest check that can condemn the
    whole run should be the one that runs first, and refusing here leaves the tree untouched."""
    existing = sorted(f"{k}: {p}" for k, p in paths.merged.items() if p.exists())
    if existing:
        _refuse("destination_exists",
                "the merged destination(s) already exist:\n  " + "\n  ".join(existing)
                + "\n  Overwriting would destroy an artifact whose sha256 is already recorded. "
                  "Move them aside deliberately, or pass a segment that names its own namespace "
                  f"under {SEGMENT_DIR}/.")


def _precheck_present(paths: CandShardPaths) -> None:
    absent = []
    for i in range(paths.n_shards):
        for name, p in paths.shard(i).items():
            if not p.exists() or p.stat().st_size == 0:
                absent.append(f"shard{i}.{name}: {'MISSING' if not p.exists() else 'EMPTY'} {p}")
    if absent:
        _refuse("artifacts", "the per-shard provenance quadruple is incomplete:\n  "
                             + "\n  ".join(absent)
                             + "\n  Do NOT close a Kaggle session until all four of its files are "
                               "pulled (docs/STATE.md '## HUMAN ACTION').")


def _check_shard_shape(i: int, rows: list[dict], planned: dict) -> None:
    """Per-shard: exact row count, exact planned problem set, k=8 each. A straddled problem (7 rows
    here, 1 there) fails HERE, before it can become a cross-environment pair."""
    want_rows = planned["n_completions"]
    if len(rows) != want_rows:
        _refuse("shard_row_count", f"shard {i} has {len(rows)} rows, expected "
                                   f"{planned['n_problems']} problems x k={CR.K} = {want_rows}. A "
                                   "short shard is a truncated run or a partial pull, never a "
                                   "smaller pool.")
    got = {r["prompt_id"] for r in rows}
    want = set(planned["prompt_ids"])
    extra, missing = sorted(got - want), sorted(want - got)
    if extra or missing:
        _refuse("shard_id_set", f"shard {i} problem set != its planned range "
                                f"{planned['pool_index_range']}: {len(extra)} unplanned "
                                f"{extra[:5]}, {len(missing)} planned but absent {missing[:5]}")
    per: dict[str, list[int]] = {}
    for r in rows:
        per.setdefault(r["prompt_id"], []).append(r["candidate_idx"])
    straddled = sorted(pid for pid, idxs in per.items() if sorted(idxs) != list(range(CR.K)))
    if straddled:
        _refuse("shard_boundary", f"shard {i}: {len(straddled)} problem(s) do not carry a complete "
                                  f"k={CR.K}, first {straddled[:5]} with "
                                  f"{sorted(per[straddled[0]])}. The boundary must fall on PROBLEM "
                                  "boundaries (D76) — a straddled problem makes every pair from it "
                                  "a cross-environment comparison.")


def _check_parity(envs: list[dict], rows_by_shard: list[list[dict]], freezes: list[str]) -> dict:
    """CROSS-SHARD PARITY. ANY mismatch hard-fails with a FIELD-BY-FIELD diff, and because this runs
    before any write, no merged file exists to delete."""
    diffs = []
    for key in ENV_PARITY_KEYS:
        vals = [e.get(key) for e in envs]
        if len({json.dumps(v, sort_keys=True) for v in vals}) != 1:
            diffs.append(f"{key}: " + " | ".join(f"shard{i}={v!r}" for i, v in enumerate(vals)))

    for key in ROW_PARITY_KEYS:
        vals = []
        for i, rows in enumerate(rows_by_shard):
            distinct = {json.dumps(r.get(key), sort_keys=True) for r in rows}
            if len(distinct) != 1:
                _refuse("parity", f"shard {i} carries {len(distinct)} distinct {key} values across "
                                  f"its own rows — one session cannot have two {key}s")
            vals.append(distinct.pop())
        if len(set(vals)) != 1:
            diffs.append(f"{key}: " + " | ".join(f"shard{i}={v}" for i, v in enumerate(vals)))

    ks = [sorted({r["candidate_idx"] for r in rows}) for rows in rows_by_shard]
    if len({str(v) for v in ks}) != 1 or ks[0] != list(range(CR.K)):
        diffs.append("k: " + " | ".join(f"shard{i}=candidate_idx{v}" for i, v in enumerate(ks)))

    bands = [sorted({r["seed"] for r in rows}) for rows in rows_by_shard]
    if len({str(v) for v in bands}) != 1:
        diffs.append("seed_band: " + " | ".join(f"shard{i}={v}" for i, v in enumerate(bands)))

    pkgs = [_packages(t) for t in freezes]
    if len({frozenset(p) for p in pkgs}) != 1:
        for i, p in enumerate(pkgs):
            others = set().union(*(q for j, q in enumerate(pkgs) if j != i))
            diffs.append(f"pip_freeze_package_set: shard{i} has {len(p)} pkgs, unique-to-it "
                         f"{sorted(p - others)[:5]}")

    if diffs:
        _refuse("parity", "CROSS-SHARD PARITY MISMATCH — the shards did not run on the same stack:\n"
                          "  " + "\n  ".join(diffs)
                          + "\n  A cross-environment pool is a FINDING, not a mergeable artifact "
                            "(docs/specs/r3_cand_shard_amendment.json parity_on_fail). Take it to "
                            "the planning chat; do not re-run merge with a relaxed check.")
    return {"env_keys": list(ENV_PARITY_KEYS), "row_keys": list(ROW_PARITY_KEYS),
            "k": CR.K, "seed_band": bands[0], "pip_freeze_packages": len(pkgs[0]),
            "gpu_model": "OPERATOR-ATTESTED, not machine-verified — see the amendment's "
                         "operator_attested_not_machine_verified block"}


def _check_merged(rows: list[dict], ids: list[str], eval_ids) -> None:
    want_rows = len(ids) * CR.K
    if len(rows) != want_rows:
        _refuse("merged_row_count", f"{len(rows)} merged rows, expected {len(ids)} x k={CR.K} = "
                                    f"{want_rows}")
    keys = [(r["prompt_id"], r["candidate_idx"]) for r in rows]
    if len(set(keys)) != len(keys):
        dupes = sorted({k for k in keys if keys.count(k) > 1})[:5]
        _refuse("merged_unique", f"{len(keys) - len(set(keys))} duplicate (prompt_id, "
                                 f"candidate_idx) across shards, first {dupes} — the shards were "
                                 "not disjoint")
    got, want = {r["prompt_id"] for r in rows}, set(ids)
    if got != want:
        _refuse("merged_id_set", f"merged problem set != the {len(want)} pinned pool problems: "
                                 f"{len(got - want)} extra {sorted(got - want)[:5]}, "
                                 f"{len(want - got)} missing {sorted(want - got)[:5]}")
    per: dict[str, int] = {}
    for r in rows:
        per[r["prompt_id"]] = per.get(r["prompt_id"], 0) + 1
    bad = sorted(pid for pid, n in per.items() if n != CR.K)
    if bad:
        _refuse("merged_k", f"{len(bad)} problem(s) do not have exactly {CR.K} rows, first "
                            f"{[(p, per[p]) for p in bad[:5]]}")
    lo, hi = CR.SAMPLING_SEED, CR.SAMPLING_SEED + CR.K
    off = [(r["prompt_id"], r["candidate_idx"], r["seed"]) for r in rows
           if not (lo <= r["seed"] < hi) or r["seed"] != CR.SAMPLING_SEED + r["candidate_idx"]]
    if off:
        _refuse("seed_band", f"{len(off)} row(s) violate seed == {CR.SAMPLING_SEED} + "
                             f"candidate_idx in [{lo},{hi}), first {off[:5]}")
    contam = sorted(got & set(eval_ids))
    if contam:
        _refuse("eval_disjoint", f"{len(contam)} merged problem(s) appear in the "
                                 f"{len(set(eval_ids))} eval ids, first {contam[:5]}")


# --- driver ------------------------------------------------------------------------------------

def segment_ids(segment: str | None) -> list[str]:
    """The pinned id list for a NAMED segment, in its pinned order. Refuses an unknown name rather
    than falling back to anything."""
    if segment not in SEGMENT_SELECTIONS:
        _refuse("segment", f"{segment!r} is not a known candidate segment — expected one of "
                           f"{sorted(s or '(None = segment 1)' for s in SEGMENT_SELECTIONS)}")
    return SP.selected_ids(SEGMENT_SELECTIONS[segment])


def ingest_command(segment: str | None) -> str:
    """The command that ingests THIS merge. R3-3h: it used to be the bare `--strict` whatever the
    segment was, so a segment-2 merge advertised the command that re-ingests segment 1's 656 rows
    and does nothing for the 192 just written. One function, so the printed line and the line
    recorded in merge_report.json can never say different things."""
    seg = f" --segment {segment}" if segment is not None else ""
    return f"python scripts/r3_cand_ingest.py --strict{seg}"


def merge(paths: CandShardPaths, *, ids=_IDS_REQUIRED, eval_ids=None) -> dict:
    """Every precondition first, THEN the writes. A refusal leaves the tree untouched.

    `ids` is REQUIRED (R3-3g) and is either a segment key from SEGMENT_SELECTIONS or an explicit
    id sequence. It used to default to segment 1's 82: `--segment pool_growth_01` namespaced the
    PATHS but not the id list, so a segment-2 merge was shape-checked against the wrong pool. That
    hard-failed on shard shape rather than producing a wrong pool, but a caller must not be able to
    reach it by omission."""
    if ids is _IDS_REQUIRED:
        _refuse("ids_unspecified",
                "merge() was called without an id set. There are TWO candidate segments and this "
                "call names neither: segment 1 (ids=None -> the 82 in "
                f"{SEGMENT_SELECTIONS[None].relative_to(ROOT).as_posix()}) and segment 2 "
                "(ids='pool_growth_01' -> the 24 in "
                f"{SEGMENT_SELECTIONS['pool_growth_01'].relative_to(ROOT).as_posix()}). Pass the "
                "segment or an explicit id list; defaulting to either one silently is how a "
                "segment-2 merge gets checked against segment 1's pool.")
    ids = segment_ids(ids) if (ids is None or isinstance(ids, str)) else list(ids)
    ev = OV.eval_ids() if eval_ids is None else list(eval_ids)
    plan = SP.build_plan(ids, paths.n_shards)

    _precheck_absent(paths)
    _precheck_present(paths)
    rows_by_shard, envs, banners, freezes = [], [], [], []
    for i in range(paths.n_shards):
        sp = paths.shard(i)
        rows = _read_jsonl(sp["preds"])
        _check_shard_shape(i, rows, plan[i])
        rows_by_shard.append(rows)
        envs.append(json.loads(sp["env"].read_text(encoding="utf-8")))
        banners.append(sp["banner"].read_text(encoding="utf-8"))
        freezes.append(sp["pip_freeze"].read_text(encoding="utf-8"))

    # One run_id per shard, tying that shard's env and banner — the per-session half of check 5.
    shard_run_ids = []
    for i, rows in enumerate(rows_by_shard):
        rid = sorted({r.get("run_id") for r in rows})
        if len(rid) != 1 or not rid[0]:
            _refuse("shard_run_id", f"shard {i} carries run_id(s) {rid} — expected exactly ONE "
                                    "non-empty run_id on every row of one session")
        if envs[i].get("run_id") != rid[0]:
            _refuse("shard_run_id", f"shard {i} cand_env run_id {envs[i].get('run_id')!r} != its "
                                    f"rows' {rid[0]!r}; the env does not describe those rows")
        if f"run_id={rid[0]}" not in banners[i] or f"path={CR.CAND_PATH}" not in banners[i]:
            _refuse("shard_banner", f"shard {i} banner does not carry path={CR.CAND_PATH} and "
                                    f"run_id={rid[0]}")
        shard_run_ids.append(rid[0])
    if len(set(shard_run_ids)) != len(shard_run_ids):
        _refuse("shard_run_id", f"the shards share a run_id {shard_run_ids} — that is one session "
                                "copied twice, not two sessions")

    parity = _check_parity(envs, rows_by_shard, freezes)

    # MERGE. Output order: the pinned pool order, then candidate_idx — so the bytes do not depend
    # on which shard was supplied first (asserted in tests/test_r3_shard_and_merge.py).
    order = {pid: n for n, pid in enumerate(ids)}
    merged_rows = [r for rows in rows_by_shard for r in rows]
    merged_rows.sort(key=lambda r: (order[r["prompt_id"]], r["candidate_idx"]))
    _check_merged(merged_rows, ids, ev)

    run_id = merged_run_id(shard_run_ids)
    by_run = {rid: i for i, rid in enumerate(shard_run_ids)}
    out_rows = []
    for r in merged_rows:
        row = dict(r)
        row["shard_run_id"] = r["run_id"]      # the GENERATING session, never dropped
        row["shard_id"] = by_run[r["run_id"]]
        row["run_id"] = run_id                 # denotes THE MERGE (amendment merged_run_id_rule)
        out_rows.append(row)

    env = {k: envs[0][k] for k in ENV_PARITY_KEYS}
    env["run_started_utc"] = min(e["run_started_utc"] for e in envs)   # the merge spans both
    env["screen_n"] = len(out_rows)
    env["run_id"] = run_id
    env["shard_run_ids"] = shard_run_ids
    env["shard_env"] = envs
    missing = sorted(k for k in CR.CAND_ENV_KEYS_ALL if env.get(k) in (None, ""))
    if missing:
        _refuse("merged_env", f"merged env key(s) {missing} resolve to None/empty — a partial "
                              "provenance block is inference, not measurement")

    banner = CR.banner(run_id=run_id, n_rows=0, kernel_script=env["kernel_script"])
    pip_text = "\n".join(sorted(_packages(freezes[0]))) + "\n"

    m = paths.merged
    for p in m.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    m["preds"].write_text("".join(CR.serialize(r) + "\n" for r in out_rows),
                          encoding="utf-8", newline="\n")
    m["env"].write_text(json.dumps(env, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8", newline="\n")
    m["banner"].write_text(banner + "\n", encoding="utf-8", newline="\n")
    m["pip_freeze"].write_text(pip_text, encoding="utf-8", newline="\n")

    report = {
        "unit": "R3-2w-a",
        "amendment": "docs/specs/r3_cand_shard_amendment.json",
        "n_shards": paths.n_shards,
        "shards": [{"id": i, "run_id": shard_run_ids[i],
                    "pool_index_range": plan[i]["pool_index_range"],
                    "n_problems": plan[i]["n_problems"], "n_rows": len(rows_by_shard[i]),
                    "prompt_ids_sha256": plan[i]["prompt_ids_sha256"]}
                   for i in range(paths.n_shards)],
        "merged": {"run_id": run_id, "n_rows": len(out_rows), "n_problems": len(ids), "k": CR.K},
        "parity": parity,
        "merged_run_id_rule": "derived uuid5 of the sorted shard run_ids; every row keeps "
                              "shard_run_id; the merged env carries shard_run_ids + shard_env",
        "ingest_next": ingest_command(paths.segment),
        "not_evaluated_by_p1p4": True,
    }
    m["report"].write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8", newline="\n")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3 candidate shard merge (strict, no repair)")
    ap.add_argument("--strict", action="store_true", default=True,
                    help="the default and only mode; accepted so the DoD command reads explicitly")
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--segment", default=None,
                    help="namespace every artifact under " + SEGMENT_DIR + " (e.g. pool_growth_01);"
                         " omit for segment 1's original names")
    args = ap.parse_args(argv)

    # EXPLICIT (R3-3g): the segment that names the paths also names the ids. Passing it here rather
    # than letting merge() default is the whole point — one word, one segment, both surfaces.
    rep = merge(CandShardPaths(Path(args.root), args.shards, args.segment), ids=args.segment)
    print(f"CAND MERGE OK — {rep['merged']['n_rows']} rows over "
          f"{rep['merged']['n_problems']} problems x k={rep['merged']['k']}")
    for s in rep["shards"]:
        print(f"  shard {s['id']}: pool[{s['pool_index_range'][0]}:{s['pool_index_range'][1]}] "
              f"{s['n_rows']} rows, run_id {s['run_id']}")
    print(f"  parity  : {len(rep['parity']['env_keys'])} env keys + "
          f"{len(rep['parity']['row_keys'])} row keys + k + seed band + "
          f"{rep['parity']['pip_freeze_packages']} pip packages — ALL MATCH")
    print(f"  merged  : run_id {rep['merged']['run_id']} (derived; per-row shard_run_id kept)")
    print(f"  next    : {ingest_command(args.segment)}   # the SAME segment, or it ingests the "
          "other one")
    return 0


if __name__ == "__main__":
    sys.exit(main())
