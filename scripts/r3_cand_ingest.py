#!/usr/bin/env python3
"""R3-2v STEP 6 — ingest the copied-back CANDIDATE artifacts against the frozen contract. READ-ONLY.

Contract: docs/specs/r3_cand_contract.md (pre-registered, D66). HARD-FAIL / NO-REPAIR (D60): a
non-conforming artifact is REFUSED whole. Nothing is filled in, defaulted, back-derived or
transcribed, and there is no repair flag. The only remedy is a rerun under a conforming kernel.

This is NOT scripts/r3_arm_ingest.py with different paths. That one validates the ARM: 197 greedy
rows over LEG_A_SPLITS with an `id/split/completion/leg` schema, byte-anti-copy against the base
preds, and every row rule delegated to the FROZEN evaluator. This validates a SAMPLED candidate set:
`prompt_id/candidate_idx` rows, k=8 per problem, a sha-pinned selection, disjointness from the eval
ids, and — the check that did not exist before this unit — ENGAGEMENT.

WHY ENGAGEMENT IS THE POINT (D72). R3-2u ingested, graded and evaluated an "arm" that was a base
re-execution. Every check passed. Nothing in the pipeline could say the arm carried no intervention;
it took reading the kernel by hand. So no verdict is computed on any generation artifact until there
is EVIDENCE it differs from base, and for a sampled artifact that evidence is intra-problem
diversity. `SAMPLING_NOT_ENGAGED` is a hard fail, and it is the ONLY reported number that gates —
the distinct-ratio and the per-problem counts are reported and never compared to a threshold.

    python scripts/r3_cand_ingest.py --selftest   # conforming case passes; every check fails loud
    python scripts/r3_cand_ingest.py --strict     # against the copied-back artifacts
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_merge as MG  # noqa: E402  — the SEGMENT map, the merged names, and the sentinel
import r3_cand_overlap as OV  # noqa: E402  — the eval-id reader, not a second declaration
from sft.kaggle import cand_rows as CR  # noqa: E402  — the WRITER's row shape + engagement
from sft.r3_config import R3_ARM_LOAD_CONFIG  # noqa: E402

MIN_PIP_FREEZE_LINES = 100

# The named checks, in evaluation order. The receipt keys and the selftest table both read this.
CHECKS = ("row_count", "sample_idx", "id_set", "eval_disjoint", "run_id", "banner", "env",
          "pip_freeze", "engagement")

# R3-3h — THE SAME sentinel r3_cand_merge.merge() requires its `ids` through, imported rather than
# re-declared so the two scripts cannot end up with two different notions of "unspecified". None is
# the MEANINGFUL key for segment 1 (MG.SEGMENT_SELECTIONS), so it can never double as "missing".
_SEGMENT_REQUIRED = MG._IDS_REQUIRED


class CandIngestError(SystemExit):
    """Hard fail. str(e) names the violated check first, so a failure is attributable at a glance."""


@dataclass(frozen=True)
class CandPaths:
    preds: Path
    env: Path
    banner: Path
    pip_freeze: Path
    selected: Path
    receipt: Path
    segment: str | None = None

    @staticmethod
    def under(root: Path, segment: str | None = None) -> "CandPaths":
        """Contract section 1 paths, resolved under `root`. Tests point this at a tmpdir; nothing
        else may invent a path.

        R3-3h — SEGMENT. The same word r3_cand_merge uses, resolved through the same two maps, so
        one name reaches the ROWS and the pinned IDS together. The four artifact names are READ from
        the writer (MG.CandShardPaths.merged) instead of being re-spelled here — reader and writer
        drifting apart is the failure this whole namespace exists to prevent — and the selection is
        MG.SEGMENT_SELECTIONS re-rooted, so a segment can never be shape-checked against the other
        segment's pool. segment=None reproduces segment 1's six paths EXACTLY."""
        if segment not in MG.SEGMENT_SELECTIONS:
            _refuse("segment", f"{segment!r} is not a known candidate segment — expected one of "
                               f"{sorted(s or '(None = segment 1)' for s in MG.SEGMENT_SELECTIONS)}")
        m = MG.CandShardPaths(root, segment=segment).merged
        return CandPaths(
            preds=m["preds"],
            env=m["env"],
            banner=m["banner"],
            pip_freeze=m["pip_freeze"],
            selected=root / MG.SEGMENT_SELECTIONS[segment].relative_to(MG.ROOT),
            receipt=m["report"].parent / ("ingest_receipt.json" if segment is None
                                          else f"ingest_receipt.{segment}.json"),
            segment=segment,
        )

    def artifacts(self) -> dict[str, Path]:
        return {"cand_preds": self.preds, "cand_env": self.env,
                "cand_banner": self.banner, "cand_pip_freeze": self.pip_freeze}


DEFAULT = CandPaths.under(ROOT)


def _refuse(check: str, msg: str):
    raise CandIngestError(
        f"R3 CAND INGEST FAILED [{check}] — {msg}\n"
        "REFUSING: no partial ingest, no repair, no re-stamp (D60). The only remedy is a RERUN "
        "under a conforming kernel.")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


# --- the named checks --------------------------------------------------------------------------

def check_row_count(rows, selected) -> dict:
    """1 — row count == n_selected * 8."""
    want = len(selected["ids"]) * CR.K
    if len(rows) != want:
        _refuse("row_count", f"{len(rows)} rows, expected n_selected*k = {len(selected['ids'])}*"
                             f"{CR.K} = {want}")
    return {"rows": len(rows), "n_selected": len(selected["ids"]), "k": CR.K}


def check_sample_idx(rows) -> dict:
    """2 — the sample_idx set is exactly {0..K-1} per problem, and (problem, idx) is unique.

    NOTE the contract bent to build_pairs: sample_idx IS `candidate_idx` on the wire (contract §2)."""
    want = set(range(CR.K))
    by_problem: dict[str, list[int]] = {}
    for r in rows:
        by_problem.setdefault(r["prompt_id"], []).append(r["candidate_idx"])
    for pid, idxs in sorted(by_problem.items()):
        if len(idxs) != len(set(idxs)):
            dupes = sorted({i for i in idxs if idxs.count(i) > 1})
            _refuse("sample_idx", f"problem {pid!r}: duplicate (problem_id, sample_idx) for "
                                  f"sample_idx {dupes}")
        if set(idxs) != want:
            _refuse("sample_idx", f"problem {pid!r}: sample_idx set {sorted(set(idxs))} != "
                                  f"{sorted(want)}")
    return {"n_problems": len(by_problem), "per_problem_samples": CR.K}


def check_id_set(rows, selected) -> dict:
    """3 — the id set is EXACTLY the sha-pinned selection."""
    got = {r["prompt_id"] for r in rows}
    want = set(selected["ids"])
    extra, absent = sorted(got - want), sorted(want - got)
    if extra or absent:
        _refuse("id_set", f"id set != the pinned selection: {len(extra)} not selected "
                          f"{extra[:5]}, {len(absent)} selected but missing {absent[:5]}")
    return {"n_ids": len(got), "selection_seed": selected["selection_seed"],
            "pool_sha256": selected["pool_sha256"]}


def check_eval_disjoint(rows, eval_ids) -> dict:
    """4 — zero intersection with the 197 eval ids. A candidate that is an eval row means
    preference training would train on eval."""
    inter = sorted({r["prompt_id"] for r in rows} & set(eval_ids))
    if inter:
        _refuse("eval_disjoint", f"{len(inter)} candidate id(s) appear in the {len(set(eval_ids))} "
                                 f"eval ids, first {inter[:5]} — preference training would train "
                                 "on eval rows")
    return {"eval_ids_n": len(set(eval_ids)), "intersection_n": 0}


def check_run_id(rows, env_obj) -> dict:
    """5 — ONE run_id across every row, and it ties the env block."""
    ids = sorted({r.get("run_id") for r in rows})
    if len(ids) != 1 or not ids[0]:
        _refuse("run_id", f"expected exactly ONE non-empty run_id on every row, found {ids} — "
                          "a mixed or missing run identity is not one execution")
    run_id = ids[0]
    if env_obj.get("run_id") != run_id:
        _refuse("run_id", f"cand_env.json run_id {env_obj.get('run_id')!r} != the rows' "
                          f"{run_id!r}; the env block does not describe these rows")
    return {"run_id": run_id, "ties_env": True}


def check_banner(text: str, run_id: str) -> dict:
    """6 — the banner carries path=cand and the rows' run_id.

    Deliberately NOT a staging-log token: `CAND = True   # CAND_FLAG_LINE` lives in
    build_and_push.sh's output, which is never copied back. Requiring it would fail a CONFORMING
    artifact on a rule no contract states (the R3-2u correction). `path=cand` is the discriminator."""
    for token in ("[mode]", f"path={CR.CAND_PATH}", f"run_id={run_id}"):
        if token not in text:
            _refuse("banner", f"cand_banner.txt does not carry {token!r}. The banner is one of the "
                              "out-of-file legs of the provenance claim (contract section 5).")
    return {"line": text.strip().splitlines()[0][:200], "run_id_matches_rows": True}


def check_env(env_obj, rows) -> dict:
    """7 — the 12 MEASURED keys, plus load-config parity read from the ROWS (D65).

    A key resolving to None/"" is INFERENCE, not measurement, and is refused rather than padded."""
    missing = sorted(k for k in CR.CAND_ENV_KEYS_ALL if k not in env_obj)
    if missing:
        _refuse("env", f"cand_env.json is missing measured key(s) {missing}")
    declared = sorted(k for k in CR.CAND_ENV_KEYS_ALL if env_obj.get(k) in (None, ""))
    if declared:
        _refuse("env", f"env key(s) {declared} resolve to None/empty. Reconstructing a value from "
                       "another run, the host or the lockfile is INFERENCE, not measurement.")
    # Parity is read SCREEN-SIDE from the ROWS, never from a grade file (D65).
    for r in rows:
        got = r.get("load_config")
        if got != R3_ARM_LOAD_CONFIG:
            bad = {k: (R3_ARM_LOAD_CONFIG[k], (got or {}).get(k))
                   for k in R3_ARM_LOAD_CONFIG if (got or {}).get(k) != R3_ARM_LOAD_CONFIG[k]}
            _refuse("env", f"row {r.get('prompt_id')!r}/{r.get('candidate_idx')} load_config "
                           f"(key: (expected, actual)) {bad} != R3_ARM_LOAD_CONFIG — a load-config "
                           "difference is the D39 confound; do not build pairs across configs")
    return {"measured_keys": list(CR.CAND_ENV_KEYS_ALL), "n_measured": len(CR.CAND_ENV_KEYS_ALL),
            "load_config_parity": "match", "load_config": dict(R3_ARM_LOAD_CONFIG)}


def check_pip_freeze(path: Path) -> dict:
    """8 — present, non-empty, >= 100 lines. CONTRACTUAL: the R3-2p screen's freeze was written and
    never copied back, so the repo holds none for the screen. That is not repeated here."""
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < MIN_PIP_FREEZE_LINES:
        _refuse("pip_freeze", f"cand_pip_freeze.txt has {len(lines)} non-empty lines "
                              f"(< {MIN_PIP_FREEZE_LINES}) — that is not a real session's freeze")
    return {"lines": len(lines), "sha256": _sha256(path)}


def check_engagement(rows) -> dict:
    """9 — the ENGAGEMENT gate (D72). The ONLY reported number that gates."""
    rep = CR.engagement(rows)
    if not rep["ok"]:
        _refuse("engagement", CR.engagement_failure(rep))
    return rep


# --- driver ------------------------------------------------------------------------------------

def precheck(paths: CandPaths) -> dict[str, str]:
    """All four artifacts plus the pinned selection present and non-empty, or nothing else runs."""
    required = dict(paths.artifacts(), selected_ids=paths.selected)
    absent = sorted(n for n, p in required.items() if not p.exists() or p.stat().st_size == 0)
    if absent:
        for n in absent:
            p = required[n]
            print(f"  {'MISSING' if not p.exists() else 'EMPTY  '} {n}: {p}", file=sys.stderr)
        print("CANDIDATE ARTIFACTS NOT PRESENT — run the CAND push and copy back per "
              "docs/STATE.md '## HUMAN ACTION'", file=sys.stderr)
        raise SystemExit(2)
    return {n: _sha256(p) for n, p in paths.artifacts().items()}


def ingest(paths: CandPaths | None = None, *, segment=_SEGMENT_REQUIRED, eval_ids=None) -> dict:
    """R3-3h — `segment` is REQUIRED when no paths are given, through merge()'s own sentinel. It
    used to default to segment 1 by accident of the argument default, which is how
    `python scripts/r3_cand_ingest.py --strict` came to be printed as the next step after a
    SEGMENT-2 merge: it re-ingested the 656 and said nothing about the 192."""
    if paths is None:
        if segment is _SEGMENT_REQUIRED:
            _refuse("segment_unspecified",
                    "ingest() was called without a segment. There are TWO candidate segments and "
                    "this call names neither: segment 1 (segment=None -> the 82 in "
                    f"{MG.SEGMENT_SELECTIONS[None].relative_to(ROOT).as_posix()}) and segment 2 "
                    "(segment='pool_growth_01' -> the 24 in "
                    f"{MG.SEGMENT_SELECTIONS['pool_growth_01'].relative_to(ROOT).as_posix()}). "
                    "None is segment 1's MEANINGFUL key, so it cannot also mean 'unspecified'.")
        paths = CandPaths.under(ROOT, segment)
    elif segment is not _SEGMENT_REQUIRED and segment != paths.segment:
        _refuse("segment", f"segment={segment!r} but the paths name segment {paths.segment!r} — "
                           "one call cannot ingest two segments")

    shas = precheck(paths)
    rows = _read_jsonl(paths.preds)
    selected = json.loads(paths.selected.read_text(encoding="utf-8"))
    env_obj = json.loads(paths.env.read_text(encoding="utf-8"))
    banner_text = paths.banner.read_text(encoding="utf-8")
    ev = OV.eval_ids() if eval_ids is None else list(eval_ids)

    checks = {}
    checks["row_count"] = check_row_count(rows, selected)
    checks["sample_idx"] = check_sample_idx(rows)
    checks["id_set"] = check_id_set(rows, selected)
    checks["eval_disjoint"] = check_eval_disjoint(rows, ev)
    checks["run_id"] = check_run_id(rows, env_obj)
    checks["banner"] = check_banner(banner_text, checks["run_id"]["run_id"])
    checks["env"] = check_env(env_obj, rows)
    checks["pip_freeze"] = check_pip_freeze(paths.pip_freeze)
    checks["engagement"] = check_engagement(rows)

    return {
        "unit": "R3-2v",
        "contract": "docs/specs/r3_cand_contract.md",
        "not_evaluated_by_p1p4": True,
        "note": "This artifact is NOT evaluated by P1-P4, is NOT compared to the referent, and "
                "produces no R3 number. It is an input to R3-3 (contract section 0).",
        "sha256": shas,
        "run_id": checks["run_id"]["run_id"],
        "checks_run": list(CHECKS),
        "checks": checks,
        "reported_not_gated": {
            "distinct_ratio": checks["engagement"]["distinct_ratio"],
            "per_problem_distinct": checks["engagement"]["per_problem_distinct"],
        },
    }


# --- selftest ----------------------------------------------------------------------------------

def _write_conforming(root: Path, *, n_problems=3, run_id="11111111-2222-3333-4444-555555555555"):
    """A minimal CONFORMING candidate tree under `root`. Ids are selftest-only and cannot collide
    with the pool or the eval splits."""
    paths = CandPaths.under(root)
    for p in (paths.preds, paths.env, paths.selected, paths.banner):
        p.parent.mkdir(parents=True, exist_ok=True)
    ids = [f"selftest_problem_{i}" for i in range(n_problems)]
    lines = []
    for pid in ids:
        for idx in range(CR.K):
            row = CR.cand_row(prompt_id=pid, candidate_idx=idx,
                              completion=f"```verilog\nmodule {pid}_{idx}; endmodule\n```",
                              source="original", family="combinational", run_id=run_id,
                              load_config=R3_ARM_LOAD_CONFIG)
            lines.append(CR.serialize(row))
    paths.preds.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    paths.selected.write_text(json.dumps(
        {"selection_seed": 20260806, "n_selected": len(ids), "pool_sha256": "0" * 64, "ids": ids},
        indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    env = {k: "measured" for k in CR.CAND_ENV_KEYS_ALL}
    env["screen_n"] = len(ids) * CR.K
    env["run_id"] = run_id
    paths.env.write_text(json.dumps(env, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8", newline="\n")
    paths.banner.write_text(
        CR.banner(run_id=run_id, n_rows=0, kernel_script="kernel_r3_cand.py") + "\n",
        encoding="utf-8", newline="\n")
    paths.pip_freeze.write_text(
        "\n".join(f"pkg{i}==1.0.{i}" for i in range(MIN_PIP_FREEZE_LINES + 20)) + "\n",
        encoding="utf-8", newline="\n")
    return paths, ids, run_id


# Each entry MUTATES a conforming tree so that exactly one named check must fail.
def _break_row_count(paths, ids, run_id):
    rows = _read_jsonl(paths.preds)[:-1]
    paths.preds.write_text("".join(CR.serialize(r) + "\n" for r in rows), encoding="utf-8")


def _break_sample_idx(paths, ids, run_id):
    rows = _read_jsonl(paths.preds)
    rows[1]["candidate_idx"] = rows[0]["candidate_idx"]        # duplicate (problem, idx)
    paths.preds.write_text("".join(CR.serialize(r) + "\n" for r in rows), encoding="utf-8")


def _break_id_set(paths, ids, run_id):
    rows = _read_jsonl(paths.preds)
    for r in rows:
        if r["prompt_id"] == ids[0]:
            r["prompt_id"] = "not_selected_problem"
    paths.preds.write_text("".join(CR.serialize(r) + "\n" for r in rows), encoding="utf-8")


def _break_eval_disjoint(paths, ids, run_id):
    """Rewrite the SELECTION and the rows onto a real eval id — the contamination case."""
    ev = OV.eval_ids()[0]
    rows = _read_jsonl(paths.preds)
    for r in rows:
        if r["prompt_id"] == ids[0]:
            r["prompt_id"] = ev
    paths.preds.write_text("".join(CR.serialize(r) + "\n" for r in rows), encoding="utf-8")
    sel = json.loads(paths.selected.read_text(encoding="utf-8"))
    sel["ids"] = [ev if i == ids[0] else i for i in sel["ids"]]
    paths.selected.write_text(json.dumps(sel, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _break_run_id(paths, ids, run_id):
    rows = _read_jsonl(paths.preds)
    rows[0]["run_id"] = "99999999-9999-9999-9999-999999999999"
    paths.preds.write_text("".join(CR.serialize(r) + "\n" for r in rows), encoding="utf-8")


def _break_banner(paths, ids, run_id):
    paths.banner.write_text(
        f"[mode] SCREEN_N=0 path=arm kernel_script=kernel_r3_cand.py run_id={run_id}\n",
        encoding="utf-8")


def _break_env(paths, ids, run_id):
    env = json.loads(paths.env.read_text(encoding="utf-8"))
    env["cuda"] = None                                          # declared, not measured
    paths.env.write_text(json.dumps(env, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _break_pip_freeze(paths, ids, run_id):
    paths.pip_freeze.write_text("torch==2.10.0\n", encoding="utf-8")


def _break_engagement(paths, ids, run_id):
    """Every problem returns k IDENTICAL completions — the R3-2u failure mode."""
    rows = _read_jsonl(paths.preds)
    for r in rows:
        r["completion"] = "```verilog\nmodule identical; endmodule\n```"
    paths.preds.write_text("".join(CR.serialize(r) + "\n" for r in rows), encoding="utf-8")


BREAKERS = {
    "row_count": _break_row_count,
    "sample_idx": _break_sample_idx,
    "id_set": _break_id_set,
    "eval_disjoint": _break_eval_disjoint,
    "run_id": _break_run_id,
    "banner": _break_banner,
    "env": _break_env,
    "pip_freeze": _break_pip_freeze,
    "engagement": _break_engagement,
}


def selftest() -> int:
    """The conforming case passes; every named check fails LOUD and names itself. Hermetic — the
    whole tree lives in a tmpdir and nothing under sft/ is written."""
    failures = []
    with tempfile.TemporaryDirectory() as td:
        paths, ids, run_id = _write_conforming(Path(td) / "ok")
        rec = ingest(paths)
        print(f"  conforming: OK  rows={rec['checks']['row_count']['rows']} "
              f"problems={rec['checks']['sample_idx']['n_problems']} "
              f"distinct_ratio={rec['reported_not_gated']['distinct_ratio']}")
        if rec["checks_run"] != list(CHECKS):
            failures.append("conforming run did not execute every named check")
    for name in CHECKS:
        with tempfile.TemporaryDirectory() as td:
            paths, ids, run_id = _write_conforming(Path(td) / name)
            BREAKERS[name](paths, ids, run_id)
            try:
                ingest(paths)
            except SystemExit as e:
                msg = str(e)
                if f"[{name}]" in msg:
                    print(f"  {name:<15} FAILS LOUD: {msg.splitlines()[0][:110]}")
                    continue
                failures.append(f"{name}: refused, but the message names a different check: "
                                f"{msg.splitlines()[0][:120]}")
                continue
            failures.append(f"{name}: a broken artifact was ACCEPTED — the check does not gate")
    if failures:
        for f in failures:
            print(f"SELFTEST FAILURE: {f}", file=sys.stderr)
        return 1
    print(f"CAND INGEST SELFTEST OK — conforming passes; all {len(CHECKS)} named checks fail loud")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3 candidate artifact ingest (strict, no repair)")
    ap.add_argument("--strict", action="store_true", default=True,
                    help="the default and only mode; accepted so the DoD command reads explicitly")
    ap.add_argument("--selftest", action="store_true",
                    help="run the conforming + one-per-check failure suite in a tmpdir")
    ap.add_argument("--segment", default=None,
                    help="ingest the segment namespaced under " + MG.SEGMENT_DIR + " (e.g. "
                         "pool_growth_01); omit for segment 1's original names")
    ap.add_argument("--out", default=None,
                    help="receipt destination; defaults to the SEGMENT's own receipt path")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()

    # EXPLICIT, as in r3_cand_merge.main: the segment that names the paths also names the ids.
    paths = CandPaths.under(ROOT, args.segment)
    out = Path(args.out) if args.out else paths.receipt
    if args.segment is not None and out.resolve() == DEFAULT.receipt.resolve():
        _refuse("receipt_collision",
                f"--segment {args.segment} would write its receipt onto segment 1's frozen "
                f"{DEFAULT.receipt} — those bytes are the record of the 656-row pool every "
                "downstream artifact describes. Drop --out and the segment names its own.")
    rec = ingest(paths)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8", newline="\n")
    eng = rec["checks"]["engagement"]
    print(f"CAND INGEST OK — {rec['checks']['row_count']['rows']} rows over "
          f"{rec['checks']['sample_idx']['n_problems']} problems, run_id {rec['run_id']}")
    print(f"  selection: {rec['checks']['id_set']['n_ids']} ids, seed "
          f"{rec['checks']['id_set']['selection_seed']}; eval intersection 0")
    print(f"  evidence : env {rec['checks']['env']['n_measured']} measured keys | banner ok | "
          f"pip freeze {rec['checks']['pip_freeze']['lines']} lines | parity match (rows, D65)")
    print(f"  engaged  : {eng['n_engaged']}/{eng['n_problems']} = {eng['engaged_frac']} "
          f"(>= {eng['min_engaged_frac']}) | distinct_ratio {eng['distinct_ratio']} REPORTED ONLY")
    print(f"  NOT evaluated by P1-P4, no R3 number. wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
