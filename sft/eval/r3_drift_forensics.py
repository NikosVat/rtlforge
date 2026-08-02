"""R3-2n — DRIFT FORENSICS: split the fp16 gap (R1c 59 vs Leg B 50) into its cause, OFFLINE.

Leg B (fp16, same load config as R1c) reproduced 50/155, not R1c's 59/155, and paired McNemar
vs R1c was p=0.108 (suggestive). Under the quantization hypothesis Leg B should have matched R1c.
Three cheap offline tests separate the causes WITHOUT another T4 hour, and one tests a suspect
neither leg examined — the VERIFIER:

  P0  regrade R1c's UNCHANGED stored generations under the CURRENT r0 image. If they no longer
      score 59/155, the drop is in the GRADER, not the model (VERIFIER_DRIFT).
  P1  text-identity diff R1c vs Leg B (both fp16, greedy) per task: byte-identity, first-divergence
      offset, length delta, and the identity/pass-flip cross-tab (identical text + a flip => grader).
  P2  library-version diff from R1c's run log and r3_baseline_meta.json (unrecorded == a finding).

classify() is PRE-COMMITTED (written before any result was read) and returns exactly one of five
labels; its consequence is fixed here so the verdict has zero post-hoc discretion.

The module imports on the host (extract_rtl is pure regex; grade_problem is imported LAZILY only
inside the P0 regrade), so classify/identity/version tests need no verifier. Only the main run
(P0) touches the verifier and must run in docker:

    MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "$(pwd -W):/w" -w /w \
        rtlforge-verifier:r0 python sft/eval/r3_drift_forensics.py
    python sft/eval/r3_drift_forensics.py --check   # re-derive + integrity, no writes, no regrade
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from bake.prompts import extract_rtl  # noqa: E402  (pure regex, host-safe)

# ---- immutable inputs (NEVER mutated by this unit) ----
R1C_GENS = ROOT / "bake/runs/qwen2.5-coder-7b/generations.jsonl"   # R1c raw preds behind 59/155
R1C_GRADED = ROOT / "bake/runs/qwen2.5-coder-7b/graded.jsonl"      # R1c's OWN stored verdicts (then)
LEGB_PREDS = ROOT / "sft/data/r3_baseline_preds.jsonl"            # 352 rows; leg B = completion
PROVENANCE = ROOT / "sft/data/r3_baseline_preds.provenance.json"
META = ROOT / "sft/data/r3_baseline_meta.json"
GRADE_A = ROOT / "sft/runs/r3_baseline/grade_base_4bit.json"      # referent, immutability-checked
GRADE_B = ROOT / "sft/runs/r3_baseline/grade_base_fp16.json"      # leg B grade (B pass map)
PUBLIC_TASKS = ROOT / "eval/tasks/public.jsonl"

# ---- outputs ----
REGRADE_OUT = ROOT / "sft/runs/r3_baseline/_regrade_R1c_under_r0.json"
FORENSICS_OUT = ROOT / "sft/runs/r3_baseline/drift_forensics.json"

R1C_PUBLIC = (59, 155)          # the stored count under test
IDENTITY_THRESHOLD = 0.90       # >= => generations reproduced => residual gap is quantization
VERSION_KEYS = ("torch", "transformers", "accelerate", "bitsandbytes", "tokenizers",
                "cuda", "model_revision")


# ---------------------------------------------------------------- helpers
def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha_file(path) -> str:
    return _sha(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fail(msg: str):
    raise SystemExit(f"FORENSICS FAIL — {msg}")


def _fail_reason(rec: dict) -> str:
    """Synthesize the verifier's failure reason from the signal ladder (no textual log exists)."""
    if rec.get("timed_out"):
        return "timed_out"
    sig = rec["signals"]
    for gate in ("compiles", "simulates", "tests_passed"):
        if not sig[gate]:
            return f"{gate}=False"
    return "functional_pass" if rec["functional_pass"] else "unknown"


# ---------------------------------------------------------------- P0. verifier-drift regrade
def regrade_r1c(timeout_s: float = 10.0) -> dict:
    """Grade R1c's UNCHANGED public `rtl` generations through the CURRENT grade_problem (r0 image).

    Reproduces bake.grade semantics exactly (grade the stored `rtl` field, no re-extraction). The
    R1c preds file's sha256 is asserted unchanged before and after — this test never mutates it."""
    from eval.harness import grade_problem  # lazy: only the docker main run needs the verifier

    sha_before = _sha_file(R1C_GENS)
    gens = [g for g in _read_jsonl(R1C_GENS) if g["split"] == "public"]
    tasks = {t["id"]: t for t in _read_jsonl(PUBLIC_TASKS)}
    then = {g["id"]: bool(g["functional_pass"])
            for g in _read_jsonl(R1C_GRADED) if g["split"] == "public"}

    now, records = {}, {}
    for g in gens:
        rec = grade_problem(tasks[g["id"]], g.get("rtl") or "",
                            abstained=g["abstained"], timeout_s=timeout_s)
        now[g["id"]] = bool(rec["functional_pass"])
        records[g["id"]] = rec

    sha_after = _sha_file(R1C_GENS)
    if sha_before != sha_after:
        _fail("R1c preds file changed during regrade — aborting (must be immutable)")

    flips = [{"id": i, "then": then[i], "now": now[i]} for i in sorted(now) if then[i] != now[i]]
    flip_reasons = {f["id"]: _fail_reason(records[f["id"]]) for f in flips[:5]}
    k_now = sum(now.values())
    out = {
        "r1c_preds_sha256": sha_before,
        "public": {"then": list(R1C_PUBLIC), "now": [k_now, len(now)]},
        "reproduced": [k_now, len(now)] == list(R1C_PUBLIC),
        "n_flips": len(flips),
        "flips": flips,
        "flip_reasons": flip_reasons,
        "now_pass": now,        # per-task, so --check can re-derive the cross-tab deterministically
    }
    return out


# ---------------------------------------------------------------- P1. text-identity diff
def _first_divergence(a: str, b: str) -> int | None:
    """Char offset of the first difference, or None if byte-identical."""
    if a == b:
        return None
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n  # one is a strict prefix of the other


def _offset_bucket(off: int | None) -> str:
    if off is None:
        return "identical"
    for hi, label in ((1, "0"), (10, "1-9"), (50, "10-49"), (200, "50-199"), (1000, "200-999")):
        if off < hi:
            return label
    return "1000+"


def text_identity_diff() -> dict:
    """Per public task_id: compare R1c's extracted RTL to Leg B's extracted RTL (both fp16, greedy).

    R1c stores the already-extracted `rtl`; Leg B stores the raw `completion`, so extract_rtl is
    applied to Leg B to compare the SAME unit (the RTL the verifier actually grades)."""
    r1c = {g["id"]: (g.get("rtl") or "")
           for g in _read_jsonl(R1C_GENS) if g["split"] == "public"}
    legb = {r["id"]: (extract_rtl(r["completion"])[0] or "")
            for r in _read_jsonl(LEGB_PREDS) if r.get("leg", "").startswith("B")}
    ids = sorted(set(r1c) & set(legb))
    if len(ids) != 155:
        _fail(f"expected 155 shared public ids, got {len(ids)} (R1c {len(r1c)}, legB {len(legb)})")

    per, hist, identical = [], {}, 0
    for i in ids:
        a, b = r1c[i], legb[i]
        off = _first_divergence(a, b)
        same = off is None
        identical += same
        hist[_offset_bucket(off)] = hist.get(_offset_bucket(off), 0) + 1
        per.append({"id": i, "identical": same, "offset": off, "len_delta": len(b) - len(a),
                    "sha_r1c": _sha(a), "sha_legb": _sha(b), "_a": a, "_b": b})

    # 5 worst-divergence examples: earliest divergence == most different (truncate to 400 chars)
    worst = sorted((p for p in per if not p["identical"]), key=lambda p: p["offset"])[:5]
    worst_examples = [{"id": p["id"], "offset": p["offset"], "len_delta": p["len_delta"],
                       "r1c_400": p["_a"][:400], "legb_400": p["_b"][:400]} for p in worst]

    identity = {p["id"]: p["identical"] for p in per}
    return {
        "identity_rate": identical / len(ids),
        "identical": identical,
        "n": len(ids),
        "offset_histogram": hist,
        "worst_examples": worst_examples,
        "_identity_by_id": identity,     # private: consumed by the cross-tab, dropped from output
    }


def _crosstab(r1c_pass: dict[str, bool], b_pass: dict[str, bool],
              identity_by_id: dict[str, bool]) -> dict:
    """Pure logic: over shared ids, count pass-flips (R1c != LegB) split by text byte-identity.

    A flip on byte-IDENTICAL text can only be the grader; a flip on DIVERGENT text is the model's
    generation."""
    ids = sorted(set(r1c_pass) & set(b_pass) & set(identity_by_id))
    flips = [i for i in ids if r1c_pass[i] != b_pass[i]]
    on_identical = sum(1 for i in flips if identity_by_id[i])
    return {
        "n_flips": len(flips),
        "flips_on_identical_text": on_identical,   # => grader
        "flips_on_divergent_text": len(flips) - on_identical,  # => generation
        "flip_ids": flips,
    }


def flip_crosstab(identity_by_id: dict[str, bool]) -> dict:
    """Cross-tabulate byte-identity against the R1c-vs-LegB pass-flips, from the stored grades:
    R1c's own verdicts (graded.jsonl) and Leg B's grade (grade_base_fp16.json)."""
    r1c_pass = {g["id"]: bool(g["functional_pass"])
                for g in _read_jsonl(R1C_GRADED) if g["split"] == "public"}
    b_pass = {p["id"]: bool(p["functional_pass"])
              for p in _load(GRADE_B)["splits"]["public"]["problems"]}
    return _crosstab(r1c_pass, b_pass, identity_by_id)


# ---------------------------------------------------------------- P2. library-version diff
def _r1c_versions() -> dict:
    """R1c recorded no library manifest alongside its generations (bake/runs/<key>/ holds only
    generations/graded/summary). Absence is itself a finding — every key is 'unrecorded'."""
    return {}


def _legb_versions() -> dict:
    """r3_baseline_meta.json records the load_config but no library versions; pull any that exist."""
    meta = _load(META)
    v = meta.get("versions") or meta.get("library_versions") or {}
    return {k: v[k] for k in VERSION_KEYS if k in v}


def version_diff() -> dict:
    a, b = _r1c_versions(), _legb_versions()
    table, differs, unrecorded = {}, False, []
    for k in VERSION_KEYS:
        va, vb = a.get(k), b.get(k)
        d = va is not None and vb is not None and va != vb
        differs = differs or d
        if va is None or vb is None:
            unrecorded.append(k)
        table[k] = {"r1c": va, "legb": vb, "differs": d}
    return {"table": table, "any_differs": differs, "unrecorded": unrecorded,
            "note": "unrecorded on either side => cannot assert a version difference (a finding)"}


# ---------------------------------------------------------------- C. pre-committed classifier
def classify(regrade_public, identity_rate: float, versions_differ: bool,
             gens_present: bool = True) -> str:
    """PRE-COMMITTED. Exactly one label; no post-hoc discretion."""
    if not gens_present:
        return "R1C_GENERATIONS_MISSING"
    if tuple(regrade_public) != R1C_PUBLIC:
        return "VERIFIER_DRIFT"
    if identity_rate >= IDENTITY_THRESHOLD:
        return "QUANT_AFTER_ALL"
    if versions_differ:
        return "GENERATION_DRIFT"
    return "NONDETERMINISM_ONLY"


CONSEQUENCE = {
    "VERIFIER_DRIFT":
        "ALL historical pass@1 (R1c, R2f, Leg A) are regrader-dependent; every referent must be "
        "re-derived under a single pinned verifier image before R3. base@4bit 0.297 stands only "
        "because it was produced by r0 (it was).",
    "GENERATION_DRIFT":
        "R1c 0.381 retired as a referent (kept historical); base@4bit 0.297 is the sole referent; "
        "R2f within-dtype re-eval mandatory before any R2f claim; OPEN BLOCKER closes as DRIFT.",
    "NONDETERMINISM_ONLY":
        "single-run pass@1 is not a sufficient statistic (greedy decode is not reproducible here); "
        "before R3-3, P1's McNemar must be redefined over a variance-aware protocol (n>=3 seeds or "
        "a fixed sharding config) — a PRE-REGISTRATION AMENDMENT to be written in DECISIONS before "
        "any R3 number exists.",
    "QUANT_AFTER_ALL":
        "the aggregate test was underpowered, not wrong; base@4bit 0.297 is the FINAL referent; "
        "OPEN BLOCKER closes as QUANT.",
    "R1C_GENERATIONS_MISSING":
        "R1c raw generations could not be located; emit no other verdict. STATE HUMAN ACTION "
        "renders the 30-row pinned-stack probe (BRANCH F).",
}


# ---------------------------------------------------------------- assemble
def _immutable_shas() -> dict:
    prov = _load(PROVENANCE)
    return {
        "r1c_preds": _sha_file(R1C_GENS),
        "r3_baseline_preds_352": _sha_file(LEGB_PREDS),
        "r3_baseline_preds_352_provenance": prov["staged_sha256"],
        "grade_base_4bit": _sha_file(GRADE_A),
    }


def build_forensics(timeout_s: float = 10.0) -> dict:
    if not R1C_GENS.exists():   # BRANCH F — no fabrication, no proxy
        verdict = classify(None, 0.0, False, gens_present=False)
        return {"unit": "R3-2n", "verdict": verdict, "consequence": CONSEQUENCE[verdict],
                "branch_f": True, "reason": f"{R1C_GENS} not found"}

    p0 = regrade_r1c(timeout_s=timeout_s)
    REGRADE_OUT.parent.mkdir(parents=True, exist_ok=True)
    REGRADE_OUT.write_text(json.dumps(p0, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    p1 = text_identity_diff()
    identity_by_id = p1.pop("_identity_by_id")
    p1["flip_crosstab"] = flip_crosstab(identity_by_id)
    p2 = version_diff()

    verdict = classify(p0["public"]["now"], p1["identity_rate"], p2["any_differs"])
    return {
        "unit": "R3-2n",
        "branch_f": False,
        "immutable_shas": _immutable_shas(),
        "p0_verifier_regrade": {k: v for k, v in p0.items() if k != "now_pass"},
        "p1_text_identity": p1,
        "p2_version_diff": p2,
        "verdict": verdict,
        "consequence": CONSEQUENCE[verdict],
    }


# ---------------------------------------------------------------- CLI
def _check() -> int:
    """Re-derive P1/P2/verdict from existing artifacts + assert every immutable sha. No regrade."""
    if not FORENSICS_OUT.exists():
        _fail(f"{FORENSICS_OUT.name} missing; run without --check first")
    if not REGRADE_OUT.exists():
        _fail(f"{REGRADE_OUT.name} missing; run without --check first (P0 not produced)")
    on_disk = _load(FORENSICS_OUT)
    if on_disk.get("branch_f"):
        print(f"CHECK OK — BRANCH F: verdict={on_disk['verdict']}")
        return 0

    # 1. immutable shas unchanged (DoD #3)
    now_shas, rec_shas = _immutable_shas(), on_disk["immutable_shas"]
    for k in ("r1c_preds", "r3_baseline_preds_352", "grade_base_4bit"):
        if now_shas[k] != rec_shas[k]:
            _fail(f"immutable sha changed for {k}: {rec_shas[k]} -> {now_shas[k]}")
    if now_shas["r3_baseline_preds_352"] != now_shas["r3_baseline_preds_352_provenance"]:
        _fail("staged 352-row file sha != recorded provenance staged_sha256")

    # 2. P0 regrade file matches the R1c preds it was graded from
    p0 = _load(REGRADE_OUT)
    if p0["r1c_preds_sha256"] != now_shas["r1c_preds"]:
        _fail("regrade R1c preds sha != current R1c preds sha (regrade is stale)")

    # 3. re-derive P1/P2/verdict from immutable inputs + stored P0; assert == on-disk
    p1 = text_identity_diff()
    identity_by_id = p1.pop("_identity_by_id")
    p1["flip_crosstab"] = flip_crosstab(identity_by_id)
    p2 = version_diff()
    verdict = classify(p0["public"]["now"], p1["identity_rate"], p2["any_differs"])
    if verdict != on_disk["verdict"]:
        _fail(f"re-derived verdict {verdict} != on-disk {on_disk['verdict']}")
    if p1["identity_rate"] != on_disk["p1_text_identity"]["identity_rate"]:
        _fail("re-derived identity_rate does not match on-disk (artifact drift)")
    if p1["flip_crosstab"] != on_disk["p1_text_identity"]["flip_crosstab"]:
        _fail("re-derived flip cross-tab does not match on-disk (artifact drift)")
    print(f"CHECK OK — P0 regrade R1c public {p0['public']['now']} (reproduced={p0['reproduced']}) | "
          f"identity_rate={p1['identity_rate']:.3f} | versions_differ={p2['any_differs']} | "
          f"verdict={verdict}")
    return 0


def _run() -> int:
    rep = build_forensics()
    FORENSICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    FORENSICS_OUT.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if rep.get("branch_f"):
        print(f"BRANCH F — {rep['reason']}; verdict={rep['verdict']}")
        return 0
    p0 = rep["p0_verifier_regrade"]
    p1, p2 = rep["p1_text_identity"], rep["p2_version_diff"]
    print(f"P0 regrade R1c public: then={tuple(p0['public']['then'])} now={tuple(p0['public']['now'])} "
          f"reproduced={p0['reproduced']} flips={p0['n_flips']}")
    print(f"P1 identity_rate={p1['identity_rate']:.3f} ({p1['identical']}/{p1['n']}) "
          f"cross-tab: identical-text flips={p1['flip_crosstab']['flips_on_identical_text']} "
          f"divergent-text flips={p1['flip_crosstab']['flips_on_divergent_text']}")
    print(f"P2 versions_differ={p2['any_differs']} unrecorded={p2['unrecorded']}")
    print(f"VERDICT={rep['verdict']}\n  -> {rep['consequence']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3-2n drift forensics: verifier/generation/version")
    ap.add_argument("--check", action="store_true",
                    help="re-derive verdict + integrity from existing artifacts (no writes, no regrade)")
    args = ap.parse_args(argv)
    return _check() if args.check else _run()


if __name__ == "__main__":
    sys.exit(main())
