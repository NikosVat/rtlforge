"""R3-2p — INGEST the 30-row 4-bit determinism screen and APPLY the FROZEN selector (D59).

This unit FEEDS the classifier; it does not change it. `classify_determinism` was frozen in R3-2o
(sft/eval/r3_p1_protocol.py) BEFORE any screen data existed, and is imported here — never
re-implemented, never re-tuned. Nothing in this module produces an R3 number.

THE ORDER MATTERS. An invalid screen must never reach the classifier, because the classifier's
output selects P1's form for the rest of the project:

  A. VERIFY   exactly SCREEN_N rows, unique ids, all a SUBSET of the public split, each with a
              matching Leg-A row; load_config BYTE-EQUAL to those Leg-A rows; decode = R1c greedy.
              HARD FAIL, NO REPAIR — a screen run under the wrong load config is testing the wrong
              path, so it must be RERUN, not classified. Repairing it here would launder a
              mis-specified run into a protocol selection.
  B. IDENTITY sha256 of the generated TEXT, screen vs Leg A, per task. This is the classifier
              INPUT — not a pass grade. The comparison unit is the RAW completion (extraction is a
              pure function, so comparing post-extraction could normalize a real divergence away).
  C. GRADE    a SECONDARY cross-check only: byte-identical text CANNOT grade differently. If it
              does, that is grader nondeterminism — a THIRD failure mode, distinct from both
              generation nondeterminism and quantization — and no protocol may be selected.
  D. SELECT   apply the frozen selector; write the referent FORM and the blocker STATE it implies.

Thresholds P1-P4 are UNCHANGED in both branches (D59); only the unit of observation and the
referent form move. That string is asserted, not assumed.

    python sft/eval/r3_screen_ingest.py --check                    # gate: re-derive from artifacts
    python sft/eval/r3_screen_ingest.py --ingest                   # verify + identity + select
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from sft.eval import r3_p1_protocol as P  # noqa: E402
from sft.eval.grade_r2f import LOAD_KEYS, R1C_DECODE, SPLIT_FILES  # noqa: E402
from sft.r3_config import (  # noqa: E402  — constants only; sft/kaggle/ is NOT imported (R3-2q-a)
    GEN_MAX_NEW_TOKENS, LEG_A_SPLITS, R3_ARM_LOAD_CONFIG, R3_EVAL_DECODE,
)

# ---- inputs (the operator's copy-back) ----
SCREEN_PREDS = ROOT / "sft/data/r3_screen_preds.jsonl"
SCREEN_META = ROOT / "sft/data/r3_screen_preds.meta.json"     # OPTIONAL sidecar
# ---- outputs of this unit ----
IDENTITY_OUT = ROOT / "sft/runs/r3_baseline/screen_identity.json"
GRADE_SCREEN = ROOT / "sft/runs/r3_baseline/grade_screen_4bit.json"
SELECTED_OUT = ROOT / "sft/runs/r3_baseline/protocol_selected.json"

DECISIONS = ROOT / "docs/DECISIONS.md"
EXCERPT_CHARS = 200

# The referent FORM and the blocker STATE each branch implies. Frozen text, so neither can be
# softened after the label is known — the whole point of selecting rather than choosing.
BRANCH = {
    P.DETERMINISTIC_4BIT: {
        "referent_form": "base@4bit 0.297 EXACT & FINAL",
        "blocker_state": "CLOSED",
        "fp16_status": "ADVISORY-ONLY (R1c 0.381, Leg B 0.323 never enter P1-P4)",
        "next": "R3-2 candidate generation resumes",
    },
    P.NONDETERMINISTIC_4BIT: {
        "referent_form": "base@4bit k=3 mean±SD (0.297 superseded)",
        "blocker_state": "OPEN — pending the k=3 replicate run",
        "fp16_status": "ADVISORY-ONLY (R1c 0.381, Leg B 0.323 never enter P1-P4)",
        "next": "HUMAN ACTION: escalate the SAME screen config to k=3 on the full public split; "
                "NO candidates until a replicate referent exists",
    },
}
THRESHOLDS_UNCHANGED = ("THRESHOLDS UNCHANGED: P1 p<0.05, P2 breaks<=2, P3 held drop<=1, "
                        "P4 delta>=+0.20")


def _fail(msg: str):
    raise SystemExit(f"SCREEN INGEST FAIL — {msg}")


# ---------------------------------------------------------------- split + leg-A resolution
def public_task_ids() -> list[str]:
    """The public split's task ids, RESOLVED (never hardcoded): the kernel names the split file it
    generated from, grade_r2f maps that split label to the repo path."""
    # R3-2q-a: LEG_A_SPLITS now comes from sft.r3_config, NOT from sft.kaggle.kernel_r3_baseline.
    # The hermetic verifier must not import kernel code — importing a kernel printed its banner, ran
    # _bootstrap_payload(), set PYTORCH_CUDA_ALLOC_CONF and read SMOKE/LEG/SCREEN_N out of the
    # environment. Same constant, same single source; no kernel executes.
    labels = {label for fname, label in LEG_A_SPLITS if fname == "public.jsonl"}
    if len(labels) != 1:
        _fail(f"cannot resolve the public split from LEG_A_SPLITS: {LEG_A_SPLITS}")
    return [t["id"] for t in P._read_jsonl(SPLIT_FILES[labels.pop()])]


def leg_a_public() -> dict[str, dict]:
    """Leg-A public rows by id — the referent side of every comparison in this module."""
    return {r["id"]: r for r in P._read_jsonl(P.BASELINE_PREDS)
            if r.get("leg") == P.LEG_A and r["split"] == "public"}


def _arm_load_config() -> dict:
    return dict(R3_ARM_LOAD_CONFIG)


def _kernel_decode() -> dict:
    """What the kernel's greedy path ACTUALLY passes to generate() — the same constants
    kernel_r3_baseline._greedy reads (sft.r3_config), not a copy of them."""
    return {"do_sample": R3_EVAL_DECODE["do_sample"], "gen_max_new_tokens": GEN_MAX_NEW_TOKENS}


def _canon(cfg) -> str:
    """Byte-equality of a load_config = canonical JSON over the parity keys."""
    return json.dumps({k: cfg.get(k) for k in LOAD_KEYS}, sort_keys=True)


# ---------------------------------------------------------------- A. verify (hard fail, no repair)
def verify_screen(screen_path=SCREEN_PREDS, meta_path=SCREEN_META, *, n_expected=P.SCREEN_N) -> dict:
    """Every precondition that must hold before the screen may reach the classifier.

    Returns the verified rows + the parity evidence. Raises SystemExit on ANY violation: there is
    no repair path, because the only fix for a screen run under the wrong config is a rerun."""
    screen_path = Path(screen_path)
    if not screen_path.exists():
        _fail(f"screen file not found: {screen_path} — the HUMAN ACTION screen has not been "
              "copied back yet; there is nothing to classify")
    rows = P._read_jsonl(screen_path)

    # 1a. exactly n rows, unique ids
    if len(rows) != n_expected:
        _fail(f"screen has {len(rows)} rows, expected exactly {n_expected} (SCREEN_N)")
    ids = [r["id"] for r in rows]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        _fail(f"duplicate task_ids in the screen: {dupes}")

    # 1b. every id is a PUBLIC task AND has a matching Leg-A row
    public = set(public_task_ids())
    base = leg_a_public()
    not_public = sorted(set(ids) - public)
    if not_public:
        _fail(f"screen task_ids not in the public split: {not_public}")
    missing = sorted(set(ids) - set(base))
    if missing:
        _fail(f"screen task_ids with no matching Leg-A row in {P.BASELINE_PREDS.name}: {missing}")

    # 2. load-config parity, BYTE-EQUAL against the SAME task's Leg-A row
    arm = _arm_load_config()
    for r in rows:
        got, want = r.get("load_config"), base[r["id"]].get("load_config")
        if got is None:
            _fail(f"screen row {r['id']!r} records no load_config — parity cannot be verified; "
                  "every generation artifact must record it (R3-2d)")
        if _canon(got) != _canon(want):
            diff = {k: (want.get(k), got.get(k)) for k in LOAD_KEYS if want.get(k) != got.get(k)}
            _fail(f"LOAD CONFIG DRIFT on {r['id']!r} (key: (leg_A, screen)) {diff} — the screen "
                  "tested a DIFFERENT path than the referent; rerun it, do not classify it")
        # The facts the screen exists to hold fixed, asserted BY NAME against the single committed
        # source (R3_ARM_LOAD_CONFIG), not only against the sibling row.
        for key in ("load_in_4bit", "double_quant", "revision", "device_map"):
            if got.get(key) != arm[key]:
                _fail(f"screen row {r['id']!r} load_config[{key!r}]={got.get(key)!r} != "
                      f"R3_ARM_LOAD_CONFIG {arm[key]!r} — wrong load path")

    # 3. decode parity on ALL rows: row-level record, else the meta sidecar, else the kernel path
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8")) \
        if Path(meta_path).exists() else None
    meta_decode = (meta or {}).get("eval_decode") or (meta or {}).get("decode")
    for r in rows:
        dec = r.get("decode") or meta_decode or _kernel_decode()
        mism = {k: (R1C_DECODE[k], dec.get(k)) for k in R1C_DECODE if dec.get(k) != R1C_DECODE[k]}
        if mism:
            _fail(f"DECODE DRIFT on {r['id']!r} (key: (R1c, screen)) {mism} — the screen must use "
                  "the frozen greedy decode (do_sample=False, max_new_tokens=1024)")

    return {"rows": rows, "n": len(rows), "load_config": arm, "decode": dict(R1C_DECODE),
            "decode_source": "row" if rows[0].get("decode") else
                             ("meta" if meta_decode else "kernel_constants"),
            "meta_present": meta is not None}


# ---------------------------------------------------------------- B. text identity (classifier input)
def first_diff(a: str, b: str) -> int:
    """Offset of the first differing character; len(shorter) when one is a prefix of the other."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def screen_identity(rows, base=None) -> dict:
    """Per-task sha256 of the generated TEXT, screen vs Leg A. Pure — writes nothing."""
    base = base if base is not None else leg_a_public()
    per, divergent = [], []
    for r in rows:
        ref = base[r["id"]]["completion"]
        got = r["completion"]
        same = got == ref
        rec = {"id": r["id"], "identical": same,
               "sha_screen": P._sha(got), "sha_leg_a": P._sha(ref)}
        if not same:
            off = first_diff(got, ref)
            rec["first_diff_offset"] = off
            rec["excerpt_screen"] = got[off:off + EXCERPT_CHARS]
            rec["excerpt_leg_a"] = ref[off:off + EXCERPT_CHARS]
            divergent.append(r["id"])
        per.append(rec)
    identical = sum(1 for t in per if t["identical"])
    return {"unit": "R3-2p", "n_screen": len(per), "identical_count": identical,
            "identity_rate": identical / len(per) if per else 0.0,
            "divergent_task_ids": divergent, "per_task": per}


# ---------------------------------------------------------------- C. grade cross-check (secondary)
def _passes(grade_path, split="public") -> dict[str, bool]:
    blk = json.loads(Path(grade_path).read_text(encoding="utf-8"))["splits"].get(split)
    if not blk:
        _fail(f"{Path(grade_path).name} has no {split!r} split")
    return {p["id"]: bool(p["functional_pass"]) for p in blk["problems"]}


def cross_check_grades(identity: dict, screen_grade=GRADE_SCREEN, leg_a_grade=None) -> dict:
    """Byte-identical text CANNOT grade differently. A violation is GRADER nondeterminism — a
    THIRD failure mode — and it STOPS the unit before any protocol is selected."""
    screen_pass = _passes(screen_grade)
    ref_pass = _passes(leg_a_grade or P.GRADE_A)
    checked, violations = 0, []
    for t in identity["per_task"]:
        if not t["identical"]:
            continue
        tid = t["id"]
        if tid not in screen_pass or tid not in ref_pass:
            _fail(f"task {tid!r} missing from a grade file (screen={tid in screen_pass}, "
                  f"leg_A={tid in ref_pass}) — the cross-check cannot run")
        checked += 1
        if screen_pass[tid] != ref_pass[tid]:
            violations.append({"id": tid, "screen_pass": screen_pass[tid],
                               "leg_a_pass": ref_pass[tid], "sha": t["sha_screen"]})
    if violations:
        _fail("GRADER NONDETERMINISM — byte-identical generations graded DIFFERENTLY: "
              f"{violations}. This is a THIRD failure mode (not generation variance, not "
              "quantization). STOP: no protocol selection is emitted.")
    return {"identical_tasks_checked": checked, "violations": [], "grader_deterministic": True}


# ---------------------------------------------------------------- D. apply the FROZEN selector
def apply_selector(identical_count: int, n_screen: int = P.SCREEN_N) -> dict:
    label, proto = P.select(identical_count, n_screen)     # imported, NOT re-implemented
    if "UNCHANGED" not in proto["threshold"] or "p<0.05" not in proto["threshold"]:
        _fail(f"protocol {label} no longer states the thresholds as UNCHANGED")
    return {"identical_count": identical_count, "n_screen": n_screen, "label": label,
            "protocol": proto, "decision": P.DECISION_ID,
            "thresholds_unchanged": THRESHOLDS_UNCHANGED, **BRANCH[label]}


# ---------------------------------------------------------------- E. D-number consistency guard
# Inside the D59 entry, a bare "D58" is legitimate ONLY when it names the OTHER decision (the
# R3-2n drift verdict) or the wording D59 supersedes. A "D58" pointing at the amendment ITSELF is
# the doc bug this guards against — the unit spec called the amendment "D58" before the clash with
# the drift verdict was noticed.
_D58_OK_CONTEXT = ("already taken", "drift", "SUPERSEDES", "supersedes", "discharges",
                   "as written in", "pre-committed", "recorded as D59")


def d59_entry(path=DECISIONS) -> str:
    txt = Path(path).read_text(encoding="utf-8")
    m = re.search(r"^\d{4}-\d{2}-\d{2} \| D59\b", txt, re.M)
    if not m:
        _fail("no D59 entry found in DECISIONS.md")
    nxt = re.search(r"^\d{4}-\d{2}-\d{2} \| D\d+\b", txt[m.end():], re.M)
    return txt[m.start():m.end() + nxt.start()] if nxt else txt[m.start():]


def dangling_d58_refs(entry: str | None = None) -> list[str]:
    """Occurrences of 'D58' inside the D59 entry with no disambiguating context nearby."""
    entry = entry if entry is not None else d59_entry()
    bad = []
    for m in re.finditer(r"D58", entry):
        window = entry[max(0, m.start() - 90):m.end() + 90]
        if not any(k in window for k in _D58_OK_CONTEXT):
            bad.append(" ".join(window.split()))
    return bad


# ---------------------------------------------------------------- CLI
def _assert_immutable():
    now = P.immutable_shas()
    for k, want in P.IMMUTABLE_SHAS.items():
        if now[k] != want:
            _fail(f"immutable sha changed for {k}: {want} -> {now[k]}")


def _ingest(write: bool = True) -> int:
    _assert_immutable()
    ver = verify_screen()
    ident = screen_identity(ver["rows"])
    ident["load_config_parity"] = "BYTE-EQUAL to leg A on all rows"
    ident["decode_parity"] = ver["decode"]
    ident["decode_source"] = ver["decode_source"]

    cross = None
    if GRADE_SCREEN.exists():
        cross = cross_check_grades(ident)          # raises on grader nondeterminism
        ident["grade_cross_check"] = cross
    sel = apply_selector(ident["identical_count"], ident["n_screen"])
    sel["grade_cross_check"] = cross or "PENDING — grade_screen_4bit.json not present"

    if write:
        IDENTITY_OUT.parent.mkdir(parents=True, exist_ok=True)
        IDENTITY_OUT.write_text(json.dumps(ident, indent=2, sort_keys=True) + "\n",
                                encoding="utf-8")
        SELECTED_OUT.write_text(json.dumps(sel, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"SCREEN {ident['identical_count']}/{ident['n_screen']} byte-identical -> {sel['label']}")
    print(f"  protocol: {sel['protocol']['protocol']}")
    print(f"  referent_form: {sel['referent_form']}")
    print(f"  blocker: {sel['blocker_state']}")
    print(f"  {sel['thresholds_unchanged']}")
    print(f"  next: {sel['next']}")
    if ident["divergent_task_ids"]:
        print(f"  divergent: {ident['divergent_task_ids']}")
    return 0


def _check() -> int:
    """Re-derive identity + parity + selector from artifacts on disk. No GPU, no re-grade."""
    _assert_immutable()
    bad = dangling_d58_refs()
    if bad:
        _fail(f"D59 entry contains {len(bad)} dangling 'D58' self-reference(s): {bad}")
    print(f"CHECK OK — immutable shas unchanged | public split {len(public_task_ids())} tasks | "
          "D59 entry has no dangling D58 self-reference")

    if not SCREEN_PREDS.exists():
        print(f"  screen: PENDING — {SCREEN_PREDS.name} absent. No protocol may be selected; "
              "classify_determinism has no input.")
        print(f"  {THRESHOLDS_UNCHANGED} (both branches, D59)")
        return 0

    ver = verify_screen()
    ident = screen_identity(ver["rows"])
    sel = apply_selector(ident["identical_count"], ident["n_screen"])
    if GRADE_SCREEN.exists():
        cross_check_grades(ident)
    for path, key, want in ((IDENTITY_OUT, "identical_count", ident["identical_count"]),
                            (SELECTED_OUT, "label", sel["label"])):
        if not path.exists():
            _fail(f"{path.name} missing — run --ingest")
        got = json.loads(path.read_text(encoding="utf-8"))[key]
        if got != want:
            _fail(f"{path.name}[{key}] = {got!r} but re-derives to {want!r}")
    print(f"  screen: {ident['identical_count']}/{ident['n_screen']} identical -> {sel['label']} "
          f"| referent_form: {sel['referent_form']} | blocker: {sel['blocker_state']}")
    print(f"  {sel['thresholds_unchanged']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3-2p determinism-screen ingest + selector (D59)")
    ap.add_argument("--check", action="store_true",
                    help="re-derive identity + parity + selector from artifacts (no re-grade)")
    ap.add_argument("--ingest", action="store_true",
                    help="verify the screen, compute identity, apply the frozen selector")
    args = ap.parse_args(argv)
    if args.ingest:
        return _ingest()
    if args.check:
        return _check()
    ap.error("nothing to do: pass --check or --ingest")


if __name__ == "__main__":
    sys.exit(main())
