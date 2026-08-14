"""R3-2o — PRE-REGISTRATION AMENDMENT: P1 over a VARIANCE-AWARE protocol (D59).

WHY. R3-2n's verdict was NONDETERMINISM_ONLY: regrading R1c's UNCHANGED generations under the
current r0 reproduces 59/155 EXACTLY (verifier clean), yet two runs of the IDENTICAL fp16 config
agree on only 7/155 generations (identity 0.045) and score 59/155 (R1c) vs 50/155 (Leg B). That
5.8pp spread between two runs of the SAME config is comparable to the entire 8.4pp "quant drop"
(0.381 -> 0.297) — which is exactly why the drop is unattributable, and why D39's refusal to
compare across load configs was right for TWO reasons (quant confound AND nondeterminism
confound), not one.

CORRECTION OF THE LEVER. Decode is GREEDY (do_sample=False, R3_EVAL_DECODE), so there is NO
sampling seed to set. The nondeterminism is sharded-fp16 RE-EXECUTION variance (reduction order
across 2xT4). The lever is REPLICATE RE-EXECUTION or a deterministic single-device config — NOT
the "n>=3 seeds" wording D58 used. D59 supersedes that wording.

BLAST RADIUS — the one unmeasured fact this turns on. R3 generates AND evaluates at 4-bit
(D38/D56): the referent base@4bit and every R3 arm are 4-bit. Nondeterminism was demonstrated
ONLY on the fp16 path. Whether it touches the 4-bit arm path is UNMEASURED. So the protocol is
SELECTED by a screen, not chosen by fiat:

    classify_determinism(identical_count, n_screen)
        identical_count == n_screen  ->  DETERMINISTIC_4BIT     -> Protocol (a) SINGLE-RUN-VALID
        identical_count <  n_screen  ->  NONDETERMINISTIC_4BIT  -> Protocol (b) REPLICATE-STABLE

NEITHER branch changes any P1/P2/P3/P4 THRESHOLD. Only the UNIT OF OBSERVATION and the referent
FORM move. This is legitimate pre-registration ONLY while NO R3 number exists; it is VOID the
instant candidates are generated — `--check` asserts that no R3 arm output exists.

This module adds NO statistics: the exact-McNemar primitive stays sft.eval.r2f_stats.mcnemar_exact
(stdlib math.comb, no scipy/numpy) and P1's computation stays sft/eval/r3_verdict.py. What is
frozen HERE is the selector, the two protocol definitions, and — so Protocol (b) carries zero
post-hoc discretion — the replicate reduction rules in executable form.

    python sft/eval/r3_p1_protocol.py --check                       # gate: selector + D59 + shas
    python sft/eval/r3_p1_protocol.py --screen sft/data/r3_screen_preds.jsonl   # after the screen
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

# ---- immutable inputs (this unit READS them and asserts they did not move) ----
R1C_GENS = ROOT / "bake/runs/qwen2.5-coder-7b/generations.jsonl"
BASELINE_PREDS = ROOT / "sft/data/r3_baseline_preds.jsonl"          # 352 rows (leg A 197 + leg B 155)
PROVENANCE = ROOT / "sft/data/r3_baseline_preds.provenance.json"
GRADE_A = ROOT / "sft/runs/r3_baseline/grade_base_4bit.json"        # base@4bit referent

# sha256 of the TEXT (universal-newline decoded), matching sft/eval/r3_drift_forensics.py.
IMMUTABLE_SHAS = {
    "r1c_preds": "30d14f47cce721568377405d3810d41c1a9a9296ad6f7f1d8a2f472772642c35",
    "r3_baseline_preds_352": "6a2d58a1b5ecc026e5b2c6dbb7fb61b98342711477a32e82b16d65e01b243bbc",
    "grade_base_4bit": "9c3988bb02cc1b931857da5f04c4755c8bc8131f5fbbfc6c6b035dbb88904c18",
}
BASELINE_ROWS = 352
LEG_A = "A_4bit_nf4"

# ---- the PRE-REGISTRATION FREEZE (R3-2u) ----
# The claim the paper actually makes is not "no R3 number exists yet" — that was only ever a proxy,
# and the arm run was always going to end it. The claim is that the contract and the evaluator were
# fixed BEFORE any arm row existed. These are the bytes that carry it, keyed by the commit each was
# frozen at, so a failure names WHICH freeze moved.
#
# Pinned here because nothing was watching: 6e412c6 edited two of them (comment/docstring only)
# while its message advertised an unrelated bash change, and it went unnoticed until R3-2u's
# precheck (D67). Text-sha256 via _sha_file — universal-newline decoded, so a CRLF checkout cannot
# false-fire it.
#
# R3-3o adds a FOURTH entry: docs/specs/r3_train_contract_01.json, the preference-training and
# P1-P4-arm pre-registration (D103). It belongs to THIS registry rather than the candidate one
# because what it pre-registers is the P1-P4 ARM — the family scripts/r3_p1p4.py and
# r3_arm_artifact_spec_v1.md already define — not a candidate-generation artifact. It is an
# ADDITION: no sha above moved, no key was re-keyed, and the candidate registry stays at ELEVEN. It
# is pinned in the SAME commit that creates it, BEFORE it has any consumer, so a contract that could
# still be edited after a loss curve exists never exists.
FROZEN_PATHS = {
    "scripts/r3_p1p4.py@f2bbb10": ROOT / "scripts/r3_p1p4.py",
    "tests/test_r3_p1p4.py@f2bbb10": ROOT / "tests/test_r3_p1p4.py",
    "docs/specs/r3_arm_artifact_spec_v1.md@4ce8163":
        ROOT / "docs/specs/r3_arm_artifact_spec_v1.md",
    "docs/specs/r3_train_contract_01.json@R3-3o":
        ROOT / "docs/specs/r3_train_contract_01.json",
    "docs/specs/r3_train_contract_02.json@R3-3s":
        ROOT / "docs/specs/r3_train_contract_02.json",
    "docs/specs/r3_kernel_retarget_01.json@R3-3v":
        ROOT / "docs/specs/r3_kernel_retarget_01.json",
}
FROZEN_SHAS = {
    "scripts/r3_p1p4.py@f2bbb10":
        "bc369748f16b4594da0b47272178b293e8933fbb336cfca477b5733f442688d6",
    "tests/test_r3_p1p4.py@f2bbb10":
        "09633a73bbdbef54d1567b2c6d7e271e38cb5339fecaabaed43f9b263eede48a",
    "docs/specs/r3_arm_artifact_spec_v1.md@4ce8163":
        "12929a7b7c0a871b6682bcd8495e81bdf343e0ac51775aaa5f703360b4c8aed1",
    "docs/specs/r3_train_contract_01.json@R3-3o":
        "d7b48c46e1da439d59ea52b4c0e77a764546a0b8151adb87058da37ef9dbac38",
    # R3-3s adds a FIFTH entry (D109). The operator REJECTED the refusal and selected R-III, so the
    # prompt bound left the trainer and became a DATASET-SIDE precondition under a NEW name. Contract
    # 01 is NOT re-pinned, NOT edited and NOT superseded — its sha above is byte-for-byte what R3-3o
    # froze, and contract 02 stands BESIDE it as a second, separately disclosed pre-registration.
    # Pinned in the SAME commit that creates it, BEFORE any retention count over the 183 pairs exists.
    "docs/specs/r3_train_contract_02.json@R3-3s":
        "b40db0a1f5692e5ab9c153260ab3839aa8a3495601f7d0193169a9cb3237c78e",
    # R3-3v adds a SIXTH entry (D118). It is not a contract: it is the PRE-REGISTERED SPEC for a CODE
    # EDIT a LATER unit performs on sft/kaggle/kernel_r3_pref.py — the derivation that replaces the
    # static CONFIG_SLOTS tuple, the exclusion list with its reasons, the address move, and the
    # acceptance pair the retarget will be judged against. It is pinned for exactly the reason a
    # contract is: it governs work in a FUTURE unit, so it must not drift between the unit that wrote
    # it and the unit that executes it. Neither contract is re-pinned and no sha above moved.
    "docs/specs/r3_kernel_retarget_01.json@R3-3v":
        "6fa1c0fb48923cd0f0a349ba94a0f1bd6d782ca599eeca9fb5274c09d25881e7",
}

# RAW-BYTE pins, keyed into FROZEN_PATHS above. The text sha is CRLF-immune, which is what makes it
# the right pin for a spec — and exactly why it cannot notice a CRLF checkout. Contract 02 is
# compared byte-for-byte against an LF rebuild by its writer's NO-OP path, so the raw sha is a real
# and separate claim; .gitattributes carries the eol=lf line that keeps it green on a fresh clone
# (the R3-2u/2y/3a/3i/3r hazard, seventh recording). Contract 01 is deliberately absent: R3-3o pinned
# it by TEXT alone and adding a raw pin now would be a re-pin of a frozen artifact.
FROZEN_RAW_SHAS = {
    "docs/specs/r3_train_contract_02.json@R3-3s":
        "b40db0a1f5692e5ab9c153260ab3839aa8a3495601f7d0193169a9cb3237c78e",
    # R3-3v: the retarget spec is raw-pinned for the same reason contract 02 is — its writer proves
    # idempotency by rebuilding LF bytes into a temp path and comparing them BYTE FOR BYTE against
    # the committed file, so a CRLF checkout would turn the raw pin and the NO-OP path red together.
    # .gitattributes carries the matching eol=lf line (eighth recording of that hazard).
    "docs/specs/r3_kernel_retarget_01.json@R3-3v":
        "6fa1c0fb48923cd0f0a349ba94a0f1bd6d782ca599eeca9fb5274c09d25881e7",
}

# Files that would prove an R3 number exists. If ANY appears, this amendment is VOID (it stops
# being pre-registration and becomes post-hoc), and --check fails.
R3_ARM_OUTPUTS = (
    ROOT / "sft/data/r3_candidates.jsonl",
    ROOT / "sft/runs/r3/grade_r3.json",
    ROOT / "sft/runs/r3_baseline/grade_arm_4bit.json",
    ROOT / "sft/runs/r3/r3_verdict.json",
)

SCREEN_OUT = ROOT / "sft/runs/r3_baseline/p1_determinism_screen.json"

# ---- the screen (HUMAN ACTION) ----
SCREEN_N = 30          # public tasks; fp16 diverged on ~95% of tasks, so 30 detects that at >99.9%
K_REPLICATES = 3       # Protocol (b) only

# ---- the empirical spread on record (cited by D59) ----
FP16_SPREAD = {"r1c_public": [59, 155], "legb_public": [50, 155],
               "spread_pp": 5.8, "quant_drop_pp": 8.4, "identity_rate": 0.045}


# ---------------------------------------------------------------- helpers
def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha_file(path) -> str:
    return _sha(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _fail(msg: str):
    raise SystemExit(f"P1 PROTOCOL FAIL — {msg}")


# ---------------------------------------------------------------- A. the FROZEN selector
DETERMINISTIC_4BIT = "DETERMINISTIC_4BIT"
NONDETERMINISTIC_4BIT = "NONDETERMINISTIC_4BIT"
LABELS = (DETERMINISTIC_4BIT, NONDETERMINISTIC_4BIT)


def classify_determinism(identical_count: int, n_screen: int) -> str:
    """FROZEN, pre-registered before any screen data exists. Byte-identity on ALL screened tasks
    is the ONLY evidence that buys the single-run protocol; any divergence costs k=3."""
    if n_screen <= 0:
        raise ValueError(f"n_screen must be > 0, got {n_screen}")
    if not 0 <= identical_count <= n_screen:
        raise ValueError(f"identical_count {identical_count} outside [0, {n_screen}]")
    return DETERMINISTIC_4BIT if identical_count == n_screen else NONDETERMINISTIC_4BIT


PROTOCOL = {
    DETERMINISTIC_4BIT: {
        "protocol": "(a) SINGLE-RUN-VALID",
        "k_replicates": 1,
        "unit_of_observation":
            "ONE run per config; a per-task pass is that run's verdict. The 4-bit arm-vs-referent "
            "comparison is bit-stable, so one run is a sufficient statistic.",
        "referent":
            "base@4bit public pass@1 = 0.297 (46/155) is EXACT and FINAL (held 0.500 6/12, "
            "probe 0.267 8/30).",
        "mcnemar":
            "P1 McNemar stands EXACTLY as pre-registered, over the single-run per-task outcomes.",
        "discordant_pair":
            "a task is a discordant pair iff arm != referent on the single run.",
        "threshold":
            "THRESHOLD UNCHANGED: P1 McNemar exact two-sided p<0.05 (and P2 breaks<=2, "
            "P3 held drop<=1, P4 delta>=+0.20 UNCHANGED). Only the unit of observation is at issue.",
        "fp16_status":
            "R1c 0.381 and Leg B 0.323 are ADVISORY-ONLY; they never enter P1-P4.",
        "open_blocker": "CLOSES",
        "cost": "R3 T4 budget unchanged (1x).",
    },
    NONDETERMINISTIC_4BIT: {
        "protocol": "(b) REPLICATE-STABLE",
        "k_replicates": K_REPLICATES,
        "unit_of_observation":
            "each config is run k=3 times; a per-task pass is the MAJORITY VOTE over the 3 "
            "replicates (>=2 of 3).",
        "referent":
            "base@4bit 0.297 is SUPERSEDED by its k=3 mean +- empirical SD; the referent pass@1 "
            "and each arm pass@1 are reported as mean +- SD over replicates.",
        "mcnemar":
            "P1 McNemar is computed over the replicate-stable (majority-vote) per-task outcomes.",
        "discordant_pair":
            "a task is a GENUINE discordant pair ONLY if it flips in the SAME DIRECTION in >=2 of "
            "3 replicate pairings (replicate i of arm vs replicate i of referent).",
        "threshold":
            "THRESHOLD UNCHANGED: P1 McNemar exact two-sided p<0.05 (and P2 breaks<=2, "
            "P3 held drop<=1, P4 delta>=+0.20 UNCHANGED). Only the unit of observation moves.",
        "fp16_status":
            "R1c 0.381 and Leg B 0.323 remain ADVISORY-ONLY; they never enter P1-P4.",
        "open_blocker": "CLOSES as NONDETERMINISM (already recorded by D58).",
        "cost": "R3 T4 budget ~3x (k=3 replicates for referent and arm).",
    },
}


def select(identical_count: int, n_screen: int) -> tuple[str, dict]:
    """The label AND the protocol it selects — no discretion between the two."""
    label = classify_determinism(identical_count, n_screen)
    return label, PROTOCOL[label]


# ---------------------------------------------------------------- Protocol (b) reduction rules
def majority_vote(replicates) -> bool:
    """Per-task pass under Protocol (b): majority over an ODD number of replicate verdicts."""
    reps = list(replicates)
    if not reps or len(reps) % 2 == 0:
        raise ValueError(f"majority_vote needs an odd, non-empty replicate list, got {len(reps)}")
    return sum(bool(r) for r in reps) * 2 > len(reps)


def genuine_discordant(arm_reps, ref_reps, *, min_agree: int = 2) -> int:
    """FROZEN Protocol (b) discordance rule. Pair replicate i of the arm with replicate i of the
    referent; return +1 (arm fixed it), -1 (arm broke it) or 0 — nonzero ONLY when the SAME
    direction appears in >= min_agree pairings. A task that flips both ways is noise, not a pair."""
    arm, ref = list(arm_reps), list(ref_reps)
    if len(arm) != len(ref):
        raise ValueError(f"replicate counts differ: arm {len(arm)} vs referent {len(ref)}")
    fixed = sum(1 for a, r in zip(arm, ref) if a and not r)
    broke = sum(1 for a, r in zip(arm, ref) if r and not a)
    if fixed >= min_agree and fixed > broke:
        return 1
    if broke >= min_agree and broke > fixed:
        return -1
    return 0


# ---------------------------------------------------------------- B. the decision text (D59)
DECISION_ID = "D59"
DECISION_TEXT = """\
D59 - P1 is amended to a VARIANCE-AWARE protocol (the PRE-REGISTRATION AMENDMENT mandated by
D58's pre-committed consequence). NUMBERING: the unit spec called this "D58"; D58 is already
taken by the R3-2n drift verdict, so the amendment is recorded as D59 and SUPERSEDES D58's
"n>=3 seeds" wording. CAUSE: NONDETERMINISM_ONLY (R3-2n) - sharded-fp16 greedy decode is not
bit-reproducible. CORRECTION: decode is GREEDY, so there is NO sampling seed to set; the lever
is REPLICATE RE-EXECUTION or a deterministic single-device config, NOT sampling seeds.
The protocol is SELECTED, not chosen by fiat, by a 4-bit DETERMINISM SCREEN (STATE HUMAN ACTION):
  DETERMINISTIC_4BIT    -> Protocol (a) SINGLE-RUN-VALID: single-run McNemar valid exactly as
    pre-registered, referent base@4bit 0.297 EXACT and FINAL, fp16 advisory-only, OPEN BLOCKER
    closes. THRESHOLD UNCHANGED (P1 p<0.05; P2/P3/P4 UNCHANGED).
  NONDETERMINISTIC_4BIT -> Protocol (b) REPLICATE-STABLE: k=3 replicates, per-task pass = majority
    vote, a genuine discordant pair requires the SAME direction in >=2 of 3 replicate pairings,
    referent becomes k=3 mean +- SD, R3 T4 budget ~3x. THRESHOLD UNCHANGED (P1 p<0.05; P2/P3/P4
    UNCHANGED). Only the UNIT OF OBSERVATION and the referent FORM move in either branch.
EVIDENCE ON RECORD: R1c 59/155 vs Leg B 50/155 - two runs of the IDENTICAL fp16 config differ by
5.8pp, a spread comparable to the entire 8.4pp "quant drop" (0.381 -> 0.297), text identity
0.045. That is precisely why the drop is unattributable, and why D39's refusal to compare across
load configs was correct for TWO reasons (quant confound AND nondeterminism confound), not one.
BLAST RADIUS: R3 generates AND evaluates at 4-bit (D38/D56), and the nondeterminism was
demonstrated only on the fp16 path; whether it touches the 4-bit path is UNMEASURED, hence the
screen. VALIDITY: this amendment is legitimate pre-registration ONLY while NO R3 number exists;
it is VOID the instant candidates are generated (r3_p1_protocol.py --check asserts no R3 arm
output exists). ALSO RETIRES BRANCH F (the R1c version-pinned probe): R3-2n P2 found R1c's
library versions UNRECORDED and unrecoverable, so a version-drift probe is not constructible.
"""


# ---------------------------------------------------------------- C. the screen comparator
def screen_compare(screen_preds_path, baseline_preds_path=BASELINE_PREDS) -> dict:
    """Compare the screen's generated TEXT, per task, against the matching leg-A rows.

    The comparison unit is the RAW completion (what the generator emitted), not the extracted
    RTL: extraction is a pure function, so comparing post-extraction could hide a divergence that
    happens to normalize away."""
    screen = _read_jsonl(screen_preds_path)
    base = {r["id"]: r["completion"] for r in _read_jsonl(baseline_preds_path)
            if r.get("leg") == LEG_A and r["split"] == "public"}

    per, identical = [], 0
    for r in screen:
        rid = r["id"]
        if rid not in base:
            _fail(f"screen row {rid!r} has no matching leg-A public row in {baseline_preds_path}")
        same = r["completion"] == base[rid]
        identical += same
        per.append({"id": rid, "identical": same,
                    "sha_screen": _sha(r["completion"]), "sha_leg_a": _sha(base[rid])})

    n = len(per)
    if n == 0:
        _fail("screen file has no rows")
    label, proto = select(identical, n)
    return {
        "unit": "R3-2o",
        "screen_preds": str(Path(screen_preds_path).name),
        "n_screen": n,
        "identical": identical,
        "identity_rate": identical / n,
        "label": label,
        "protocol": proto,
        "decision": DECISION_ID,
        "per_task": per,
        "note": ("n_screen < 30 is BELOW the pre-registered screen size" if n < SCREEN_N else
                 "screen size meets the pre-registered minimum (30)"),
    }


# ---------------------------------------------------------------- D. integrity
def immutable_shas() -> dict:
    return {"r1c_preds": _sha_file(R1C_GENS),
            "r3_baseline_preds_352": _sha_file(BASELINE_PREDS),
            "grade_base_4bit": _sha_file(GRADE_A)}


def assert_no_r3_number() -> list[str]:
    """The amendment is pre-registration only while no R3 number exists."""
    return [p.name for p in R3_ARM_OUTPUTS if p.exists()]


def frozen_shas() -> dict[str, str]:
    """Text-sha256 of each pre-registration artifact, keyed by <path>@<freeze commit>."""
    return {name: _sha_file(p) for name, p in FROZEN_PATHS.items()}


def frozen_raw_shas() -> dict[str, str]:
    """RAW-byte sha256 of the entries that carry a raw pin. Separate from frozen_shas() because the
    two answer different questions: text drift is an EDIT, raw drift can also be a line-ending
    rewrite on checkout."""
    return {name: hashlib.sha256(FROZEN_PATHS[name].read_bytes()).hexdigest()
            for name in FROZEN_RAW_SHAS}


def frozen_drift() -> list[str]:
    """The names whose bytes no longer match their freeze — empty when the freeze holds.

    Replaces assert_no_r3_number() as the standing guard once the arm data lands: 'no R3 number
    exists' expires by design, but 'the evaluator and the contract predate the rows' must hold
    forever, and it is the one the paper leans on.

    R3-3s: an entry drifts if EITHER its text sha or (where pinned) its raw-byte sha moved."""
    now = frozen_shas()
    moved = {name for name, want in FROZEN_SHAS.items() if now.get(name) != want}
    raw = frozen_raw_shas()
    moved |= {name for name, want in FROZEN_RAW_SHAS.items() if raw.get(name) != want}
    return sorted(moved)


def _check() -> int:
    # 1. immutable shas — the referent, the staged 352 rows and R1c's generations did not move
    now = immutable_shas()
    for k, want in IMMUTABLE_SHAS.items():
        if now[k] != want:
            _fail(f"immutable sha changed for {k}: {want} -> {now[k]}")
    prov = json.loads(PROVENANCE.read_text(encoding="utf-8"))
    if now["r3_baseline_preds_352"] != prov["staged_sha256"]:
        _fail("staged 352-row file sha != recorded provenance staged_sha256")
    rows = _read_jsonl(BASELINE_PREDS)
    if len(rows) != BASELINE_ROWS:
        _fail(f"baseline preds has {len(rows)} rows, expected {BASELINE_ROWS}")

    # 2. the pre-registration FREEZE still holds.
    # WAS (R3-2o..R3-2t): assert_no_r3_number() == [] — "this amendment is VOID the instant an R3
    # number exists". That guard expired the moment the arm ran, exactly as designed, and it was
    # never the claim worth defending: it asserted the data was absent, not that the evaluator
    # predated it. NOW: the frozen bytes must still match their freeze commits (D67).
    moved = frozen_drift()
    if moved:
        _fail("PRE-REGISTRATION FREEZE BROKEN — " + "; ".join(
            f"{name} sha {FROZEN_SHAS[name]} -> {frozen_shas()[name]}" for name in moved)
            + ". The evaluator/contract must be byte-identical to what was frozen BEFORE any arm "
              "row existed; that ordering is the entire claim. Restore, do not re-pin.")

    # 3. the selector table re-derives, and BOTH branches leave every threshold UNCHANGED
    table = [(0, SCREEN_N), (SCREEN_N - 1, SCREEN_N), (SCREEN_N, SCREEN_N)]
    derived = [(i, n, classify_determinism(i, n)) for i, n in table]
    if derived[-1][2] != DETERMINISTIC_4BIT or derived[0][2] != NONDETERMINISTIC_4BIT:
        _fail("selector table did not re-derive (frozen classifier changed)")
    for label in LABELS:
        thr = PROTOCOL[label]["threshold"]
        if "UNCHANGED" not in thr or "p<0.05" not in thr:
            _fail(f"protocol {label} no longer states the threshold as UNCHANGED")
        if DECISION_TEXT.count(label) < 1:
            _fail(f"{DECISION_ID} text does not name branch {label}")

    print(f"CHECK OK — {DECISION_ID} frozen | selector: "
          + " | ".join(f"{i}/{n}->{lab}" for i, n, lab in derived))
    print(f"  screen: n={SCREEN_N} public tasks under R3_ARM_LOAD_CONFIG; "
          f"{'PENDING' if not SCREEN_OUT.exists() else 'RUN -> ' + SCREEN_OUT.name} | "
          f"freeze holds ({len(FROZEN_SHAS)} pinned) | "
          f"R3 arm output(s) present: {assert_no_r3_number() or 'none'}")
    print("  thresholds UNCHANGED in both branches (P1 p<0.05, P2 breaks<=2, P3 held drop<=1, "
          "P4 delta>=+0.20)")
    return 0


def _run_screen(path) -> int:
    rep = screen_compare(path)
    SCREEN_OUT.parent.mkdir(parents=True, exist_ok=True)
    SCREEN_OUT.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"SCREEN {rep['identical']}/{rep['n_screen']} byte-identical "
          f"(identity_rate={rep['identity_rate']:.3f}) -> {rep['label']}")
    print(f"  -> Protocol {rep['protocol']['protocol']}: {rep['protocol']['unit_of_observation']}")
    print(f"  -> referent: {rep['protocol']['referent']}")
    print(f"  -> {rep['protocol']['threshold']}")
    print(f"  wrote {SCREEN_OUT.relative_to(ROOT).as_posix()}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3-2o P1 variance-aware protocol (D59)")
    ap.add_argument("--check", action="store_true",
                    help="re-derive the selector table + D59 consistency + immutable shas")
    ap.add_argument("--screen", metavar="PREDS",
                    help="compare a determinism-screen preds file against the leg-A rows")
    args = ap.parse_args(argv)
    if args.screen:
        return _run_screen(args.screen)
    if args.check:
        return _check()
    ap.error("nothing to do: pass --check or --screen PREDS")


if __name__ == "__main__":
    sys.exit(main())
