#!/usr/bin/env python3
"""R3-3o — PRE-REGISTER the R3-3l preference-training run and the P1-P4 arm (D103).

Nothing here trains, generates, stages or books a GPU session. It fixes the recipe, the arm
definition and the abort conditions IN WRITING while no result exists to be tempted by — the
R3-2s/2t move (the arm contract pre-registered alone, the evaluator frozen against it: D65/D66/D67)
and the R3-3n move (D101 written before the arithmetic that selects a branch) applied to the one
surface with a dozen defensible knobs on it.

ONE DERIVATION, THREE MODES. `world()` reads every fact that already exists in the repo from its
existing source — never a re-spelled literal, never a hand copy:

    --emit-contract   docs/specs/r3_train_contract_01.json = DECLARED (the recipe, which exists
                      nowhere else yet) spliced with world().
    (default)         re-derive world() against the world and assert the FROZEN contract still
                      matches it, then write sft/runs/r3_train/preflight.<tag>.json.
    --smoke           execute sft/eval/r3_verdict.py ONCE on SYNTHETIC grade artifacts in a temp
                      dir. It has never run; discovering that AFTER an unrecoverable GPU session
                      is the failure this mode exists to prevent (D104).

The default mode does NOT trust the contract's literals: it recomputes world() and compares. That
is not tautological once the contract is frozen by sha in sft/eval/r3_p1_protocol.FROZEN_SHAS —
after the freeze, a drift on EITHER side goes red here.

Byte-idempotent by construction: no timestamps, no wall clock, no run ids.

    python scripts/r3_train_preflight.py --segment None --segment pool_growth_01
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r3_build_pairs as R          # noqa: E402 — the ONE pair/segment resolution path
import r3_cand_ingest as ING        # noqa: E402 — the FROZEN ingest; engagement is IMPORTED from it
import r3_cand_overlap as OV        # noqa: E402 — the LEG_A id reader
import r3_seq_reachability as RE    # noqa: E402 — R3-3n's DERIVED family rule, reused not re-spelled
from sft.r3_config import LEG_A_SPLITS, R3_ARM_LOAD_CONFIG  # noqa: E402 — the D56 single source

DECISIONS = ROOT / "docs/DECISIONS.md"
CONTRACT = ROOT / "docs/specs/r3_train_contract_01.json"
VERDICT_MODULE = ROOT / "sft/eval/r3_verdict.py"
POOL = ROOT / "sft/data/r3_prompt_pool.jsonl"
PREFLIGHT_DIR = ROOT / "sft/runs/r3_train"

# The referent, EXACT & FINAL. Asserted BY SHA and NEVER opened (D39/D64) — the counts below are
# quoted from the record, and re-measuring them is on this contract's forbidden list.
GRADE_BASE = ROOT / "sft/runs/r3_baseline/grade_base_4bit.json"
GRADE_BASE_SHA256 = "9c3988bb02cc1b931857da5f04c4755c8bc8131f5fbbfc6c6b035dbb88904c18"
REFERENT_COUNTS = {"public": [46, 155], "held": [6, 12], "probe": [8, 30]}

# The P1-P4 arm's grade artifact, BESIDE the referent. grade_arm_4bit.json is TAKEN — it is
# R3-2u's base re-execution, reclassified a pipeline positive control by D71 — so the
# preference-trained arm gets its own name and cannot land on the control's bytes.
ARM_GRADE = ROOT / "sft/runs/r3_baseline/grade_arm_pref_4bit.json"

# The four pre-registered thresholds. Written here as the THIRD independent spelling: they are
# ast-read out of r3_verdict.py with NO fallback and asserted equal to these AND to the contract's.
# A mismatch stops the unit; it is NOT reconciled by editing either side.
PREREG_THRESHOLDS = {"P1_ALPHA": 0.05, "P2_MAX_BASE_BREAKS": 2,
                     "P3_MAX_HELD_DROP": 1, "P4_MEMO_FLAG_DELTA": 0.20}

# The kernel that produced the referent's 197 rows, and the prompt-construction hop inside it.
REFERENT_KERNEL = ROOT / "sft/kaggle/kernel_r3_baseline.py"
PROMPT_FN = "_render"
GREEDY_FN = "_greedy"

# D97's eol enumeration. This unit writes ONLY .json, so the {.jsonl,.txt} set under these dirs must
# be BYTE-FOR-BYTE the same list before and after the write. tests/test_eol_pins.py is the durable
# guard; this is the same tie asserted at the moment of writing.
SEGMENT_DIRS = ("sft/runs/r3_pairs", "sft/runs/r3_pool_growth")
EOL_SUFFIXES = {".jsonl", ".txt"}

SEGMENTS = [None, "pool_growth_01"]


# --- the pre-registration gate ------------------------------------------------

def require_d103(path: Path = DECISIONS) -> str:
    """Refuse to run at all unless the pre-registration is already ruled. A contract that can be
    written and THEN justified is not a pre-registration; the refusal is a test, not a comment."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise SystemExit(f"REFUSING — cannot read {path}: {e}")
    if "D103" not in text:
        raise SystemExit(
            f"REFUSING — {path.name} carries no D103 entry. The preference-training recipe and the "
            "P1-P4 arm are pre-registered BEFORE the contract that carries them; without D103 on "
            "disk this script would be writing a recipe it could still revise. Nothing written.")
    return "D103"


# --- small helpers ------------------------------------------------------------

def _sha_text(path) -> str:
    """Universal-newline decoded — the rule both freeze registries pin text artifacts with."""
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _sha_bin(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(path) -> str:
    return Path(path).resolve().relative_to(ROOT).as_posix()


def _read_jsonl(path) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines()
            if ln.strip()]


def _blob(obj) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _tag(segments) -> str:
    return "union_" + "_".join(sorted(str(s) for s in segments))


# --- values LOCATED by ast, with NO fallback ---------------------------------

def read_verdict_thresholds() -> dict:
    """The four P1-P4 thresholds, read out of sft/eval/r3_verdict.py BY ast. No fallback: a missing
    name raises rather than quietly yielding the pre-registered value, because a fallback would let
    the module and the contract agree by virtue of this reader rather than by virtue of the code."""
    tree = ast.parse(VERDICT_MODULE.read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in PREREG_THRESHOLDS:
            found[node.targets[0].id] = ast.literal_eval(node.value)
    missing = sorted(set(PREREG_THRESHOLDS) - set(found))
    if missing:
        raise SystemExit(
            f"{VERDICT_MODULE.name} does not declare {missing} at module level. The aggregate stop "
            "rule's thresholds could not be LOCATED, and this reader has no fallback by design — a "
            "fallback would make the contract agree with itself. Nothing written.")
    return found


def locate_prompt_path() -> dict:
    """The prompt-construction path that produced the referent's 197 rows, ast-derived.

    The 197 leg-A rows come from sft/kaggle/kernel_r3_baseline.py, whose generation hop is
    `_greedy(model, tok, task["prompt"])` -> `_render(tok, prompt)`, and `_render` is IMPORTED from
    sft.kaggle.kernel_r3. Both ends are asserted: exactly one import of the name into the kernel,
    exactly one call of it inside _greedy, exactly one definition of it in the module named. If any
    of those is not exactly one, this STOPS rather than inventing a path."""
    tree = ast.parse(REFERENT_KERNEL.read_text(encoding="utf-8"))
    imports = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
               and any(a.name == PROMPT_FN and a.asname is None for a in n.names)]
    if len(imports) != 1:
        raise SystemExit(
            f"{REFERENT_KERNEL.name} imports {PROMPT_FN} from {len(imports)} modules — the prompt "
            "path the referent's 197 rows were built through is AMBIGUOUS. STOP: do not invent one.")
    module = imports[0].module
    greedy = next((n for n in ast.walk(tree)
                   if isinstance(n, ast.FunctionDef) and n.name == GREEDY_FN), None)
    if greedy is None:
        raise SystemExit(
            f"{REFERENT_KERNEL.name} has no {GREEDY_FN} — the generation hop moved. STOP.")
    calls = [n for n in ast.walk(greedy) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == PROMPT_FN]
    if len(calls) != 1:
        raise SystemExit(
            f"{GREEDY_FN} calls {PROMPT_FN} {len(calls)} times — AMBIGUOUS prompt construction. STOP.")
    src = ROOT / (module.replace(".", "/") + ".py")
    defs = [n for n in ast.walk(ast.parse(src.read_text(encoding="utf-8")))
            if isinstance(n, ast.FunctionDef) and n.name == PROMPT_FN]
    if len(defs) != 1:
        raise SystemExit(f"{src.name} defines {PROMPT_FN} {len(defs)} times — AMBIGUOUS. STOP.")
    return {"path": f"{module}.{PROMPT_FN}",
            "located_by": "ast",
            "derivation": (f"{_rel(REFERENT_KERNEL)}::{GREEDY_FN} calls {PROMPT_FN} exactly once; "
                           f"{PROMPT_FN} is imported from exactly one module ({module}) and defined "
                           f"exactly once in {_rel(src)}"),
            "defined_in": _rel(src),
            "why": ("the arm must be built through the SAME prompt path as the referent's 197 rows; "
                    "a second renderer would be a confound on top of the arm (D39)")}


# --- THE DECLARED RECIPE — the part that exists nowhere else yet ---------------
#
# Fixed IN ADVANCE and NOT a tuning surface (D103): one recipe, one fixed epoch count, no early
# stopping, no checkpoint selection. Every knob below is the surface on which a null result becomes
# "we just needed to tune it", which is exactly why it is written before any loss curve exists.
TRAINING = {
    "base_model_locked": "qwen2.5-coder-7b",
    "objective": "DPO",
    "loss": "sigmoid",
    "beta": 0.1,
    "adapter": {"kind": "LoRA", "r": 16, "alpha": 32, "dropout": 0.05,
                "targets": "the attention + MLP projections"},
    "reference_model": {
        "construction": "the SAME 4-bit base with the adapter DISABLED",
        "separate_reference_weights": False,
        "why": ("a second set of reference weights is a second load config waiting to happen "
                "(D38/D39/D56)")},
    "epochs": 2,
    "epochs_fixed": True,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "effective_batch_size": 8,
    "learning_rate": 5e-5,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.1,
    "max_length": 1536,
    "max_prompt_length": 512,
    "gradient_checkpointing": True,
    "precision": {
        "compute": "fp16",
        "bf16": False,
        "reason": ("the accelerator is Turing (T4); bf16 is UNAVAILABLE on it. This is a HARDWARE "
                   "CONSTRAINT recorded as the REASON, not a preference and not a knob")},
    "seed": {"policy": "BY CODE (D40)",
             "why": "a seed passed by hand is a seed that can be re-passed after seeing a loss"},
    "early_stopping": False,
    "checkpoint_selection": "final, no selection",
    "n_runs": 1,
    "n_runs_rule": ("D103: the FIRST run whose artifacts pass the pre-registered engagement and "
                    "parity checks IS the arm. A later run may be PRESERVED as a record (D79) but "
                    "may never REPLACE it."),
    "library": {
        "name": None,
        "version": None,
        "filled_by": "R3-3p (the kernel unit), FROM THE ENVIRONMENT IT ACTUALLY RUNS IN",
        "assertion_owed": ("R3-3p must assert the DPO call signature BY INTROSPECTION and FAIL "
                           "LOUDLY if any kwarg pre-registered here is absent from the installed API"),
        "why_not_pinned_here": (
            "the DPO API has moved MATERIALLY across TRL majors — beta, the loss type, the "
            "reference-model handling and the max_length / max_prompt_length kwargs have each "
            "changed home at least once. A hand-written call from memory is a KNOWN failure mode "
            "and it would surface INSIDE an unrecoverable GPU session. The FIELD is carried here; "
            "the value is not guessed offline."),
        "pinned_from_memory": False},
}

ARM = {
    "definition": ("D71 — the P1-P4 arm is the PREFERENCE-TRAINED model's FROZEN GREEDY DECODE over "
                   "LEG_A_SPLITS. It cannot exist before R3-3l trains"),
    "decode": {"do_sample": False, "max_new_tokens": 1024, "k": 1},
    "rows_expected": 197,
    "graded_by": ("eval.harness.grade_problem over rtlforge.verifier.core.evaluate — the ROW-LEVEL "
                  "frozen path named by D80"),
    "grade_artifact": "sft/runs/r3_baseline/grade_arm_pref_4bit.json",
    "grade_artifact_note": ("BESIDE grade_base_4bit.json. grade_arm_4bit.json is TAKEN by R3-2u's "
                            "base re-execution, which D71 reclassified a pipeline positive control; "
                            "the preference-trained arm may not land on those bytes"),
}

SECONDARY_DESCRIPTIVE = {
    "status": "NON-CONFIRMATORY (D102)",
    "what": "the per-family breakdown of BOTH arms",
    "computed": "for BOTH arms or for NEITHER",
    "family_rule": ("R3-3n's DERIVED rule, imported from scripts/r3_seq_reachability.py and not "
                    "re-spelled: cnt->counters, edge, fsm, sh->shift, else non-sequential"),
    "declared_limitation": (
        "Training sees TWO of FOUR sequential families. The 64 admitted templated_seq pairs are the "
        "alphabetically-first slice of 176 (counters 29/29 and edge 35/36 kept; fsm 0/86 and shift "
        "0/25 dropped entirely), and D102 established by arithmetic that no number of further pool "
        "sessions can complete either missing family (A(n_hard)=139 < B_fsm=151 and < B_shift=176). "
        "NO EXTERNAL-VALIDITY OR MECHANISM CLAIM MAY BE MADE ACROSS fsm OR shift."),
}

VOID_CONDITIONS = [
    "row count != 197",
    "load-config parity mismatch read from the PREDS rows (D65)",
    "engagement below the imported floor",
    "non-finite loss",
    "any training example whose problem id is in LEG_A_SPLITS",
]
VOID_RULE = ("ANY ONE of these VOIDS the run. NONE is repairable in place: a voided run is preserved "
             "as a record and re-run under this SAME contract, never patched into an arm.")

FORBIDDEN = [
    "re-keying the sort",
    "relaxing TEMPLATED_SEQ_CAP (D87)",
    "re-applying the yield gate to an existing pair set",
    "editing the 84-pair artifact or its REJECT (D91)",
    "re-measuring base@4bit",
    "amending any P1-P4 threshold",
]


# --- world(): every value that already exists, READ from its existing source ---

def world(segments=SEGMENTS) -> dict:
    """The derived block. Nothing here is typed twice: the paths come off r3_build_pairs' one map,
    the ids off r3_cand_overlap, the load config off sft.r3_config, the engagement floor off the
    FROZEN ingest module, the family rule off r3_seq_reachability, the thresholds out of
    r3_verdict.py by ast, and the referent by SHA without ever being opened."""
    out = R.pairs_for(segments)
    pairs = _read_jsonl(out["pairs"])
    problem_ids = sorted({p["problem_id"] for p in pairs})
    sources = collections.Counter(p["source"] for p in pairs)

    yld = json.loads(out["yield"].read_text(encoding="utf-8"))
    if yld.get("admitted") is not True:
        raise SystemExit(
            f"{out['yield'].name} does not record admitted=true. The pair set is not an admissible "
            "training input and no contract may be written over it. Nothing written.")

    eval_ids = OV.eval_ids()
    intersection = sorted(set(problem_ids) & set(eval_ids))
    if intersection:
        raise SystemExit(
            f"HARD FAIL — {len(intersection)} training problem id(s) are in LEG_A_SPLITS: "
            f"{intersection[:5]}. Preference training would train on eval rows and every P1-P4 "
            "number downstream would be contaminated. There is NO warning path. Nothing written.")

    if _sha_text(GRADE_BASE) != GRADE_BASE_SHA256:
        raise SystemExit(
            f"the referent {GRADE_BASE.name} moved off {GRADE_BASE_SHA256[:12]}.. — it is EXACT & "
            "FINAL and is asserted by sha, never opened and never re-measured. Nothing written.")

    tokens = RE.seq_tokens(_read_jsonl(POOL))

    def _families(ids):
        c = collections.Counter(RE.family_of(i, tokens) for i in ids)
        # R3-3n's non-sequential bucket is spelled with the pool's `source` word; a FAMILY table
        # spells it as a family. One rename, recorded, so the two vocabularies cannot be confused.
        return {("non_sequential" if k == RE.NON_SEQ_FAMILY else k): v for k, v in sorted(c.items())}

    leg_a_families = _families(eval_ids)
    if sum(leg_a_families.values()) != len(eval_ids):
        raise SystemExit("the family rule is not total over the LEG_A ids. Nothing written.")

    return {
        "inputs": {
            "pairs": {
                "path": _rel(out["pairs"]),
                "sha256": _sha_bin(out["pairs"]),
                "resolved_through": ("r3_build_pairs.pairs_for over r3_cand_merge.CandShardPaths — "
                                     "the ONE map, the same path r3_build_pairs itself uses"),
                "segments": [str(s) for s in sorted(dict.fromkeys(segments), key=str)],
                "n_pairs": len(pairs),
                "n_problems": len(problem_ids),
                "source_counts": {"original": sources["original"],
                                  "templated_seq": sources["templated_seq"]},
            },
            "yield_result": {
                "path": _rel(out["yield"]),
                "sha256": _sha_bin(out["yield"]),
                "admitted": True,
                "handling": ("READ and ASSERTED, NOT re-applied — re-applying the gate to an "
                             "existing pair set is forbidden (D86/D87)"),
                "n_pairs_is_an_input": ("the pair count is an INPUT to preference training. It is "
                                        "NOT an R3 number, NOT an accuracy, and is never placed "
                                        "beside base@4bit"),
            },
        },
        "disjointness": {
            "rule": "HARD FAIL, no warning path — this is what makes P1-P4 mean anything",
            "training_problem_ids_n": len(problem_ids),
            "leg_a_ids_n": len(eval_ids),
            "intersection_n": len(intersection),
            "ids_read_through": ("r3_cand_overlap.eval_ids (the 197 referent preds rows), "
                                 "not re-spelled"),
        },
        "load_config": {
            "source": ("sft.r3_config.R3_ARM_LOAD_CONFIG — the SINGLE source (D56), IMPORTED and "
                       "serialised, never re-typed"),
            "applies_to": "TRAINING and ARM-EVAL alike",
            "config": dict(R3_ARM_LOAD_CONFIG),
            "void_rule": "a training run under ANY other load config is VOID by this contract",
            "why": "the confound that already cost this project a re-baseline once (D38/D39/D56)",
        },
        "arm_eval": {
            "splits": [list(s) for s in LEG_A_SPLITS],
            "prompt_construction": locate_prompt_path(),
        },
        "engagement": {
            "when": "BEFORE any verdict (D72)",
            "imported_from": ("scripts/r3_cand_ingest.py (the FROZEN ingest) -> sft.kaggle.cand_rows; "
                              "the definition is IMPORTED, not re-spelled"),
            "min_distinct": ING.CR.ENGAGE_MIN_DISTINCT,
            "min_frac": ING.CR.ENGAGE_MIN_FRAC,
        },
        "verdict": {
            "module": _rel(VERDICT_MODULE),
            "module_text_sha256": _sha_text(VERDICT_MODULE),
            "thresholds_read_by": "ast, NO FALLBACK",
            "thresholds": read_verdict_thresholds(),
            "referent": {
                "artifact": _rel(GRADE_BASE),
                "sha256": GRADE_BASE_SHA256,
                "counts": dict(REFERENT_COUNTS),
                "status": "EXACT & FINAL — asserted BY SHA, never opened, never re-measured",
            },
        },
        "families": {
            "leg_a": leg_a_families,
            "leg_a_total": sum(leg_a_families.values()),
            "training_problems": _families(problem_ids),
        },
        "arm_exists": ARM_GRADE.exists(),
    }


def build_contract(segments=SEGMENTS) -> dict:
    """DECLARED spliced with world(). Nothing in `derived` is hand-copied; nothing in the declared
    blocks exists anywhere else yet, which is exactly why it is written down now."""
    return {
        "unit": "R3-3o",
        "decision": "D103",
        "what": ("the PRE-REGISTERED contract for the R3-3l preference-training run and the P1-P4 "
                 "arm it produces, frozen BEFORE any training kernel, any weight movement and any "
                 "arm artifact exists"),
        "recipe_is_not_a_tuning_surface": (
            "one recipe, one fixed epoch count, no early stopping, no checkpoint selection. If "
            "P1-P4 does not clear under this recipe, THAT IS THE FINDING; any changed recipe is a "
            "NEW pre-registration and a SEPARATE, DISCLOSED contrast, and may never be swapped in "
            "as though it had been the plan"),
        "training": TRAINING,
        "arm": ARM,
        "secondary_descriptive": SECONDARY_DESCRIPTIVE,
        "void_conditions": {"rule": VOID_RULE, "any_one_voids_the_run": list(VOID_CONDITIONS)},
        "forbidden": list(FORBIDDEN),
        "derived": world(segments),
    }


# --- the preflight: re-derive against the world, then write -------------------

def verify(contract: dict, segments=SEGMENTS) -> dict:
    """Re-derive EVERYTHING and compare. The contract's own literals are evidence, not authority."""
    now = world(segments)
    if contract["derived"] != now:
        diff = sorted(k for k in set(contract["derived"]) | set(now)
                      if contract["derived"].get(k) != now.get(k))
        raise SystemExit(
            f"CONTRACT DRIFT — re-derived block(s) {diff} no longer match the frozen contract. The "
            "contract is pinned by sha in sft/eval/r3_p1_protocol.FROZEN_SHAS; a mismatch means the "
            "WORLD moved under a frozen pre-registration. Do not reconcile by editing either side.")

    ast_thr = now["verdict"]["thresholds"]
    if ast_thr != PREREG_THRESHOLDS:
        raise SystemExit(
            f"THRESHOLD MISMATCH — {VERDICT_MODULE.name} declares {ast_thr}, pre-registered "
            f"{PREREG_THRESHOLDS}. A P1-P4 threshold moved. STOP: this is NOT reconciled by editing "
            "either side.")
    return now


def _eol_enumeration() -> list[str]:
    """The {.jsonl,.txt} files under the segment dirs — D97's enumeration. This unit writes ONLY
    .json, so this list must be identical before and after the write."""
    out = []
    for d in SEGMENT_DIRS:
        out += [_rel(p) for p in sorted((ROOT / d).rglob("*"))
                if p.is_file() and p.suffix != ".json"]
    bad = sorted({Path(p).suffix for p in out} - EOL_SUFFIXES)
    if bad:
        raise SystemExit(f"the segment dirs hold non-.json artifacts with suffix(es) {bad}, outside "
                         f"{sorted(EOL_SUFFIXES)} — the D97 enumeration moved. Nothing written.")
    return out


def _check_attr(path: Path) -> dict:
    """`git check-attr text eol --` on the DESTINATION, before writing to it. Recorded, not
    repaired: every artifact this unit writes is .json, and adding an eol glob for a .json path is
    out of scope by the unit spec."""
    rel = path.resolve().relative_to(ROOT).as_posix()
    try:
        res = subprocess.run(["git", "check-attr", "text", "eol", "--", rel],
                             cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"could not read git attributes for {rel}: {e}")
    attrs = {}
    for line in res.stdout.splitlines():
        _path, _sep, rest = line.partition(": ")
        name, _sep2, value = rest.partition(": ")
        attrs[name] = value
    return attrs


def run(segments=SEGMENTS) -> Path:
    require_d103()
    if not CONTRACT.exists():
        raise SystemExit(f"REFUSING — {_rel(CONTRACT)} does not exist. The contract is written and "
                         "frozen BEFORE it has a consumer; run --emit-contract first.")
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    now = verify(contract, segments)

    if ARM_GRADE.exists():
        raise SystemExit(
            f"REFUSING — {_rel(ARM_GRADE)} already exists. This unit pre-registers an arm that does "
            "not exist yet; with the artifact on disk it would be post-hoc. Nothing written.")

    out = PREFLIGHT_DIR / f"preflight.{_tag(segments)}.json"
    before = _eol_enumeration()
    attrs = _check_attr(out)

    report = {
        "unit": "R3-3o",
        "decision": "D103",
        "contract": {"path": _rel(CONTRACT), "text_sha256": _sha_text(CONTRACT)},
        "re_derived": now,
        "arm_exists": False,
        "arm_grade_path_when_it_exists": ARM["grade_artifact"],
        "destination_git_attrs": attrs,
        "d97_eol_enumeration": {
            "n": len(before), "suffixes": sorted(EOL_SUFFIXES), "files": before,
            "note": ("this unit writes ONLY .json; the enumeration is asserted UNCHANGED across the "
                     "write and no eol glob was added for a .json path")},
        "nothing_trained": True,
        "nothing_staged": True,
    }

    blob = _blob(report)
    PREFLIGHT_DIR.mkdir(parents=True, exist_ok=True)
    changed = not (out.exists() and out.read_bytes() == blob)
    if changed:
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(blob)
        os.replace(tmp, out)

    after = _eol_enumeration()
    if after != before:
        raise SystemExit(f"the D97 {{.jsonl,.txt}} enumeration MOVED across this unit's write: "
                         f"{sorted(set(after) ^ set(before))}. Every artifact here is .json.")

    d, pr = now["disjointness"], now["inputs"]["pairs"]
    print(f"{_rel(out)} {'wrote' if changed else 'NO-OP (byte-identical)'}  "
          f"sha256={hashlib.sha256(blob).hexdigest()[:12]}..")
    print(f"  contract {_rel(CONTRACT)} text sha256={_sha_text(CONTRACT)[:12]}.. re-derived OK")
    print(f"  pairs {pr['n_pairs']} over {pr['n_problems']} problems (original "
          f"{pr['source_counts']['original']} / templated_seq {pr['source_counts']['templated_seq']}), "
          "admitted=true READ not re-applied")
    print(f"  disjointness: {d['training_problem_ids_n']} training ids INTERSECT "
          f"{d['leg_a_ids_n']} LEG_A ids = {d['intersection_n']}")
    print(f"  LEG_A families {now['families']['leg_a']}")
    print(f"  training families {now['families']['training_problems']}")
    print(f"  thresholds (ast, no fallback) {now['verdict']['thresholds']}  arm_exists=false")
    print(f"  dest git attrs {attrs} | D97 enumeration {len(before)} files, UNCHANGED")
    return out


def emit_contract(segments=SEGMENTS) -> Path:
    require_d103()
    blob = _blob(build_contract(segments))
    changed = not (CONTRACT.exists() and CONTRACT.read_bytes() == blob)
    if changed:
        CONTRACT.parent.mkdir(parents=True, exist_ok=True)
        CONTRACT.write_bytes(blob)
    print(f"{_rel(CONTRACT)} {'wrote' if changed else 'NO-OP (byte-identical)'}  "
          f"text sha256={_sha_text(CONTRACT)}")
    return CONTRACT


# --- STEP E: the SYNTHETIC smoke of the aggregate stop rule (D104) -------------

PROTECTED_SHAS = frozenset({
    GRADE_BASE_SHA256,
    "6fb32f3720e60274758f24b352f0000c5e1b2820f2e344c18fe5311e5e13294c",   # the union pair set
    "575ad17f0e39255b6035f936e83992a924fade261b260097300b77b83a3879d9",   # pairs.jsonl (D91)
    "ce9056b75f0891d06011e5015854f0c3f82ae04772fa54ae0ecb4043c250504e",   # its REJECT (D91)
    "94017e96980eab5b20627167bc5b014b57093970c01d98eaae98229f6e43cf1d",   # selection.json
    "48fac24096a9ada48b4aa98dc2639b04b53687ce57ff5794c6b0f31804ca65d7",   # verdicts.jsonl
})
RUNS_DIR = ROOT / "sft/runs"


def refuse_real_artifact(path) -> None:
    """The smoke may touch NOTHING real. Two independent refusals — by LOCATION and by BYTES —
    because either alone is one typo away from feeding the stop rule a genuine artifact and minting
    an accidental verdict out of a module D80 says stays UNRUN."""
    p = Path(path).resolve()
    try:
        p.relative_to(RUNS_DIR)
    except ValueError:
        pass
    else:
        raise SystemExit(
            f"SMOKE REFUSED — {p} resolves inside {_rel(RUNS_DIR)}. This is a SYNTHETIC smoke of an "
            "UNRUN module (D104), not a verdict. Nothing was computed.")
    if p.exists() and (_sha_bin(p) in PROTECTED_SHAS or _sha_text(p) in PROTECTED_SHAS):
        raise SystemExit(
            f"SMOKE REFUSED — {p} matches a PROTECTED sha. Feeding a real artifact to the aggregate "
            "stop rule would mint a verdict this unit has no right to produce. Nothing was computed.")


def _synthetic_grade(npass: int, n: int, *, held: int, probe: int | None, tag: str) -> dict:
    """A grade_r2f-shaped artifact with FABRICATED ids. The ids are `smoke_*` on purpose: a row id
    from the real splits could not be mistaken for one, but it also could not be defended."""
    def split(name, k, total):
        return {"problems": [{"id": f"smoke_{tag}_{name}_{i}",
                              "functional_pass": i < k, "abstained": False}
                             for i in range(total)]}
    out = {"splits": {"public": split("public", npass, n), "held": split("held", held, 12)},
           "load_config": dict(R3_ARM_LOAD_CONFIG)}
    if probe is not None:
        out["splits"]["probe"] = split("probe", probe, 30)
    return out


def smoke() -> dict:
    """Execute sft/eval/r3_verdict.py ONCE, on synthetic input, purely to prove it IMPORTS, accepts
    two artifacts and produces a decision object. NOT a verdict (D104)."""
    require_d103()
    from sft.eval import r3_verdict as V
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        base_p, arm_p, out_p = d / "smoke_base.json", d / "smoke_arm.json", d / "smoke_out.json"
        for p in (base_p, arm_p, out_p):
            refuse_real_artifact(p)
        # Public ids must PAIR across the two artifacts (the stop rule joins on id), so both carry
        # the same n and the same tag; only the pass pattern differs.
        base_p.write_text(json.dumps(_synthetic_grade(4, 20, held=6, probe=None, tag="x")),
                          encoding="utf-8")
        arm_p.write_text(json.dumps(_synthetic_grade(14, 20, held=6, probe=12, tag="x")),
                         encoding="utf-8")
        for p in (base_p, arm_p):
            refuse_real_artifact(p)
        rc = V.main(["--baseline", str(base_p), "--r3", str(arm_p), "--out", str(out_p)])
        res = json.loads(out_p.read_text(encoding="utf-8"))
    return {"returncode": rc, "keys": sorted(res),
            "has_decision": "pass" in res and "decision_rule" in res,
            "P1": res["P1_public_beats_baseline_significantly"]["ok"],
            "P2": res["P2_non_target_regression"]["ok"],
            "P3": res["P3_heldout_regression_guard"]["ok"],
            "P4_flag": res["P4_memorization_diagnostic"]["flag"],
            "note": ("SYNTHETIC SMOKE — NOT A VERDICT (D104). The module remains UNRUN against real "
                     "artifacts and D80 stands.")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3-3o preference-training pre-registration (D103)")
    ap.add_argument("--segment", action="append", default=None,
                    help="repeatable; `None` spells segment 1's sentinel (r3_build_pairs' own repr)")
    ap.add_argument("--emit-contract", action="store_true",
                    help=f"build {CONTRACT.name} from DECLARED + world()")
    ap.add_argument("--smoke", action="store_true",
                    help="synthetic smoke of the aggregate stop rule (D104) — NOT a verdict")
    args = ap.parse_args(argv)
    segments = [R.segment_key(s) for s in args.segment] if args.segment else SEGMENTS
    if args.smoke:
        rep = smoke()
        print("SMOKE OK — sft/eval/r3_verdict.py imports, accepts two artifacts and returns a "
              f"decision object (rc={rep['returncode']}, keys={len(rep['keys'])})")
        print(f"  P1={rep['P1']} P2={rep['P2']} P3={rep['P3']} P4_flag={rep['P4_flag']}")
        print(f"  {rep['note']}")
        return 0
    if args.emit_contract:
        emit_contract(segments)
        return 0
    run(segments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
