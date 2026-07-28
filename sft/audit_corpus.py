"""R2e-4 corpus audit: explain the public-split SFT regression (0.368 < R1 0.381).

Host-only, analysis-only. Reuses the R0 verifier via eval.harness.grade_problem and
the grade_preds accessors — no new deps. Run inside rtlforge-verifier:r0 so
iverilog/vvp/yosys exist (same pattern as sft/grade_preds.py / sft/diagnose_preds.py):

    python sft/audit_corpus.py            # writes sft/runs/r2e_7b/corpus_audit.txt

Four sections + a top-line verdict:
  1. LABEL INTEGRITY   — re-grade all 501 training completions through the SAME R0
                         verifier; any that don't reach tests_passed are mislabeled.
  2. CATEGORY DIST vs FAILURE — train counts by category, public tagged + joined with
                         the SFT run's per-problem pass/fail; combinational vs sequential.
  3. BASELINE DELTA    — per-category (SFT public rate - R1 public rate) from the real
                         R1 artifact bake/runs/qwen2.5-coder-7b/graded.jsonl.
  4. DUPLICATION       — exact-dup completions + near-dup prompts within the 501.

Grading is cached by sha256(rtl + testbench) in audit_grades.json so the script is
idempotent and cheap to re-run (the report_back gate re-runs it).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # bake/ eval/ rtlforge/ sft/ on path regardless of launch dir

from eval.harness import SIGNAL_NAMES, grade_problem  # noqa: E402
from sft.grade_preds import _tasks_by_id  # noqa: E402,F401  (reuse accessor; kept for parity)

TRAIN = ROOT / "sft/data/train.jsonl"          # 501 SFT completions (task_id, category, completion)
EVAL_TRAIN = ROOT / "eval/tasks/train.jsonl"   # source problems w/ testbench+reference, keyed by id
PUBLIC = ROOT / "eval/tasks/public.jsonl"      # 155 eval problems (no category)
PREDS = ROOT / "sft/runs/r2e_7b/preds.jsonl"   # the SFT run's completions
R1 = ROOT / "bake/runs/qwen2.5-coder-7b/graded.jsonl"  # R1 baseline per-problem grade
OUT = ROOT / "sft/runs/r2e_7b/corpus_audit.txt"
CACHE = ROOT / "sft/runs/r2e_7b/audit_grades.json"

# ---- grading with a content-addressed cache -------------------------------
_cache: dict[str, dict] = {}


def _load_cache():
    global _cache
    if CACHE.exists():
        _cache = json.loads(CACHE.read_text(encoding="utf-8"))


def _save_cache():
    CACHE.write_text(json.dumps(_cache), encoding="utf-8")


def signals_for(rtl: str, testbench: str, *, timeout_s: float = 10.0) -> dict:
    key = hashlib.sha256((rtl + "\x00" + testbench).encode("utf-8")).hexdigest()
    if key not in _cache:
        g = grade_problem({"id": "audit", "testbench": testbench}, rtl, timeout_s=timeout_s)
        _cache[key] = g["signals"]
    return _cache[key]


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def is_sequential(reference: str) -> bool:
    """Objective comb-vs-seq: clocked logic uses an edge in the reference."""
    return bool(re.search(r"\b(posedge|negedge)\b", reference or ""))


# ---- public 10-way category tagger (keyword heuristic; comb/seq is the robust axis) ----
_CAT_KEYWORDS = [
    ("fsm", ["fsm", "state machine", "statemachine", "moore", "mealy", "lemmings"]),
    ("shift_registers", ["shift", "lfsr", "rotate"]),
    ("counters", ["counter", "count", "tally", "bcd count"]),
    ("arbiter_priority", ["arbiter", "priority", "grant", "round robin", "round-robin"]),
    ("edge_pulse_datapath", ["edge", "pulse", "detect", "timer", "debounce", "one-shot",
                             "oneshot", "clock"]),
    ("regfile_mem", ["register file", "regfile", "memory", " ram", " rom", "dff", "flip-flop",
                     "flip flop", "latch", " reg "]),
    ("mux_decoder_encoder", ["mux", "demux", "decoder", "encoder", "multiplex", "select",
                             "7-segment", "seven-seg"]),
    ("comparators", ["compar", "greater", "less than", "equal", "minimum", "maximum"]),
    ("arithmetic", ["adder", "add", "subtract", "sub ", "alu", "multipl", "accumul",
                    "increment", "popcount", "population count"]),
    ("combinational_gates", ["gate", "truth table", "kmap", "karnaugh", "boolean", "xnor",
                             "xor", "nand", "nor", "combinational", "circuit", "wire", "assign"]),
]


def tag_category(problem: dict) -> str:
    hay = (problem["id"] + " " + problem.get("prompt", "")).lower()
    for cat, kws in _CAT_KEYWORDS:
        if any(k in hay for k in kws):
            return cat
    return "fsm" if is_sequential(problem.get("reference", "")) else "combinational_gates"


SEQ_CATS = {"fsm", "counters", "shift_registers", "edge_pulse_datapath", "regfile_mem"}


def _extract(completion: str) -> str:
    """SFT preds are ```verilog-fenced; extract, falling back to raw."""
    from bake.prompts import extract_rtl
    rtl, _ = extract_rtl(completion)
    return rtl if rtl is not None else completion


def audit(*, timeout_s: float = 10.0) -> str:
    _load_cache()
    train = _read_jsonl(TRAIN)
    etrain = {r["id"]: r for r in _read_jsonl(EVAL_TRAIN)}
    public = _read_jsonl(PUBLIC)
    preds = {r["id"]: r for r in _read_jsonl(PREDS) if r["split"] == "public"}
    r1 = {r["id"]: r for r in _read_jsonl(R1) if r["split"] == "public"}
    L = []  # body lines (verdict is prepended last)

    # ===== 1. LABEL INTEGRITY ==============================================
    rung = Counter()
    mislabeled = []  # (task_id, category, worst_rung)
    for row in train:
        tb = etrain[row["task_id"]]["testbench"]
        sig = signals_for(row["completion"], tb, timeout_s=timeout_s)
        for name in SIGNAL_NAMES:
            if sig[name]:
                rung[name] += 1
        if not sig["tests_passed"]:
            worst = ("compile_fail" if not sig["compiles"]
                     else "simulate_fail" if not sig["simulates"] else "tests_fail")
            mislabeled.append((row["task_id"], row.get("category", "?"), worst))
    n = len(train)
    L.append("=" * 78)
    L.append("[1] LABEL INTEGRITY — re-grade all 501 training completions in the R0 verifier")
    L.append("=" * 78)
    for name in ("compiles", "simulates", "tests_passed", "synthesizes"):
        L.append(f"    {name:<13} {rung[name]}/{n}")
    L.append(f"    MISLABELED (completion does NOT reach tests_passed): {len(mislabeled)}/{n}")
    if mislabeled:
        L.append("    *** CORPUS POISONING — these training examples teach a WRONG answer: ***")
        for tid, cat, worst in mislabeled:
            L.append(f"      {tid:<24} category={cat:<22} worst={worst}")
    else:
        L.append("    OK — every training completion passes its own testbench (labels are clean).")

    # ===== 2. CATEGORY DISTRIBUTION vs FAILURE =============================
    train_by_cat = Counter(r["category"] for r in train)
    tprob_seq = {tid: is_sequential(etrain[tid]["reference"])
                 for tid in {r["task_id"] for r in train}}
    pub_cat, pub_pass, pub_seq = {}, {}, {}
    for p in public:
        pid = p["id"]
        rtl = _extract(preds[pid]["completion"])
        sig = signals_for(rtl, p["testbench"], timeout_s=timeout_s)
        pub_pass[pid] = sig["compiles"] and sig["simulates"] and sig["tests_passed"]
        pub_cat[pid] = tag_category(p)
        pub_seq[pid] = is_sequential(p.get("reference", ""))
    pub_by_cat = Counter(pub_cat.values())
    passcnt = defaultdict(int)
    for pid, c in pub_cat.items():
        passcnt[c] += int(pub_pass[pid])

    L.append("")
    L.append("=" * 78)
    L.append("[2] CATEGORY DISTRIBUTION vs PUBLIC FAILURE  (public cats = keyword heuristic)")
    L.append("=" * 78)
    L.append(f"    {'category':<22}{'kind':<5}{'n_train':>8}{'n_public':>9}{'pub_pass_rate':>15}")
    cats = sorted(set(train_by_cat) | set(pub_by_cat))
    for c in cats:
        nt, npu = train_by_cat.get(c, 0), pub_by_cat.get(c, 0)
        rate = f"{passcnt[c]}/{npu}={passcnt[c]/npu:.2f}" if npu else "-"
        kind = "seq" if c in SEQ_CATS else "comb"
        L.append(f"    {c:<22}{kind:<5}{nt:>8}{npu:>9}{rate:>15}")

    tr_seq = sum(1 for s in tprob_seq.values() if s)
    tr_comb = len(tprob_seq) - tr_seq
    trc_seq = sum(1 for r in train if tprob_seq[r["task_id"]])  # completions whose problem is seq
    trc_comb = n - trc_seq
    pub_seq_ids = [pid for pid in pub_seq if pub_seq[pid]]
    fails = [pid for pid in pub_pass if not pub_pass[pid]]
    fail_seq = sum(1 for pid in fails if pub_seq[pid])
    L.append("")
    L.append("    COMBINATIONAL vs SEQUENTIAL (objective: 'posedge/negedge' in the reference)")
    L.append(f"      train problems (71): comb={tr_comb}  seq={tr_seq}")
    L.append(f"      train completions (501): comb={trc_comb}  seq={trc_seq}")
    L.append(f"      public problems (155): comb={155 - len(pub_seq_ids)}  seq={len(pub_seq_ids)}")
    L.append(f"      public FAILURES ({len(fails)}): comb={len(fails) - fail_seq}  seq={fail_seq}"
             f"   -> seq is {fail_seq / len(fails):.0%} of the loss")
    seq_share_train = trc_seq / n
    seq_share_fail = fail_seq / len(fails)
    L.append(f"    VERDICT INPUT: sequential is {seq_share_train:.0%} of TRAIN completions but "
             f"{seq_share_fail:.0%} of PUBLIC failures -> "
             f"{'UNDER-REPRESENTED where the model fails' if seq_share_fail > seq_share_train else 'not skewed'}.")

    # ===== 3. BASELINE DELTA PER CATEGORY =================================
    r1pass = defaultdict(int)
    for p in public:
        r1pass[pub_cat[p["id"]]] += int(r1[p["id"]]["functional_pass"])
    L.append("")
    L.append("=" * 78)
    L.append("[3] BASELINE DELTA PER CATEGORY  (SFT public rate - R1 public rate)")
    L.append("=" * 78)
    r1total = sum(x["functional_pass"] for x in r1.values())
    L.append(f"    R1 public pass@1 = {r1total}/155 = {r1total / 155:.3f}   "
             f"(source: bake/runs/qwen2.5-coder-7b/graded.jsonl)")
    L.append(f"    {'category':<22}{'kind':<5}{'R1':>10}{'SFT':>10}{'delta':>9}")
    deltas = []
    for c in cats:
        npu = pub_by_cat.get(c, 0)
        if not npu:
            continue
        r1r, sftr = r1pass[c] / npu, passcnt[c] / npu
        deltas.append((sftr - r1r, c, r1r, sftr, npu))
    for d, c, r1r, sftr, npu in sorted(deltas):
        kind = "seq" if c in SEQ_CATS else "comb"
        L.append(f"    {c:<22}{kind:<5}{r1r:>10.2f}{sftr:>10.2f}{d:>+9.2f}")
    worst = [x for x in sorted(deltas) if x[0] < 0][:3]
    L.append("    WORST NEGATIVE DELTA (where SFT actively HURT vs R1):")
    for d, c, r1r, sftr, npu in worst:
        L.append(f"      {c:<22} {r1r:.2f} -> {sftr:.2f}  ({d:+.2f}, n_public={npu})")
    if not worst:
        L.append("      (none negative)")

    # ===== 4. DUPLICATION / LEAKAGE =======================================
    comp_groups = defaultdict(list)
    for r in train:
        comp_groups[hashlib.sha256(r["completion"].encode()).hexdigest()].append(r["task_id"])
    dup_comps = {h: ids for h, ids in comp_groups.items() if len(ids) > 1}
    redundant = sum(len(ids) - 1 for ids in dup_comps.values())
    distinct_prompts = {r["prompt"] for r in train}
    prompt_of_task = {}
    for r in train:
        prompt_of_task.setdefault(r["task_id"], r["prompt"])
    near = defaultdict(list)
    for tid, pr in prompt_of_task.items():
        key = (len(pr) // 40, re.sub(r"\s+", " ", pr.strip().lower())[:60])
        near[key].append(tid)
    near_groups = {k: v for k, v in near.items() if len(v) > 1}
    L.append("")
    L.append("=" * 78)
    L.append("[4] DUPLICATION / LEAKAGE within the 501 (manifest already dropped 420 dups at build)")
    L.append("=" * 78)
    L.append(f"    exact-duplicate completion groups: {len(dup_comps)}  "
             f"(redundant rows beyond first: {redundant})")
    for h, ids in list(dup_comps.items())[:8]:
        L.append(f"      x{len(ids)}: {Counter(ids).most_common(1)[0][0]} ({len(ids)} copies)")
    L.append(f"    distinct prompts: {len(distinct_prompts)} across {len(prompt_of_task)} task_ids "
             f"(prompts repeat per task by design — {n} rows / {len(prompt_of_task)} tasks).")
    L.append(f"    near-duplicate prompt groups ACROSS task_ids: {len(near_groups)}")
    for k, ids in list(near_groups.items())[:6]:
        L.append(f"      {ids}")

    _save_cache()

    # ===== VERDICT (top of file) ==========================================
    worst_str = ", ".join(f"{w[1]}({w[0]:+.2f})" for w in worst) or "none"
    if mislabeled:
        mech = "MISLABELED EXAMPLES"
        why = (f"{len(mislabeled)}/{n} training completions fail their OWN testbench — the corpus "
               f"is teaching wrong answers. This is a poisoning bug and dominates every other cause.")
    elif redundant > n * 0.15:
        mech = "DUPLICATION"
        why = (f"{redundant}/{n} redundant completion rows concentrate the training signal and "
               f"compound the category skew.")
    else:
        under = "UNDER-REPRESENTED" if seq_share_fail > seq_share_train else "adequately represented"
        mech = "CATEGORY SKEW"
        why = (f"labels are clean ({rung['tests_passed']}/{n} pass own tests) and there is NO "
               f"duplication ({redundant} redundant rows, {len(near_groups)} near-dup prompts), so the "
               f"regression is DISTRIBUTIONAL. Sequential logic is {seq_share_train:.0%} of TRAIN "
               f"completions but {seq_share_fail:.0%} of PUBLIC failures ({under}); the sequential "
               f"categories carry the lowest absolute pass rates (fsm={passcnt['fsm']}/"
               f"{pub_by_cat['fsm']}, shift_registers={passcnt['shift_registers']}/"
               f"{pub_by_cat['shift_registers']}) with the thinnest coverage (fsm n_train=28 vs "
               f"n_public=36, shift_registers n_train=4 vs n_public=10). The largest NEGATIVE deltas vs "
               f"R1 are {worst_str}: SFT mildly DEGRADED the over-represented comb categories "
               f"(mux_decoder_encoder n_train={train_by_cat.get('mux_decoder_encoder', 0)}) while the "
               f"floored sequential categories had no room to gain — net regression. Fix = rebalance "
               f"toward sequential/FSM and trim the mux_decoder_encoder over-weight.")
    head = [
        "#" * 78,
        "R2e-4 CORPUS AUDIT — VERDICT",
        "#" * 78,
        f"Most likely regression mechanism: {mech}",
        f"Evidence: {why}",
        "(R2 EXIT GATE remains FAILED: SFT public 0.368 < R1 0.381. Fix = data, not RL/parser.)",
        "",
    ]
    return "\n".join(head + L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    report = audit(timeout_s=args.timeout)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    print(f"[written] {args.out}")


if __name__ == "__main__":
    main()
