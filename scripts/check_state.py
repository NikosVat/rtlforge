#!/usr/bin/env python3
"""Fail (exit 1) if docs/STATE.md is internally inconsistent. Exit 0 if OK."""
import re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ is not a package
import session_hygiene  # noqa: E402

ROOT  = Path(__file__).resolve().parent.parent
STATE = ROOT / "docs" / "STATE.md"
RESULTS = ROOT / "docs" / "RESULTS.md"
ALLOWED = {"DONE", "IN_PROGRESS", "NEXT", "pending"}
ACTIVE  = {"IN_PROGRESS", "NEXT"}
STOP    = {"the", "a", "an", "of", "and", "for", "to", "in", "on"}
# A repo-relative path token: one or more 'dir/' segments then 'name.ext'.
PATH_RE = re.compile(r"(?:[\w.-]+/)+[\w.-]+\.\w+")

def fail(m): print(f"STATE CHECK FAILED: {m}"); sys.exit(1)

def missing_done_artifacts(t, root):
    """Every repo-relative path named on a line that declares something DONE must exist on
    disk. This is the guard whose ABSENCE let STATE print OK while r3_baseline_preds.jsonl
    (declared 'LEG A DONE') was never copied back — a green report for something that did not
    happen. Only DONE lines are checked; PENDING/NEXT paths are allowed to be absent."""
    missing = []
    for ln in t.splitlines():
        if "DONE" not in ln:
            continue
        for p in PATH_RE.findall(ln):
            if not (root / p).exists() and p not in missing:
                missing.append(p)
    return missing
def toks(s): return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in STOP}
def code(s):
    m = re.search(r"\b([rs]\d+)\b", s.lower()); return m.group(1) if m else None

def main():
    if not STATE.exists(): fail(f"{STATE} missing")
    t = STATE.read_text()
    if not re.search(r"(?m)^Updated:\s*\d{4}-\d{2}-\d{2}", t): fail("missing 'Updated: YYYY-MM-DD'")
    mp = re.search(r"(?m)^Phase:\s*(.+)$", t)
    if not mp: fail("missing 'Phase:' line")
    phase = mp.group(1).strip()
    gates = re.findall(r"(?m)^-\s*\[(\w+)\]\s*(.+)$", t)
    if not gates: fail("no '- [STATUS] Name' gate lines under ## Gates")
    for st, nm in gates:
        if st not in ALLOWED: fail(f"gate '{nm.strip()}' has bad status '{st}'")
    active = [nm.strip() for st, nm in gates if st in ACTIVE]
    if len(active) != 1: fail(f"need exactly ONE active gate, found {len(active)}: {active}")
    a = active[0]; pc, gc = code(phase), code(a)
    if pc and gc:
        if pc != gc: fail(f"Phase code '{pc}' != active gate code '{gc}'  (Phase='{phase}', gate='{a}')")
    else:
        if len(toks(phase) & toks(a)) < 2 and not (toks(a) <= toks(phase) or toks(phase) <= toks(a)):
            fail(f"Phase '{phase}' does not match active gate '{a}'")
    na = re.search(r"(?ms)^##\s*NEXT ACTION\s*\n(.+?)(?:\n##|\Z)", t)
    if not na or not na.group(1).strip(): fail("## NEXT ACTION empty/missing")
    gone = missing_done_artifacts(t, STATE.parent.parent)
    if gone: fail(f"DONE artifact(s) declared in STATE but missing from disk: {', '.join(gone)}")
    check_frozen()
    check_session(t)
    check_human_action(t)
    print(f"STATE OK  |  phase='{phase}'  active='{a}'"); sys.exit(0)

EXPECTED_P1_PINS = 6    # sft/eval/r3_p1_protocol.FROZEN_SHAS  — R3-3v added the retarget spec (D118)
EXPECTED_CAND_PINS = 11  # scripts/r3_cand_protocol.FROZEN_SHAS — unchanged since R3-3f/3h


def check_frozen():
    """FAIL if any pre-registration artifact drifted from the commit it was frozen at.

    6e412c6 edited scripts/r3_p1p4.py and tests/test_r3_p1p4.py — comment-only, but the freeze is a
    byte claim, and NOTHING noticed until R3-2u's precheck ran a manual sha compare (D67). Every
    unit already ends by running this script, so pinning it here is what makes the drift loud on the
    next unit rather than the next paper draft.

    TWO registries, checked independently so a failure names WHICH pre-registration moved:
      r3_p1_protocol.FROZEN_SHAS    the P1-P4 freeze (evaluator + its tests + the arm contract)
      r3_cand_protocol.FROZEN_SHAS  the R3-2v CANDIDATE freeze (contract, ingest, cand_rows, the
                                    sampled kernel, the sha-pinned selection)"""
    sys.path.insert(0, str(ROOT))
    from sft.eval import r3_p1_protocol as P  # stdlib-only, safe on the bare host interpreter
    # R3-3s: the COUNTS were only ever asserted in the test mirrors, so a pin silently DROPPED from a
    # registry left check_state.py green — drift is a sha comparison over the keys that ARE present,
    # and a key that is gone has no sha to compare. SIX (+contract 02 @R3-3s D109, +the kernel
    # retarget spec @R3-3v D118) / ELEVEN.
    if len(P.FROZEN_SHAS) != EXPECTED_P1_PINS:
        fail(f"P1-P4 registry holds {len(P.FROZEN_SHAS)} pins, expected {EXPECTED_P1_PINS} — a pin "
             "was added or dropped without updating this count and its literal test mirror.")
    moved = P.frozen_drift()
    if moved:
        now = P.frozen_shas()
        fail("FROZEN FILE DRIFTED — " + "; ".join(
            f"{n} pinned {P.FROZEN_SHAS[n][:12]}.. now {now[n][:12]}.." for n in moved)
            + ". Restore the frozen bytes (git checkout <freeze commit> -- <path>); do NOT re-pin "
              "the constant to make this pass.")
    import r3_cand_protocol as C  # stdlib-only; scripts/ was put on sys.path at module import
    if len(C.FROZEN_SHAS) != EXPECTED_CAND_PINS:
        fail(f"candidate registry holds {len(C.FROZEN_SHAS)} pins, expected {EXPECTED_CAND_PINS} — "
             "a pin was added or dropped without updating this count and its literal test mirror.")
    moved = C.frozen_drift()
    if moved:
        now = C.frozen_shas()
        fail("R3 CAND FREEZE DRIFTED — " + "; ".join(
            f"{n} pinned {C.FROZEN_SHAS[n][:12]}.. now "
            f"{(now[n][:12] + '..') if n in now else 'MISSING'}" for n in moved)
            + ". Restore the frozen bytes, or re-pin in the SAME commit with a DECISIONS line; do "
              "NOT re-pin the constant to make this pass.")

def check_session(t):
    """FAIL if the ## SESSION section is missing/malformed or its verdicts contradict what we can
    deterministically verify: the never-YES-above-NO invariant, and — when it claims 'new brain
    chat: YES' — that STATE is actually self-sufficient (NEXT ACTION set + this unit's numbers in
    RESULTS). Tree/HEAD/host/gate are timing-dependent (STATE is authored pre-commit) so they are
    NOT re-derived here; report_back computes those live at close-out."""
    parsed = session_hygiene.parse_session(t)
    if parsed is None:
        fail("## SESSION missing/malformed — need 'clear code chat: YES|NO' and 'new brain chat: YES|NO'")
    clear, brain = parsed
    if brain == "YES" and clear == "NO":
        fail("## SESSION invariant: 'new brain chat: YES' while 'clear code chat: NO'")
    if brain == "YES":
        rtext = RESULTS.read_text() if RESULTS.exists() else ""
        if not session_hygiene.next_action_nonempty(t):
            fail("## SESSION 'new brain chat: YES' but NEXT ACTION is empty")
        if not session_hygiene.results_entry_nonempty(rtext):
            fail("## SESSION 'new brain chat: YES' but the newest RESULTS.md entry is empty")
        if not session_hygiene.last_unit_matches(t, rtext):
            fail("## SESSION 'new brain chat: YES' but STATE 'Last unit' != newest RESULTS entry")

def check_human_action(t):
    """FAIL unless ## HUMAN ACTION is either the no-op form 'HUMAN ACTION: none' or a conforming
    operator guide: >= 2 numbered steps, EVERY step carrying a 'cmd:' and an 'expect:' line, a
    'DONE WHEN:' line, and section length <= 30 lines. ORCHESTRATOR.md requires the do-this-now
    guide; the screen's pip_freeze.txt was lost to a prose one-liner nobody could act from, so a
    decayed guide must fail loudly here rather than the next paper draft. stdlib (re) only — runs
    in the hermetic image. Messages name the violated rule and the offending step number."""
    sec = re.search(r"(?ms)^##\s*HUMAN ACTION\b.*?(?=^##\s|\Z)", t)
    noop = re.search(r"(?m)^(?:##\s*)?HUMAN ACTION:\s*none\s*$", t)
    if not sec and not noop:
        fail("## HUMAN ACTION section is absent — need 'HUMAN ACTION: none' or a conforming guide")
    body = sec.group(0) if sec else ""
    steps = re.findall(r"(?m)^\s*\d+\.", body)
    if noop:
        if steps:
            fail("## HUMAN ACTION says 'none' but also lists numbered steps — contradictory")
        return  # no-op form (a)
    lines = body.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) > 30:
        fail(f"## HUMAN ACTION guide is {len(lines)} lines — exceeds the 30-line cap")
    if len(steps) < 2:
        fail(f"## HUMAN ACTION guide has {len(steps)} numbered step(s) — need at least 2")
    idxs = [i for i, ln in enumerate(lines) if re.match(r"^\s*\d+\.", ln)]
    for j, start in enumerate(idxs):
        end = idxs[j + 1] if j + 1 < len(idxs) else len(lines)
        block = lines[start:end]
        num = re.match(r"^\s*(\d+)\.", lines[start]).group(1)
        if not any(re.match(r"^\s*cmd:", b) for b in block):
            fail(f"## HUMAN ACTION step {num} has no 'cmd:' line")
        if not any(re.match(r"^\s*expect:", b) for b in block):
            fail(f"## HUMAN ACTION step {num} has no 'expect:' line")
    if not re.search(r"(?m)^\s*DONE WHEN:", body):
        fail("## HUMAN ACTION guide has no 'DONE WHEN:' line")

if __name__ == "__main__": main()
