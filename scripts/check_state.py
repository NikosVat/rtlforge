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
    print(f"STATE OK  |  phase='{phase}'  active='{a}'"); sys.exit(0)

def check_frozen():
    """FAIL if any pre-registration artifact drifted from the commit it was frozen at.

    6e412c6 edited scripts/r3_p1p4.py and tests/test_r3_p1p4.py — comment-only, but the freeze is a
    byte claim, and NOTHING noticed until R3-2u's precheck ran a manual sha compare (D67). Every
    unit already ends by running this script, so pinning it here is what makes the drift loud on the
    next unit rather than the next paper draft. Single source: r3_p1_protocol.FROZEN_SHAS."""
    sys.path.insert(0, str(ROOT))
    from sft.eval import r3_p1_protocol as P  # stdlib-only, safe on the bare host interpreter
    moved = P.frozen_drift()
    if moved:
        now = P.frozen_shas()
        fail("FROZEN FILE DRIFTED — " + "; ".join(
            f"{n} pinned {P.FROZEN_SHAS[n][:12]}.. now {now[n][:12]}.." for n in moved)
            + ". Restore the frozen bytes (git checkout <freeze commit> -- <path>); do NOT re-pin "
              "the constant to make this pass.")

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

if __name__ == "__main__": main()
