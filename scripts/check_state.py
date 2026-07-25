#!/usr/bin/env python3
"""Fail (exit 1) if docs/STATE.md is internally inconsistent. Exit 0 if OK."""
import re, sys
from pathlib import Path

STATE = Path(__file__).resolve().parent.parent / "docs" / "STATE.md"
ALLOWED = {"DONE", "IN_PROGRESS", "NEXT", "pending"}
ACTIVE  = {"IN_PROGRESS", "NEXT"}
STOP    = {"the", "a", "an", "of", "and", "for", "to", "in", "on"}

def fail(m): print(f"STATE CHECK FAILED: {m}"); sys.exit(1)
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
    print(f"STATE OK  |  phase='{phase}'  active='{a}'"); sys.exit(0)

if __name__ == "__main__": main()
