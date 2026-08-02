#!/usr/bin/env python3
"""Session-hygiene verdicts: is it safe to CLEAR the code chat / open a fresh BRAIN chat?

Single source of truth for two questions the operator must never guess, shared by
report_back.py (prints them, computing the live inputs) and check_state.py (fails if
STATE.md's ## SESSION section contradicts what it can deterministically verify).

Pure stdlib, no I/O in compute() — callers supply the booleans. The file-derived helpers
(RESULTS/STATE parsing) are timing-independent so both scripts and tests agree.
"""
from __future__ import annotations

import re


# ----- clear-code-chat conditions, in report order (first failure names the reason) -----
def compute(*, state_ok: bool, host_green: bool, gate_green: bool, flags_none: bool,
            tree_clean: bool, head_is_unit: bool, next_action_nonempty: bool,
            results_entry_nonempty: bool, last_unit_matches: bool) -> dict:
    """Return {'clear': (YES|NO, reason), 'brain': (YES|NO, reason)}.

    clear code chat = YES iff every close-out check is green AND the unit is committed at HEAD.
    new brain chat  = YES iff clear is YES AND STATE.md is self-sufficient (NEXT ACTION set and
    this unit's numbers live in RESULTS, not only in chat). The never-YES-above-NO invariant is
    structural: brain can only be YES inside the branch where clear is YES."""
    clear_conds = [
        (state_ok, "STATE not OK"),
        (host_green, "host tests red, keep context for the fix"),
        (gate_green, "gate red, keep context for the fix"),
        (flags_none, "FLAGS raised, keep context for the fix"),
        (tree_clean, "uncommitted changes"),
        (head_is_unit, "HEAD is not this unit's commit"),
    ]
    clear_ok = all(ok for ok, _ in clear_conds)
    if clear_ok:
        clear = ("YES", "all close-out checks green + tree committed at this unit")
    else:
        clear = ("NO", next(msg for ok, msg in clear_conds if not ok))

    if not clear_ok:
        brain = ("NO", "paste this block into the brain chat first")
    else:
        brain_conds = [
            (next_action_nonempty, "NEXT ACTION empty"),
            (results_entry_nonempty, "this unit's RESULTS.md entry is empty"),
            (last_unit_matches, "STATE 'Last unit' does not match the newest RESULTS entry"),
        ]
        if all(ok for ok, _ in brain_conds):
            brain = ("YES", "STATE.md is self-sufficient (NEXT ACTION set; numbers live in RESULTS)")
        else:
            brain = ("NO", next(msg for ok, msg in brain_conds if not ok))
    return {"clear": clear, "brain": brain}


# ------------------------------------------------------------------ file-derived helpers
_HDR = re.compile(r"(?m)^##\s+\d{4}-\d{2}-\d{2}")


def results_latest_block(results_text: str) -> str:
    """The newest dated '## YYYY-MM-DD ...' block (RESULTS.md is append-only, so it's the last)."""
    starts = [m.start() for m in _HDR.finditer(results_text)]
    if not starts:
        return ""
    starts.append(len(results_text))
    return results_text[starts[-2]:starts[-1]]


def results_entry_nonempty(results_text: str) -> bool:
    blk = results_latest_block(results_text)
    body = [ln for ln in blk.splitlines()[1:] if ln.strip()]  # drop the header line
    return len(body) > 0


def last_unit_token(state_text: str) -> str | None:
    """First whitespace-delimited token after 'Last unit:' — the unit code, e.g. 'R3-2n-a'."""
    m = re.search(r"(?m)^\s*Last unit:\s*(\S+)", state_text or "")
    return m.group(1).strip() if m else None


def last_unit_matches(state_text: str, results_text: str) -> bool:
    """STATE's Last-unit code appears in the newest RESULTS header => the two files agree on
    which unit this close-out is for (cross-file, non-circular)."""
    tok = last_unit_token(state_text)
    if not tok:
        return False
    blk = results_latest_block(results_text)
    header = blk.splitlines()[0] if blk else ""
    return tok in header


def next_action_nonempty(state_text: str) -> bool:
    m = re.search(r"(?ms)^##\s*NEXT ACTION\s*\n(.+?)(?:\n##|\Z)", state_text or "")
    return bool(m and m.group(1).strip())


def parse_session(state_text: str):
    """Return (clear, brain) as upper-case 'YES'/'NO' from STATE.md's ## SESSION block, or None
    if the section is missing/malformed."""
    m = re.search(r"(?ms)^##\s*SESSION\b.*?\n(.+?)(?:\n##|\Z)", state_text or "")
    if not m:
        return None
    body = m.group(1)
    cm = re.search(r"(?mi)^\s*clear code chat:\s*(YES|NO)\b", body)
    bm = re.search(r"(?mi)^\s*new brain chat:\s*(YES|NO)\b", body)
    if not cm or not bm:
        return None
    return cm.group(1).upper(), bm.group(1).upper()
