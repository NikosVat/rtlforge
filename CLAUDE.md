# CLAUDE.md — grounded-hw-llm project brain (auto-loaded every session)

## First actions, every session
1. Read `docs/STATE.md` in full. Its **NEXT ACTION** is the current task unless the user overrides.
2. Run `python scripts/check_state.py`. If it fails, STOP and surface the contradiction before doing work.
3. Skim the newest block in `docs/RESULTS.md` and open items in `docs/DECISIONS.md`.

## The brain — canonical git-tracked files (in docs/)
- `docs/STATE.md` — living state: Updated date, Phase, Gate table, Locked decisions, Open risks,
  NEXT ACTION. Single source of truth. Overwritten each unit. (Also the file pasted to resume planning.)
- `docs/RESULTS.md` — APPEND-ONLY. One dated block per unit: commands run + key metrics + pass/fail.
  Never edit past entries.
- `docs/DECISIONS.md` — APPEND-ONLY. date | decision | rationale | alternatives rejected.
- `docs/PROJECT.md` — charter/thesis/plan (rarely changes).
- `docs/ORCHESTRATOR.md` — planning-chat role spec (rarely changes).

## End of EVERY unit of work — update the brain (do this unprompted, before you stop)
1. Rewrite `docs/STATE.md` so Phase, the Gate table, and NEXT ACTION all agree; bump `Updated:`.
2. Append a dated block to `docs/RESULTS.md` (commands + numbers). Do NOT rewrite history.
3. If a decision was made, append it to `docs/DECISIONS.md`.
4. Run `python scripts/check_state.py` — it MUST print "STATE OK".
5. `git add -A && git commit -m "<phase>: <what changed>"`. Git is the durability guarantee.
6. After committing, run `python scripts/report_back.py` and show its block as the FINAL output
   of the session. If it exits non-zero, put a line `⚠ ACTION NEEDED — see FLAGS above` right
   below the block.
7. When a unit's Definition of Done has a key gate command (e.g. an offline
   `docker run ... pytest`), overwrite `scripts/unit_gate.sh` with that single command so
   report_back.py verifies it automatically. Keep it to the one decisive gate.
8. Overwrite `docs/inquiries.txt` (like STATE.md). Line 1 is always `unit: <unit id>`, matching
   STATE's `Last unit:` code. If the unit prompt carries an `INQUIRIES:` block, answer each key
   asked on ONE line as `key: value`, value <=116 chars, zero narrative, only the keys asked and
   no others. Otherwise the body is the single line `none`. report_back.py prints it and FLAGS
   ABSENT / STALE / MALFORMED / OVERLONG; it never writes the file.

## Invariants (never violate)
- Never skip a gate. Evaluate before optimizing — no change without a baseline to beat.
- RTL verifier stays hermetic: no network, hard timeout.
- Reproducible numbers only: held-out splits, contamination checks, pinned versions.
- `docs/STATE.md` must always pass scripts/check_state.py.
- Keep this file under ~200 lines.

## Gate status vocab
DONE | IN_PROGRESS | NEXT | pending. Exactly one gate is IN_PROGRESS or NEXT at a time,
and the `Phase:` line must name that gate.
