# How to resume after clearing the chat

Planning (the orchestrator chat): open a fresh chat, paste the FULL contents of STATE.md.
  The orchestrator resumes from "NEXT ACTION" and re-emits the next build prompt.

Building (Claude Code): open this repo; Claude Code reads STATE.md + docs/PROJECT.md +
  docs/DECISIONS.md from disk — no chat history needed. Run the build prompt the orchestrator gives.

Discipline: at the END of every build unit, update STATE.md (Position, Gate status, NEXT ACTION),
  append a row to RESULTS.md, and add any new decision to docs/DECISIONS.md.
