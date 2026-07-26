"""Deterministic base-model selection from the graded bake-off.

Rule (exactly):
  base = argmax over models of pass@1_held.
  if any other model is within TIE (0.03) of that max on pass@1_held, base = the
  SMALLER model among those within TIE (by param count: 1.5B < 3B < 7B).
  contamination flag for any model with (pass@1_public - pass@1_held) > 0.15.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from bake.leaderboard import (
    EPS,
    build_leaderboard,
    format_markdown,
    load_summaries,
)
from bake.models import MODELS

TIE = 0.03


def _param_count(key: str) -> float:
    """'qwen2.5-coder-1.5b' -> 1.5 (billions), for the smaller-model tie-break."""
    return float(key.rsplit("-", 1)[-1].rstrip("bB"))


def select_base(summaries: dict) -> str:
    """Apply the selection rule; return the chosen model key."""
    held = {k: s["held_out"]["pass_at_1"] for k, s in summaries.items()}
    top = max(held.values())
    # Everything within TIE of the top (inclusive of the boundary) is a candidate.
    candidates = [k for k, v in held.items() if top - v <= TIE + EPS]
    return min(candidates, key=_param_count)


def build_selection_md(summaries: dict) -> tuple[str, str]:
    """Return (markdown, base_key). Markdown = table + choice + rule + flags."""
    board = build_leaderboard(summaries)
    base = select_base(summaries)
    hf = MODELS.get(base, "?")

    parts = [
        "# RTLForge R1c — base model selection",
        "",
        format_markdown(board).rstrip("\n"),
        "",
        f"**Chosen base:** `{base}`  (`{hf}`)",
        "",
        "**Rule applied:** base = argmax pass@1_held; if another model is within "
        f"{TIE:.2f} of the max on pass@1_held, take the smaller model (by param "
        "count) among those; contamination flagged when pass@1_public - pass@1_held "
        "> 0.15.",
        "",
        "**Contamination flags:** " + ("none" if not board["notes"] else ""),
    ]
    parts.extend(f"- ⚠ {n}" for n in board["notes"])
    return "\n".join(parts) + "\n", base


def main(argv=None):
    ap = argparse.ArgumentParser(description="Select + lock the base model")
    ap.add_argument("runs_dir", help="runs dir containing <key>/summary.json")
    args = ap.parse_args(argv)

    summaries = load_summaries(args.runs_dir)
    md, base = build_selection_md(summaries)
    (Path(args.runs_dir) / "SELECTION.md").write_text(md, encoding="utf-8")
    print(base)  # MUST be the last stdout line


if __name__ == "__main__":
    main()
