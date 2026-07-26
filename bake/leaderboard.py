"""Combine per-model summaries into a leaderboard + contamination gap check."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# A public-minus-held pass@1 gap above this smells like public-set contamination.
GAP_FLAG = 0.15
# Absorb float noise so an exact-boundary gap (== GAP_FLAG) is NOT flagged.
EPS = 1e-9

COLUMNS = ("model", "pass@1_public", "pass@1_held", "gap", "coverage", "synth_clean", "latch")


def load_summaries(runs_dir) -> dict:
    """{key: summary.json dict} for every runs_dir/<key>/summary.json."""
    runs_dir = Path(runs_dir)
    out = {}
    for path in sorted(runs_dir.glob("*/summary.json")):
        with path.open(encoding="utf-8") as f:
            out[path.parent.name] = json.load(f)
    return out


def build_leaderboard(summaries: dict) -> dict:
    """summaries: {model_key: summary.json dict with 'public'/'held_out' metrics}.

    Returns {"rows": [...], "notes": [...]}. Each row: model, pass@1_public,
    pass@1_held, gap (=public-held), coverage/synth_clean/latch (from held_out —
    the uncontaminated split). Rows sorted by held-out pass@1, best first.
    """
    rows, notes = [], []
    for model, s in summaries.items():
        pub, held = s["public"], s["held_out"]
        gap = pub["pass_at_1"] - held["pass_at_1"]
        rows.append({
            "model": model,
            "pass@1_public": pub["pass_at_1"],
            "pass@1_held": held["pass_at_1"],
            "gap": gap,
            "coverage": held["coverage"],
            "synth_clean": held["synth_clean_rate"],
            "latch": held["latch_rate"],
        })
        if gap > GAP_FLAG + EPS:
            notes.append(
                f"{model}: pass@1 gap {gap:+.2f} > {GAP_FLAG} — possible public-set "
                f"contamination"
            )
    rows.sort(key=lambda r: r["pass@1_held"], reverse=True)
    return {"rows": rows, "notes": notes}


def format_leaderboard(board: dict) -> str:
    """Plain-text table for stdout / RESULTS.md."""
    cols = ["model", "pass@1_public", "pass@1_held", "gap", "coverage", "synth_clean", "latch"]
    widths = {c: len(c) for c in cols}
    for r in board["rows"]:
        for c in cols:
            widths[c] = max(widths[c], len(r[c] if c == "model" else f"{r[c]:.3f}"))
    header = "  ".join(c.ljust(widths[c]) for c in cols)
    lines = [header, "  ".join("-" * widths[c] for c in cols)]
    for r in board["rows"]:
        cells = [r["model"].ljust(widths["model"])]
        cells += [f"{r[c]:.3f}".rjust(widths[c]) for c in cols[1:]]
        lines.append("  ".join(cells))
    if board["notes"]:
        lines.append("")
        lines.append("notes:")
        lines.extend(f"  - {n}" for n in board["notes"])
    return "\n".join(lines)


def format_markdown(board: dict) -> str:
    """GitHub-flavored markdown table (newline-terminated) for leaderboard.md."""
    lines = ["| " + " | ".join(COLUMNS) + " |",
             "|" + "|".join("---" for _ in COLUMNS) + "|"]
    for r in board["rows"]:
        cells = [r["model"]] + [f"{r[c]:.3f}" for c in COLUMNS[1:]]
        lines.append("| " + " | ".join(cells) + " |")
    if board["notes"]:
        lines.append("")
        for n in board["notes"]:
            lines.append(f"> ⚠ {n}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write leaderboard.md from per-model summaries")
    ap.add_argument("runs_dir", help="runs dir containing <key>/summary.json")
    args = ap.parse_args(argv)
    board = build_leaderboard(load_summaries(args.runs_dir))
    out = Path(args.runs_dir) / "leaderboard.md"
    out.write_text(format_markdown(board), encoding="utf-8")
    print(format_leaderboard(board))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
