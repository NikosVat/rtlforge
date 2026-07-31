"""R3-2a — parse the kernel_r3 BASELOSS block out of a pasted Kaggle stdout into JSON.

The trusted channel for the base-loss numbers is STDOUT (see R3_RUN.md step 6): the operator
copies the run log, and this parser lifts the one JSON object printed between the MATCHED
sentinels into a file the RESULTS entry can cite. It is fail-fast — a truncated paste (no END
sentinel), an unmatched/absent sentinel, non-JSON body, or a missing key is a hard error, so a
half-copied block can never be recorded as if it were the whole measurement.

CONTRACT (derived from sft.kaggle.kernel_r3._base_loss_piggyback, not invented):
  sentinels : BASELOSS_BEGIN / BASELOSS_END (imported from kernel_r3)
  block     : one JSON object with keys note, originals, templated_sequential
  each of originals / templated_sequential : {"n": int, "mean_token_loss": float|null}

CLI: python -m sft.kaggle.parse_baseloss --stdout PATH --out PATH
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sft.kaggle.kernel_r3 import BASELOSS_BEGIN, BASELOSS_END

REQUIRED_KEYS = ("note", "originals", "templated_sequential")
GROUP_KEYS = ("originals", "templated_sequential")
SUBKEYS = ("n", "mean_token_loss")
# A wrong-kernel run — the R2f TRAINING kernel (a CLOSED NEGATIVE arm) — produces a log carrying
# these markers and NO BASELOSS block. Reject it explicitly BEFORE sentinel parsing so an R2f log
# can never be mistaken for R3 candidate output. This is the exact failure this guard prevents:
# the R3-2 job executed kernel_r2f and its log was eyeballed as R3 output.
WRONG_KERNEL_MARKERS = ("TRAIN_LOG_BEGIN", '"unit": "R2f"', "r2f_adapter", "R2f kernel done")


class ParseError(Exception):
    """Hard-fail; str(e) is the precise one-line operator message."""


def parse(text: str) -> dict:
    """Return the BASELOSS block dict, or raise ParseError naming the first problem."""
    for marker in WRONG_KERNEL_MARKERS:   # wrong-kernel reject, BEFORE any sentinel parsing
        if marker in text:
            raise ParseError(
                f"wrong kernel: stdout contains {marker} (R2f training log), not R3 BASELOSS")
    if BASELOSS_BEGIN not in text:
        raise ParseError(f"missing {BASELOSS_BEGIN!r} sentinel")
    begin = text.index(BASELOSS_BEGIN) + len(BASELOSS_BEGIN)
    try:
        end = text.index(BASELOSS_END, begin)   # END must follow BEGIN — else unmatched/truncated
    except ValueError:
        raise ParseError(
            f"missing {BASELOSS_END!r} sentinel after BEGIN (truncated block?)") from None
    body = text[begin:end].strip()
    if not body:
        raise ParseError("empty BASELOSS block body (truncated)")
    try:
        block = json.loads(body)
    except json.JSONDecodeError as e:
        raise ParseError(f"BASELOSS body is not valid JSON: {e.msg}") from None
    if not isinstance(block, dict):
        raise ParseError("BASELOSS body must be a JSON object")
    for k in REQUIRED_KEYS:
        if k not in block:
            raise ParseError(f"BASELOSS block missing key {k!r}")
    for grp in GROUP_KEYS:
        if not isinstance(block[grp], dict):
            raise ParseError(f"BASELOSS {grp!r} must be a JSON object")
        for sk in SUBKEYS:
            if sk not in block[grp]:
                raise ParseError(f"BASELOSS {grp!r} missing key {sk!r}")
    return block


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Parse the kernel_r3 BASELOSS block from stdout")
    ap.add_argument("--stdout", required=True, help="pasted Kaggle run log")
    ap.add_argument("--out", required=True, help="path to write the parsed BASELOSS JSON")
    args = ap.parse_args(argv)
    text = Path(args.stdout).read_text(encoding="utf-8", errors="replace")
    try:
        block = parse(text)
    except ParseError as e:
        print(f"PARSE FAILED: {e}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(block, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    o, s = block["originals"], block["templated_sequential"]
    print(f"BASELOSS parsed: originals n={o['n']} mean_token_loss={o['mean_token_loss']}; "
          f"templated_sequential n={s['n']} mean_token_loss={s['mean_token_loss']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
