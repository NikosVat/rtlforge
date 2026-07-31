"""R3-2a-VERIFY — the two Kaggle kernels must carry DISTINCT, non-empty unit tags, and kernel_r3
must announce itself before preflight, so a wrong-kernel run (R2f, a CLOSED NEGATIVE arm) is
unmistakable in the log and can never be read as R3 output. Read-only; part of the offline gate.
"""
import re
from pathlib import Path

from sft.kaggle import kernel_r3

KAGGLE = Path(__file__).parent.parent / "sft" / "kaggle"


def _manifest_unit(src: str) -> str:
    m = re.search(r'"unit":\s*"([^"]+)"', src)
    return m.group(1) if m else ""


def test_r3_tag_is_exactly_r3_2():
    assert kernel_r3.KERNEL_UNIT == "R3-2"
    assert kernel_r3.KERNEL_IDENTITY == "[kernel] unit=R3-2 script=kernel_r3.py"


def test_kernels_have_distinct_nonempty_unit_tags():
    r3 = kernel_r3.KERNEL_UNIT
    r2f = _manifest_unit((KAGGLE / "kernel_r2f.py").read_text(encoding="utf-8"))
    assert r3 and r2f, f"empty unit tag: r3={r3!r} r2f={r2f!r}"
    assert r3 != r2f, f"kernels share a unit tag {r3!r}"
    assert r3 == "R3-2" and r2f == "R2f"


def test_r3_prints_identity_first_before_preflight():
    src = (KAGGLE / "kernel_r3.py").read_text(encoding="utf-8")
    assert "print(KERNEL_IDENTITY, flush=True)" in src
    # the identity print must precede the preflight call in main()
    assert src.index("KERNEL_IDENTITY, flush=True") < src.index("_preflight()")
