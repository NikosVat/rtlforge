"""R3-2a-VERIFY — the two Kaggle kernels must carry DISTINCT, non-empty unit tags, and kernel_r3
must announce itself before preflight, so a wrong-kernel run (R2f, a CLOSED NEGATIVE arm) is
unmistakable in the log and can never be read as R3 output. Read-only; part of the offline gate.
"""
import ast
import re
from pathlib import Path

from sft.kaggle import kernel_r3
from tests.test_kernel_importable import identity_print_indices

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


def test_r3_prints_identity_before_the_first_sft_import():
    """R3-2f: AST ORDER, not string search. The identity print must be the first executable
    statement — ahead of every sft import — so an IMPORT-TIME crash (the R3-2d session died on
    `ModuleNotFoundError: No module named 'sft'`) is still attributable to a named kernel. The old
    string-index check could not see this: it compared positions inside main() only."""
    tree = ast.parse((KAGGLE / "kernel_r3.py").read_text(encoding="utf-8"))
    # R3-2q-a put the print behind a top-level `if __name__ == "__main__":` so that IMPORTING the
    # kernel is silent (an offline verifier that imported it emitted a spurious second banner). The
    # guard sits at the same place in the file, so on a real run the ordering is unchanged — which
    # is exactly what this test still checks.
    printed = next(iter(identity_print_indices(tree)), None)
    assert printed is not None, "kernel_r3 never prints KERNEL_IDENTITY before its sft imports"
    first_sft = next(
        (i for i, n in enumerate(tree.body)
         if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "sft"),
        None)
    assert first_sft is not None and printed < first_sft, (
        f"identity print at body index {printed}, first sft import at {first_sft}")
