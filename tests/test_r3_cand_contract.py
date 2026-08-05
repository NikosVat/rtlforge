"""R3-2v STEP 4 — the pre-registered candidate contract says what the code does.

A contract is only worth the freeze if its CLAUSES are the ones the code implements. These assert
the clauses that could silently rot into a lie: the non-claim, the thresholds, the decode, the
artifact paths, and the determinism disavowal."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import r3_cand_ingest as IN  # noqa: E402
from sft.kaggle import cand_rows as CR  # noqa: E402

CONTRACT = ROOT / "docs/specs/r3_cand_contract.md"
TEXT = CONTRACT.read_text(encoding="utf-8")


def _flat(md: str) -> str:
    """Markdown-insensitive prose: blockquote markers and bold stripped, whitespace collapsed. A
    clause must survive being re-wrapped or moved into a quote — the CLAIM is what is frozen, not
    the column it happens to break at."""
    return " ".join(md.replace("**", "").replace("> ", " ").split())


FLAT = _flat(TEXT)

NON_CLAIM = ("This artifact is NOT evaluated by P1–P4, is NOT compared to the referent, and "
             "produces no R3 number. It is an input to R3-3.")


def test_contract_is_a_sibling_of_the_arm_contract():
    assert CONTRACT.exists()
    assert (ROOT / "docs/specs/r3_arm_artifact_spec_v1.md").parent == CONTRACT.parent


def test_explicit_non_claim_is_present_verbatim():
    """The one sentence the unit required word for word. If it is ever softened, the artifact can
    be read as a P1-P4 arm — which is exactly the R3-2u confusion."""
    assert _flat(NON_CLAIM) in FLAT


def test_all_four_artifact_paths_plus_the_selection_are_named():
    for p in ("sft/data/r3_cand_preds.jsonl", "sft/runs/r3_cand/cand_env.json",
              "sft/runs/r3_cand/cand_banner.txt", "sft/runs/r3_cand/cand_pip_freeze.txt",
              "sft/data/r3_cand_selected_ids.json"):
        assert p in TEXT, p


def test_pip_freeze_is_contractual():
    assert "The pip freeze is CONTRACTUAL. Its absence invalidates the run." in FLAT


def test_decode_clause_matches_the_kernel_constants():
    assert CR.R3_SAMPLING_DECODE["do_sample"] is True
    assert CR.R3_SAMPLING_DECODE["temperature"] == 0.8
    assert CR.R3_SAMPLING_DECODE["top_p"] == 0.95
    assert CR.R3_SAMPLING_DECODE["gen_max_new_tokens"] == 1024
    assert CR.K == 8
    for token in ("do_sample=True", "temperature=0.8", "top_p=0.95", "k=8",
                  "max_new_tokens=1024", "seed by code (D40)"):
        assert token in TEXT, token


def test_determinism_is_disavowed_not_gated():
    assert "not byte-reproducible across runs" in FLAT
    assert "Re-run identity is neither required nor checked" in FLAT


def test_engagement_thresholds_in_the_text_match_the_code():
    assert CR.ENGAGE_MIN_DISTINCT == 2 and CR.ENGAGE_MIN_FRAC == 0.90
    assert "`>= 90%` of problems must have `>= 2` distinct completions" in FLAT
    assert CR.SAMPLING_NOT_ENGAGED in FLAT
    assert "the global distinct-ratio (mean distinct completions / k)" in FLAT


def test_the_nine_named_checks_are_the_ingest_checks():
    assert len(IN.CHECKS) == 9
    for i in range(1, 10):
        assert f"\n{i}. " in TEXT, f"contract section 9 is missing item {i}"


def test_contract_records_that_it_bent_to_build_pairs():
    """Both bends must be written down, or the next reader assumes the naming was a free choice."""
    assert "CONTRACT BENDS TO `build_pairs`" in FLAT
    assert "`prompt_id` / `candidate_idx`" in FLAT
    assert "SAMPLED BAND" in FLAT


def test_row_key_table_matches_cand_rows():
    for key in CR.CAND_ROW_KEYS:
        assert f"`{key}`" in TEXT, key
