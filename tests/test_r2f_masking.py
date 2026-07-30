"""R2f masking invariant (STEP 2) — the run is VOID if this fails.

Stdlib-only so it runs inside the hermetic verifier container (no torch/trl). It
asserts on sft/runs/r2f_7b/masking_report.json, which is regenerated from the run's
EXACT tokenizer + TRL 1.9.1 collator by `python -m sft.eval.r2f_masking_report`. The
generator recomputes the numbers; this test freezes the invariants they must satisfy,
split by source corpus, so a future collator/config regression that starves the
sequential answers (or leaks the prompt into the supervised span) trips here.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "sft" / "runs" / "r2f_7b" / "masking_report.json"


def _report():
    assert REPORT.exists(), (
        f"{REPORT} missing — run `python -m sft.eval.r2f_masking_report` to regenerate")
    return json.loads(REPORT.read_text(encoding="utf-8"))


def test_provenance_matches_frozen_run_config():
    p = _report()["provenance"]
    assert p["base_model"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert p["completion_only_loss"] is True
    assert p["packing"] is False
    assert p["max_length"] == 2048
    assert p["truncation_mode"] == "keep_start"
    assert p["n_records"] == 771


def test_corpus_split_counts():
    bc = _report()["by_corpus"]
    assert bc["originals_501"]["n"] == 501
    assert bc["sequential_270"]["n"] == 270


def test_no_record_is_fully_masked():
    """supervised_fraction > 0 for EVERY record: nothing was trained with zero loss."""
    recs = _report()["records"]
    zero = [r["idx"] for r in recs if r["supervised_fraction"] <= 0.0]
    assert not zero, f"records with zero supervised fraction: {zero[:10]}"


def test_prompt_is_a_true_prefix_everywhere():
    """No prefix violations => completion_mask boundary is correct in every record."""
    bc = _report()["by_corpus"]
    assert bc["originals_501"]["n_prefix_violation"] == 0
    assert bc["sequential_270"]["n_prefix_violation"] == 0


def test_masking_covers_completion_not_prompt():
    """For non-truncated records the supervised token count IS the completion length
    (an identity by construction) — proving the prompt is masked and the answer is not.
    """
    for r in _report()["records"]:
        if not r["truncated"]:
            assert r["n_supervised"] == r["n_completion_full"], r
            assert r["n_supervised"] < r["total"], r  # prompt tokens exist and are masked


def test_sequential_answers_not_systematically_starved():
    """The sequential corpus must be supervised at least as richly as the originals —
    the R2f thesis is that these items ADD capability, so they cannot be under-taught.
    """
    bc = _report()["by_corpus"]
    seq = bc["sequential_270"]
    orig = bc["originals_501"]
    assert seq["supervised_fraction"]["min"] > 0.0
    # seq completions are longer, so seq supervised token count must exceed originals'.
    assert seq["supervised_token_count_mean"] > orig["supervised_token_count_mean"]
    # truncation only nibbles the long tail: the vast majority keep their whole answer.
    assert seq["n_truncated"] <= 10, seq["n_truncated"]
