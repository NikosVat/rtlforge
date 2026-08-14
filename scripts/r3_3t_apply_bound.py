"""R3-3t -- APPLY THE DATASET-SIDE BOUND UNDER CONTRACT 02 AND MEASURE RETENTION OVER THE 183.

This is the APPLYING unit. The resolution of contract 02's two open items is ALREADY receipted and
COMMITTED (docs/evidence/r3/open_items_resolution_01.json, R3-3t-res3 / D115) -- so the chat-template
key and add_special_tokens value are READ from that frozen receipt and cannot be re-authored here to
move the number (D109 d / D113).

WHAT IT DOES, EXACTLY AS PRE-REGISTERED IN CONTRACT 02 (nothing tuned):
  - for each of the 183 union pairs, build "the prompt string the trainer would tokenize" through the
    SAME prompt path the arm uses -- sft.kaggle.kernel_r3._render (contract 02 derived.arm_eval.
    prompt_construction; import-safe, no torch) -- then tokenize it under the pinned Qwen snapshot's
    tokenizer with add_special_tokens READ from the receipt, and count input_ids;
  - EXCLUDE a pair iff its prompt token count is STRICTLY GREATER THAN budget_tokens (512, READ from
    the contract). NEVER truncate (D109 c): truncation would desynchronise the pair from the verdicts
    that produced it;
  - write retained pairs/problems to a receipt, then compare to POST_BOUND_ADMISSION (min_retained_pairs
    165, min_retained_problems 60, READ from the contract). If retained pairs < 165 OR retained problems
    < 60: REFUSE AND ESCALATE -- write the receipt, change no threshold, select no new remedy, EXIT 3.

DISCIPLINE: budget_tokens, the comparison and the admission floors are READ from contract 02; the
chat-template key + add_special_tokens are READ from the resolution receipt; the retained-pair count
is an INPUT to preference training, NEVER an R3 number and never placed beside base@4bit. The yield
gate is NOT re-applied and YIELD_MIN_PAIRS / YIELD_MIN_PROBLEMS are not read (D86/D87/D109 e). Module
imports are stdlib only; transformers + kernel_r3 are imported INSIDE the default counter alone (tests
inject a fake counter, so nothing is downloaded).
"""
import dataclasses
import hashlib
import importlib.util
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
RESOLVER = HERE / "r3_3t_resolve_open_items.py"


def _load_resolver():
    """Reuse the resolver's paths + readers BY IMPORT (its module imports are stdlib only)."""
    spec = importlib.util.spec_from_file_location("r3_3t_resolve_open_items", RESOLVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load_resolver()
ROOT = R.ROOT
PAIRS = ROOT / "sft" / "runs" / "r3_pairs" / "pairs.union_None_pool_growth_01.jsonl"
CONTRACT_02 = R.CONTRACT_02
RESOLUTION = R.RECEIPT_OUT                       # the committed open-items resolution receipt
RETENTION_OUT = R.EVID / "retention_over_183_01.json"


def _default_counter(receipt, hf_cache_hub):
    """Load the pinned Qwen tokenizer offline and return count(prompt)->token count, using the
    contract-mandated prompt path sft.kaggle.kernel_r3._render and add_special_tokens from the
    receipt. Asserts the snapshot tokenizer_config.json chat_template sha == the receipt's, tying
    the measurement to the receipted resolution. The ONLY place transformers + kernel_r3 load."""
    from transformers import AutoTokenizer
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sft.kaggle.kernel_r3 import _render

    snap = pathlib.Path(hf_cache_hub) / receipt["snapshot_path_relative_to_cache"]
    tconf = R._read_json(snap / "tokenizer_config.json")
    ct_text = tconf[receipt["chat_template_key"]]
    ct_sha = hashlib.sha256(ct_text.encode("utf-8")).hexdigest()
    if ct_sha != receipt["chat_template_sha256"]:
        raise SystemExit(f"chat_template sha {ct_sha} != resolution receipt "
                         f"{receipt['chat_template_sha256']} -- snapshot template is not the "
                         "receipted one")
    tok = AutoTokenizer.from_pretrained(str(snap))
    add_special = receipt["add_special_tokens_declared"]

    def count(prompt):
        rendered = _render(tok, prompt)                       # the SAME prompt path as the arm
        return len(tok(rendered, add_special_tokens=add_special)["input_ids"])
    return count


@dataclasses.dataclass
class ApplyCtx:
    pairs: pathlib.Path = PAIRS
    contract_02: pathlib.Path = CONTRACT_02
    resolution: pathlib.Path = RESOLUTION
    hf_cache_hub: pathlib.Path = R.HF_CACHE_HUB
    receipt_out: pathlib.Path = RETENTION_OUT
    make_counter: object = _default_counter               # (receipt, hf_cache_hub) -> count(prompt)


def apply_bound(ctx):
    """Measure retention and write the receipt. Returns (admitted: bool, receipt: dict). Raises
    SystemExit on a provenance mismatch (wrong contract, wrong pair set, wrong row count)."""
    receipt = R._read_json(ctx.resolution)
    # the resolution must have been receipted against THIS contract 02 (else it resolved elsewhere)
    c02_sha = R._sha_text(ctx.contract_02)
    if receipt.get("contract_02_sha256") != c02_sha:
        raise SystemExit(f"resolution receipt contract_02_sha256 {receipt.get('contract_02_sha256')} "
                         f"!= contract 02 text sha {c02_sha}")

    c02 = R._read_json(ctx.contract_02)
    budget = c02["dataset_prompt_budget"]
    budget_tokens = budget["budget_tokens"]
    pba = budget["post_bound_admission"]
    min_pairs, min_probs = pba["min_retained_pairs"], pba["min_retained_problems"]
    of_pairs, of_problems = pba["of_pairs"], pba["of_problems"]

    # the pair set must be the ADMITTED one the contract pins (raw-byte sha, how it was pinned)
    raw = ctx.pairs.read_bytes()
    pairs_sha = hashlib.sha256(raw).hexdigest()
    pinned = c02["derived"]["inputs"]["pairs"]["sha256"]
    if pairs_sha != pinned:
        raise SystemExit(f"pairs file sha {pairs_sha} != contract-pinned {pinned}")
    rows = [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    if len(rows) != of_pairs:
        raise SystemExit(f"pairs file has {len(rows)} rows, contract post_bound_admission says {of_pairs}")

    counter = ctx.make_counter(receipt, ctx.hf_cache_hub)
    token_by_prompt = {}                                   # a problem's pairs share one prompt
    retained_pairs = excluded_pairs = 0
    retained_problems, excluded_problems = set(), set()
    max_tokens = 0
    for r in rows:
        prompt, pid = r["prompt"], r["problem_id"]
        if prompt not in token_by_prompt:
            token_by_prompt[prompt] = counter(prompt)
        n = token_by_prompt[prompt]
        max_tokens = max(max_tokens, n)
        if n > budget_tokens:                              # STRICTLY GREATER -> EXCLUDED
            excluded_pairs += 1
            excluded_problems.add(pid)
        else:
            retained_pairs += 1
            retained_problems.add(pid)

    n_ret_problems = len(retained_problems)
    admitted = retained_pairs >= min_pairs and n_ret_problems >= min_probs

    out = {
        "add_special_tokens": receipt["add_special_tokens_declared"],
        "admitted": admitted,
        "budget_tokens": budget_tokens,
        "chat_template_sha256": receipt["chat_template_sha256"],
        "comparison": budget["comparison"],
        "contract_02_sha256": c02_sha,
        "excluded_pairs": excluded_pairs,
        "excluded_problems": of_problems - n_ret_problems,
        "max_prompt_tokens": max_tokens,
        "min_retained_pairs": min_pairs,
        "min_retained_problems": min_probs,
        "model_id": receipt["model_id"],
        "model_revision": receipt["model_revision"],
        "of_pairs": of_pairs,
        "of_problems": of_problems,
        "pairs_sha256": pairs_sha,
        "resolution_receipt_sha256": R._sha_text(ctx.resolution),
        "retained_pairs": retained_pairs,
        "retained_problems": n_ret_problems,
        "unit": "R3-3t",
    }
    R._write_receipt_idempotent(ctx.receipt_out, out)
    return admitted, out


def main():
    admitted, out = apply_bound(ApplyCtx())
    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
    if not admitted:
        sys.stderr.write(
            f"REFUSE AND ESCALATE: retained {out['retained_pairs']}/{out['of_pairs']} pairs and "
            f"{out['retained_problems']}/{out['of_problems']} problems is below POST_BOUND_ADMISSION "
            f"({out['min_retained_pairs']} pairs AND {out['min_retained_problems']} problems). "
            "Receipt written; no threshold changed, no new remedy selected. STOP (D109 d).\n")
        sys.exit(3)


if __name__ == "__main__":
    main()
