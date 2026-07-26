"""Rejection-sampling generator: emit raw completions for TRAINING tasks only.

REUSES the R1c generation path verbatim — bake.prompts.build_prompt (the
Qwen2.5-Coder-Instruct chat-template render) and bake.prompts.extract_rtl
(completion->RTL). `generate_fn` is INJECTED so host tests pass a fake; the real
generator is build_sampling_generate_fn (vLLM, lazily imported). This module ONLY
samples — dedup/grade/filter/format is sft.build_dataset's job.

Per task, sample_index 0 is greedy (temp=0); 1..n-1 are nucleus (temp=0.8,
top_p=0.95). Base seed 1234; per-sample seed = 1234 + sample_index. Every config
value is recorded on each row.
"""
from __future__ import annotations

import json
from pathlib import Path

from bake.models import DTYPE, MODELS
from bake.prompts import build_prompt, extract_rtl

BASE_MODEL_ID = MODELS["qwen2.5-coder-7b"]   # R1c-locked base
BASE_SEED = 1234
MAX_NEW_TOKENS = 1024
GREEDY = {"temperature": 0.0, "top_p": 1.0}
NUCLEUS = {"temperature": 0.8, "top_p": 0.95}

ARTIFACT_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "sft" / "raw_completions.jsonl"


def render(task: dict) -> list[dict]:
    """The R1c prompt-render fn (chat messages). Same object bake.gen samples with."""
    return build_prompt(task)


def _sampling_params(sample_index: int) -> dict:
    p = GREEDY if sample_index == 0 else NUCLEUS
    return {"temperature": p["temperature"], "top_p": p["top_p"],
            "max_new_tokens": MAX_NEW_TOKENS, "dtype": DTYPE}


def _sample_task(task: dict, generate_fn, n: int, base_model_sha: str) -> list[dict]:
    prompt = render(task)
    # Parity guard: the sampler's render MUST be identical to the R1c render fn.
    assert prompt == build_prompt(task), "sampler render diverged from the R1c render fn"
    rows = []
    for i in range(n):
        seed = BASE_SEED + i
        sp = _sampling_params(i)
        raw = generate_fn(prompt, seed=seed, temperature=sp["temperature"],
                          top_p=sp["top_p"], max_new_tokens=sp["max_new_tokens"])
        rtl, _abstained = extract_rtl(raw)
        rows.append({
            "task_id": task["id"],
            "split": "train",
            "sample_index": i,
            "rendered_prompt": prompt,
            "raw_completion": raw,
            "extracted_rtl": rtl,
            "temperature": sp["temperature"],
            "top_p": sp["top_p"],
            "max_new_tokens": sp["max_new_tokens"],
            "dtype": sp["dtype"],
            "seed": seed,
            "base_model_id": BASE_MODEL_ID,
            "base_model_sha": base_model_sha,
        })
    return rows


def sample_completions(tasks, generate_fn, *, n: int, base_model_sha: str,
                       out_path=ARTIFACT_PATH) -> list[dict]:
    """Sample n completions per task and (optionally) write them as JSONL.

    Returns all rows. out_path=None returns rows without writing (used to build
    the smoke fixture). Deterministic: sorted-keys JSON, one row per (task, sample).
    """
    rows = []
    for task in tasks:
        rows.extend(_sample_task(task, generate_fn, n, base_model_sha))
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return rows


def build_sampling_generate_fn(model_id: str = BASE_MODEL_ID, dtype: str = DTYPE,
                               tensor_parallel_size: int = 2):
    """Real generator backed by vLLM. Lazy import — host/tests never load vLLM.

    Model-load mirrors bake.gen.build_vllm_generate_fn (same model_id +
    dtype=float16) for R1c parity; adds per-call seed/temperature/top_p so
    rejection sampling can vary nucleus samples. tensor_parallel_size=2 for the
    Kaggle dual-T4.
    """
    import vllm  # noqa: PLC0415 — deliberately lazy so tests never need vLLM

    llm = vllm.LLM(model=model_id, dtype=dtype, tensor_parallel_size=tensor_parallel_size)

    def generate_fn(messages, *, seed, temperature, top_p, max_new_tokens):
        params = vllm.SamplingParams(temperature=temperature, top_p=top_p,
                                     max_tokens=max_new_tokens, seed=seed)
        out = llm.chat(messages, params)
        return out[0].outputs[0].text

    return generate_fn
