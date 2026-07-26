"""Kaggle dual-T4 entrypoint for R2 rejection sampling — transformers fallback.

vLLM has CUDA/FlashInfer issues on T4s, so instead of sft.sample_completions'
vLLM path we back the SAME sampler with plain HF transformers: AutoModelForCausalLM,
device_map="auto", torch.float16. Everything else is REUSED from the R2b sampler
(sft.sample_completions.sample_completions): render == R1c build_prompt, greedy at
sample_index 0 / nucleus at 1..n-1, per-sample seed 1234+idx, extract_rtl, and the
recorded-config JSONL schema written to artifacts/sft/raw_completions.jsonl.

Loads ONLY the R1c-locked base (Qwen/Qwen2.5-Coder-7B-Instruct). Runs on Kaggle,
not on this machine; import stays torch-free because the load is lazy.
"""
from __future__ import annotations

from bake.models import DTYPE
from sft.sample_completions import (ARTIFACT_PATH, BASE_MODEL_ID,
                                     sample_completions)
from sft.train_pool import resolve_train_pool

N_SAMPLES = 16


def build_transformers_generate_fn(model_id: str = BASE_MODEL_ID, dtype: str = DTYPE):
    """Real generator backed by HF transformers (T4-safe). Lazy import.

    Returns generate_fn(messages, *, seed, temperature, top_p, max_new_tokens)->text,
    the exact contract sft.sample_completions._sample_task calls. Greedy when
    temperature<=0 (do_sample=False), else nucleus sampling (do_sample=True). Seed is
    applied per call so sample_index 0 is reproducible-greedy and 1..n-1 vary.
    """
    import torch  # noqa: PLC0415 — lazy so host import stays torch-free
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype, torch.float16)  # DTYPE == "float16"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto", torch_dtype=torch_dtype)
    model.eval()

    def generate_fn(messages, *, seed, temperature, top_p, max_new_tokens):
        text = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        torch.manual_seed(seed)
        greedy = temperature <= 0.0
        kwargs = {"max_new_tokens": max_new_tokens, "do_sample": not greedy,
                  "pad_token_id": tok.eos_token_id}
        if not greedy:
            kwargs.update(temperature=temperature, top_p=top_p)
        with torch.no_grad():
            out = model.generate(**inputs, **kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return tok.decode(new_tokens, skip_special_tokens=True)

    return generate_fn


def _resolve_sha(model_id: str) -> str:
    """Pinned HF commit sha of the loaded base, for per-row provenance."""
    from huggingface_hub import model_info
    return model_info(model_id).sha


def main() -> None:
    tasks = resolve_train_pool()          # 80 guarded train tasks (R2c)
    generate_fn = build_transformers_generate_fn()
    sha = _resolve_sha(BASE_MODEL_ID)
    rows = sample_completions(tasks, generate_fn, n=N_SAMPLES, base_model_sha=sha,
                             out_path=ARTIFACT_PATH)
    print(f"wrote {len(rows)} raw completions ({len(tasks)} tasks x {N_SAMPLES}) "
          f"-> {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
