"""Kaggle dual-T4 entrypoint for R2b rejection sampling. BUILD-ONLY this unit — not run.

Self-contained: loads the R1c-locked base (Qwen/Qwen2.5-Coder-7B-Instruct, float16)
on dual T4s via sft.sample_completions.build_sampling_generate_fn (same load as
bake.gen), samples n=16 per TRAINING task, and writes artifacts/sft/raw_completions.jsonl.

The training corpus is authored in R2c; until then resolve_train_pool() raises
EmptyTrainPool — this script is intentionally not runnable yet.
"""
from __future__ import annotations

from sft.sample_completions import (ARTIFACT_PATH, BASE_MODEL_ID,
                                     build_sampling_generate_fn, sample_completions)
from sft.train_pool import resolve_train_pool

N_SAMPLES = 16


def _resolve_sha(model_id: str) -> str:
    """Pinned HF commit sha of the loaded base, for per-row provenance."""
    from huggingface_hub import model_info
    return model_info(model_id).sha


def main() -> None:
    tasks = resolve_train_pool()   # raises EmptyTrainPool until R2c authors the corpus
    generate_fn = build_sampling_generate_fn()
    sha = _resolve_sha(BASE_MODEL_ID)
    rows = sample_completions(tasks, generate_fn, n=N_SAMPLES, base_model_sha=sha,
                             out_path=ARTIFACT_PATH)
    print(f"wrote {len(rows)} raw completions ({len(tasks)} tasks x {N_SAMPLES}) "
          f"-> {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
