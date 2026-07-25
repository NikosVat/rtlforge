# grounded-hw-llm — Project Charter (condensed)

## Thesis
Programmatic grounding beats prompt engineering for hardware-engineering LLM tasks.
Two instantiations of one idea, one paper.

## Project 1 — RTLForge
Fine-tune a small open coding LLM to generate synthesizable, functionally-correct Verilog,
trained against a REAL verifier (simulation + synthesis) instead of human labels.
Done = measurable pass@1/pass@10 gain over base on a contamination-checked held-out split;
clean base/SFT/+preference ablation; model card.

## Project 2 — SpecGuard
RAG assistant answering cross-component datasheet feasibility questions, that ABSTAINS when
docs don't support an answer; the LLM never does arithmetic — a unit-aware engine checks
constraints against a queryable spec DB. Done = end-to-end eval on a ~100+ Q/A golden set with
ground-truth page citations; retrieval metrics + answer accuracy + abstention precision.

## Non-negotiables
Reproducibility (pinned deps, fixed seeds, config files, RESULTS.md + JSONL log after every run).
Evaluate before improving (no optimization without a baseline to beat). Honesty (contamination
checks, held-out splits, written limitations). Abstention is a measured feature. Verifier is
hermetic (no network, hard timeout).

## Build order (gated — do not skip a gate)
Phase 0 setup -> RTLForge R0..R4 -> SpecGuard S0..S4 -> Paper.
RTLForge: R0 verifier | R1 baseline | R2 SFT | R3 preference (shaped reward) | R4 release.
SpecGuard: S0 ingestion | S1 structured extraction | S2 hybrid+multimodal retrieval |
S3 symbolic verify + errata + abstention | S4 API/UI + end-to-end eval.

## Compute map
Laptop = CPU verifier + RAG + all code/tests. Kaggle (30 GPU-h/wk, dual-T4) = training.
$10 RunPod = optional insurance only.
