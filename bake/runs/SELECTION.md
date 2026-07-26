# RTLForge R1c — base model selection

| model | pass@1_public | pass@1_held | gap | coverage | synth_clean | latch |
|---|---|---|---|---|---|---|
| qwen2.5-coder-7b | 0.381 | 1.000 | -0.619 | 1.000 | 1.000 | 0.000 |
| qwen2.5-coder-3b | 0.182 | 0.917 | -0.734 | 1.000 | 1.000 | 0.000 |
| qwen2.5-coder-1.5b | 0.200 | 0.333 | -0.133 | 1.000 | 0.917 | 0.000 |

**Chosen base:** `qwen2.5-coder-7b`  (`Qwen/Qwen2.5-Coder-7B-Instruct`)

**Rule applied:** base = argmax pass@1_held; if another model is within 0.03 of the max on pass@1_held, take the smaller model (by param count) among those; contamination flagged when pass@1_public - pass@1_held > 0.15.

**Contamination flags:** none
