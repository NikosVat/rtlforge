"""R3 STEP 2 — candidate SAMPLING must be a separate, named config from the FROZEN eval
decode. A silent bleed of sampling knobs into the eval path would invalidate the 0.381
comparison, so this locks the separation three ways. Part of the docker unit gate.
"""
import inspect

from sft.eval import grade_r2f as G
from sft.kaggle import kernel_r3 as K


def test_a_eval_config_byte_identical_to_r1c():
    # the eval decode read from qlora_t4.yaml equals R1c's recorded greedy config
    parity = G.assert_decode_parity()
    assert parity["match"] is True
    # and the kernel documents the SAME frozen eval decode, untouched
    assert K.R3_EVAL_DECODE == G.R1C_DECODE == {"do_sample": False, "gen_max_new_tokens": 1024}


def test_b_sampling_is_a_distinct_named_config():
    s = K.R3_SAMPLING_DECODE
    assert s["do_sample"] is True                       # SAMPLED, not greedy
    assert s["temperature"] == 0.8 and s["top_p"] == 0.95 and s["num_candidates"] == 8
    assert s["base_seed"] == 20260729
    # distinct object from the eval config, and disagrees on the decisive knob
    assert s != K.R3_EVAL_DECODE and s["do_sample"] != K.R3_EVAL_DECODE["do_sample"]
    # per-candidate seeds are recorded and distinct
    assert K._candidate_seed(0) == 20260729 and K._candidate_seed(7) == 20260736


def test_c_eval_path_never_reads_sampling_config():
    # the grader (the eval path) must not read the SAMPLING config or turn sampling ON.
    # (A "temperature=0.0" comment documenting R1c's GREEDY baseline is not leakage, so the
    # tokens here are sampling-specific: the named config, the kernel, and do_sample=True.)
    src = inspect.getsource(G)
    for token in ("R3_SAMPLING", "kernel_r3", "top_p", "num_candidates", "do_sample=True",
                  "temperature=0.8"):
        assert token not in src, f"eval path grade_r2f references sampling token {token!r}"
    # grade_r2f only knows greedy R1c decode
    assert G.R1C_DECODE["do_sample"] is False
