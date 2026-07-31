"""R3-2d STEP 2 — the guard whose ABSENCE produced the D38 confound.

R1c measured public pass@1 = 0.381 with the base loaded UNQUANTIZED float16; kernel_r3 loads
4-bit NF4. assert_decode_parity compared only do_sample + gen_max_new_tokens, so that difference
passed silently and the pre-registered P1 criterion would have compared across load configs.
These tests pin the new behaviour: artifacts differing ONLY in load_config must FAIL parity.
Host-only, no GPU; part of the offline docker gate.
"""
import pytest

from sft.eval import grade_r2f as G
from sft.kaggle import kernel_r3 as K


def test_identical_load_configs_pass():
    a = dict(G.R1C_LOAD_CONFIG)
    assert G.assert_load_parity(a, dict(a))["match"] is True


@pytest.mark.parametrize("key,value", [
    ("load_in_4bit", True),
    ("quant_type", "nf4"),
    ("dtype", "bfloat16"),
    ("double_quant", True),
    ("compute_dtype", "float32"),
    ("device_map", "{'': 0}"),
    ("revision", "deadbeef"),
])
def test_artifacts_differing_only_in_load_config_fail_parity(key, value):
    a = dict(G.R1C_LOAD_CONFIG)
    b = dict(a)
    b[key] = value                      # the ONLY difference
    with pytest.raises(SystemExit, match="LOAD CONFIG DRIFT"):
        G.assert_load_parity(a, b)


def test_the_actual_r1c_vs_kernel_r3_configs_differ():
    # the concrete confound: R1c float16-unquantized vs kernel_r3 4-bit NF4
    with pytest.raises(SystemExit) as ei:
        G.assert_load_parity(G.R1C_LOAD_CONFIG, K.LOAD_CONFIG,
                             a_name="r1c_float16", b_name="kernel_r3_4bit")
    assert "load_in_4bit" in str(ei.value)


def test_missing_load_config_refuses_rather_than_assuming():
    with pytest.raises(SystemExit, match="LOAD CONFIG MISSING"):
        G.assert_load_parity(None, dict(G.R1C_LOAD_CONFIG))
    with pytest.raises(SystemExit, match="LOAD CONFIG MISSING"):
        G.assert_load_parity(dict(G.R1C_LOAD_CONFIG), None)


def test_decode_parity_still_passes_and_can_carry_load_parity():
    assert G.assert_decode_parity()["match"] is True          # decode-only call unchanged
    same = dict(K.LOAD_CONFIG)
    out = G.assert_decode_parity(same, dict(same))
    assert out["load_parity"]["match"] is True
    with pytest.raises(SystemExit, match="LOAD CONFIG DRIFT"):
        G.assert_decode_parity(G.R1C_LOAD_CONFIG, K.LOAD_CONFIG)
