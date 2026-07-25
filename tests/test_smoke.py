import importlib
import random

import pytest

from common.seed import set_seed


@pytest.mark.parametrize("mod", ["common", "eval_harness", "rtlforge", "specguard"])
def test_imports(mod):
    importlib.import_module(mod)


def test_set_seed_is_deterministic():
    set_seed(123)
    a = [random.random() for _ in range(5)]
    set_seed(123)
    b = [random.random() for _ in range(5)]
    assert a == b
