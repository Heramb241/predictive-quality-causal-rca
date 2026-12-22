import pytest

pytest.importorskip("statsmodels")

from src.naive import naive_effect
from src.simulate import simulate, true_temp_effect


def test_naive_effect_has_the_wrong_sign():
    effect, low, high = naive_effect(simulate())
    assert low < effect < high
    assert low > 0 > true_temp_effect()
