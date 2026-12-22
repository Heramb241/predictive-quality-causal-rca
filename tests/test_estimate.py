import pytest

pytest.importorskip("dowhy")

from src.estimate import double_ml, identify, linear_regression, propensity_weighting
from src.simulate import simulate, true_temp_effect


@pytest.fixture(scope="module")
def parts():
    return simulate()


def test_adjusts_for_humidity(parts):
    assert identify(parts)[1].get_backdoor_variables() == ["humidity"]


@pytest.mark.parametrize("method", [linear_regression, double_ml, lambda d: propensity_weighting(d, draws=20)],
                         ids=["regression", "double_ml", "weighting"])
def test_adjusted_estimates_recover_the_true_effect(parts, method):
    effect, low, high = method(parts)
    assert low < effect < high < 0
    assert effect == pytest.approx(true_temp_effect(), abs=0.02)
    assert low < true_temp_effect() < high
