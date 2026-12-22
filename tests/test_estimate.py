import os
import subprocess
import sys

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


def test_regression_adjusts_for_humidity_in_every_run():
    """DoWhy's own choice depends on the hash seed: unpinned, seed 1 gives humidity and seed 2 gives moisture."""
    code = ("import statsmodels.formula.api as smf; from src.estimate import identify, linear_regression, simulate; d = simulate(5000); "
            "ols = smf.ols('defect ~ melt_temp + humidity', d).fit(); "
            "assert identify(d)[1].get_backdoor_variables() == ['humidity']; "
            "assert abs(linear_regression(d)[0] - 10 * ols.params['melt_temp']) < 1e-9")
    runs = [subprocess.Popen([sys.executable, "-W", "ignore", "-c", code], env={**os.environ, "PYTHONHASHSEED": seed}) for seed in "12"]
    assert [r.wait() for r in runs] == [0, 0]


def test_double_ml_is_repeatable():
    d = simulate(12_000)  # above 10,000 rows the boosting models subsample at random
    assert double_ml(d) == double_ml(d)
