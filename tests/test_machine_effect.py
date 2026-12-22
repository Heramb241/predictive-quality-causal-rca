import pytest

pytest.importorskip("statsmodels")

from src.machine_effect import pressure_effects
from src.simulate import simulate


def test_pressure_matters_more_on_machine_b_and_intervals_contain_the_truth():
    t = pressure_effects(simulate())
    assert ((t["low"] < t["true"]) & (t["true"] < t["high"])).all()
    assert t.loc["B", "high"] < t.loc["A", "low"]
