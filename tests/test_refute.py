import pytest

pytest.importorskip("dowhy")

from src.refute import refute
from src.simulate import simulate


def test_estimate_survives_all_refutation_tests():
    t = refute(simulate(), simulations=30)
    assert t["passed"].all(), t.to_string()
    assert abs(t.loc["placebo_treatment_refuter", "new_effect"]) < 0.005
    for name in ("random_common_cause", "data_subset_refuter"):
        assert t.loc[name, "new_effect"] == pytest.approx(t.loc[name, "effect"], abs=0.005)
