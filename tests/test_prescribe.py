import pytest

pytest.importorskip("statsmodels")

from src.prescribe import compare_policies
from src.simulate import simulate


def test_causal_suggestion_beats_today_and_the_naive_one_and_is_near_the_true_best():
    t = compare_policies(simulate()).set_index(["machine", "policy"])["defect_rate"]
    for machine in "AB":
        r = t[machine]
        assert r["causal suggestion"] < r["today"] - 0.03
        assert r["causal suggestion"] < r["naive suggestion"] - 0.03
        assert r["causal suggestion"] - r["true best"] < 0.005
