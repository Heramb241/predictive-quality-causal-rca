import numpy as np

from secom.cost import best_threshold, cost

Y = np.array([0, 0, 1, 0, 1])
SCORE = np.array([0.1, 0.2, 0.3, 0.4, 0.9])


def test_cost_counts_inspections_and_misses():
    assert cost(Y, SCORE, 0.4, ratio=10) == 2 + 10
    assert cost(Y, SCORE, np.inf, ratio=10) == 20


def test_best_threshold_moves_down_as_misses_get_more_expensive():
    assert best_threshold(Y, SCORE, 0.5) == np.inf  # an inspection costs more than a miss
    assert best_threshold(Y, SCORE, 1.5) == 0.9
    assert best_threshold(Y, SCORE, 10) == 0.3
    picks = [best_threshold(Y, SCORE, r) for r in (0.5, 1.5, 3, 10, 100)]
    assert picks == sorted(picks, reverse=True)
