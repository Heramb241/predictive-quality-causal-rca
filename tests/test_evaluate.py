import numpy as np
import pandas as pd

from secom.evaluate import best_boosting, evaluate
from secom.metrics import bootstrap_interval, recall_at_flag_rate, threshold_for_flag_rate


def test_threshold_flags_the_requested_share():
    score = np.arange(100) / 100
    assert (score >= threshold_for_flag_rate(score, 0.1)).sum() == 10


def test_evaluate_confusion_counts():
    r = evaluate(np.array([1, 1, 0, 0, 0]), np.array([0.9, 0.1, 0.8, 0.2, 0.3]), 0.5)
    assert r["confusion"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 1}
    assert r["flagged_share"] == 0.4


def test_bootstrap_interval_contains_the_estimate_and_survives_rare_failures():
    y = np.array([1, 1, 1] + [0] * 97)
    score = np.linspace(1, 0, 100)
    low, high = bootstrap_interval(recall_at_flag_rate, y, score, n=200)
    assert low <= recall_at_flag_rate(y, score) <= high


def test_best_boosting_takes_the_first_boosting_row():
    table = pd.DataFrame({"model": ["RandomForestClassifier"] + ["HistGradientBoostingClassifier"] * 2,
                          "params": ["{'max_features': 'sqrt'}", "{'max_iter': 7}", "{'max_iter': 9}"]})
    assert best_boosting(table)[-1].max_iter == 7
