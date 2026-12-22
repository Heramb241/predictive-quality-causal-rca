import numpy as np
import pandas as pd
import pytest

from secom.baselines import baselines
from secom.metrics import recall_at_flag_rate, summary


def test_recall_at_flag_rate():
    y = [1, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    assert recall_at_flag_rate(y, np.arange(10), 0.1) == 0.5
    assert recall_at_flag_rate(y, -np.arange(10), 0.2) == 0.5
    assert recall_at_flag_rate(y, np.zeros(10), 0.1) == pytest.approx(0.1)


def test_always_pass_scores_the_failure_rate_and_logistic_beats_it_on_a_clear_signal():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.random(400) < 0.1).astype(int)
    X = pd.DataFrame({"signal": y * 3 + rng.normal(size=400), "noise": rng.normal(size=400)})
    scores = {k: summary(y, m.fit(X, y).predict_proba(X)[:, 1]) for k, m in baselines().items()}
    assert scores["always pass"]["pr_auc"] == pytest.approx(y.mean())
    assert scores["logistic regression"]["pr_auc"] > 0.7
