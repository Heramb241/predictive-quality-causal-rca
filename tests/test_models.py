import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from secom.metrics import summary
from secom.models import tune


def make(seed, n=400):
    rng = np.random.default_rng(seed)
    y = pd.Series(rng.random(n) < 0.1).astype(int)
    return pd.DataFrame({"signal": y * 3 + rng.normal(size=n), "noise": rng.normal(size=n)}), y


def test_tune_returns_the_candidate_that_scores_best_on_validation():
    train, val = make(0), make(1)
    grids = {RandomForestClassifier: {"n_estimators": [20]}, HistGradientBoostingClassifier: {"max_iter": [1, 30]}}
    table, best = tune(train, val, grids)
    assert len(table) == 3 and table["pr_auc"].is_monotonic_decreasing
    assert summary(val[1], best.predict_proba(val[0])[:, 1])["pr_auc"] == table["pr_auc"].iloc[0] > 0.6
    assert best[-1].class_weight == "balanced"
