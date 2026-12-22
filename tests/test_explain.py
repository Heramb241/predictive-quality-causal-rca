import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from secom.explain import pick_wafers, shap_values
from secom.preprocess import with_preprocessing


@pytest.mark.parametrize("model", [RandomForestClassifier(20, random_state=0), HistGradientBoostingClassifier(max_iter=20)])
def test_shap_finds_the_signal_and_its_direction(model):
    rng = np.random.default_rng(0)
    y = pd.Series(rng.random(300) < 0.3).astype(int)
    X = pd.DataFrame({"constant": 1.0, "noise": rng.normal(size=300), "signal": y * 3 + rng.normal(size=300)})
    values = shap_values(with_preprocessing(model).fit(X, y), X)
    assert list(values.columns) == ["noise", "signal"]
    assert values.abs().mean().idxmax() == "signal"
    assert values.loc[y == 1, "signal"].mean() > 0 > values.loc[y == 0, "signal"].mean()


def test_pick_wafers_only_looks_at_failures():
    y = pd.Series([1, 1, 1, 0, 0], index=range(10, 15))
    score = pd.Series([0.6, 0.8, 0.2, 0.99, 0.01], index=y.index)
    assert pick_wafers(y, score, 0.5) == (11, 12)
