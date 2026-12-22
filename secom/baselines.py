"""Step 4: "always pass" and logistic regression, scored on validation."""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from secom.data import REPORTS, load, time_split
from secom.metrics import summary
from secom.preprocess import with_preprocessing


def baselines():
    return {
        "always pass": with_preprocessing(DummyClassifier(strategy="constant", constant=0)),
        "logistic regression": with_preprocessing(LogisticRegression(class_weight="balanced", max_iter=5000)),
    }


if __name__ == "__main__":
    parts = time_split(*load())
    (X, y, _), (Xv, yv, _) = parts["train"], parts["val"]
    rows = {name: summary(yv, m.fit(X, y).predict_proba(Xv)[:, 1]) for name, m in baselines().items()}
    table = pd.DataFrame(rows).T.round(3).rename_axis("model")
    table.to_csv(REPORTS / "04_baselines_validation.csv")
    print(table)
