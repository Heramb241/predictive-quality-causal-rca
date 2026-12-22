"""Step 5: Random Forest and gradient boosting, tuned on validation. The test set is not used here."""
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import ParameterGrid

from secom.data import REPORTS, ROOT, load, time_split
from secom.metrics import summary
from secom.preprocess import with_preprocessing

MODEL_FILE = ROOT / "models" / "best.joblib"

# Small on purpose: validation has 17 failures, so a large search would only fit their noise.
GRIDS = {
    RandomForestClassifier: {"n_estimators": [500], "min_samples_leaf": [1, 5, 15], "max_features": ["sqrt", 0.2], "n_jobs": [-1]},
    HistGradientBoostingClassifier: {"max_iter": [100], "learning_rate": [0.03, 0.1], "max_leaf_nodes": [4, 15], "l2_regularization": [0, 10]},
}


def tune(train, val, grids=GRIDS):
    """Fit every candidate on train, score on val. Return (table sorted best first, best fitted pipeline)."""
    rows, fitted = [], []
    for cls, grid in grids.items():
        for params in ParameterGrid(grid):
            model = with_preprocessing(cls(class_weight="balanced", random_state=0, **params)).fit(*train)
            shown = {k: v for k, v in params.items() if k != "n_jobs"}
            rows.append({"model": cls.__name__, "params": shown, **summary(val[1], model.predict_proba(val[0])[:, 1])})
            fitted.append(model)
    table = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    return table.reset_index(drop=True), fitted[table.index[0]]


if __name__ == "__main__":
    parts = time_split(*load())
    table, best = tune(parts["train"][:2], parts["val"][:2])
    table.round(3).to_csv(REPORTS / "05_models_validation.csv", index=False)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(best, MODEL_FILE)
    print(table.round(3).to_string())
