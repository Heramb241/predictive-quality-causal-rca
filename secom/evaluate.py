"""Step 6: score the chosen model on the test set, once. Later steps reuse the saved scores."""
import ast
import json

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, confusion_matrix

from secom.baselines import baselines
from secom.data import REPORTS, load, time_split
from secom.metrics import bootstrap_interval, recall_at_flag_rate, summary, threshold_for_flag_rate
from secom.models import MODEL_FILE
from secom.preprocess import with_preprocessing

SCORES = REPORTS / "06_test_scores.csv"


def best_boosting(table):
    """Unfitted gradient boosting with the settings that scored best on validation (table is sorted best first)."""
    params = table.loc[table["model"] == "HistGradientBoostingClassifier", "params"].iloc[0]
    return with_preprocessing(HistGradientBoostingClassifier(class_weight="balanced", random_state=0, **ast.literal_eval(params)))


def evaluate(y, score, threshold):
    tn, fp, fn, tp = confusion_matrix(y, score >= threshold, labels=[0, 1]).ravel().tolist()
    return {
        **summary(y, score),
        "pr_auc_95": bootstrap_interval(average_precision_score, y, score).tolist(),
        "recall_at_10pct_95": bootstrap_interval(recall_at_flag_rate, y, score).tolist(),
        "threshold": float(threshold),
        "flagged_share": (tp + fp) / len(y),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


if __name__ == "__main__":
    if SCORES.exists():
        raise SystemExit(f"The test set was already used: see {SCORES}. Delete it only to reproduce the same run.")
    parts = time_split(*load())
    (Xv, _, _), (Xt, yt, time) = parts["val"], parts["test"]
    model = joblib.load(MODEL_FILE)
    # the threshold comes from validation, as it would in production
    threshold = threshold_for_flag_rate(model.predict_proba(Xv)[:, 1])
    score = model.predict_proba(Xt)[:, 1]
    result = {"wafers": len(yt), "failures": int(yt.sum()), "model": evaluate(yt, score, threshold)}
    # comparisons only: the model was already chosen on validation
    others = {**baselines(), "gradient boosting": best_boosting(pd.read_csv(REPORTS / "05_models_validation.csv"))}
    for name, m in others.items():
        result[name] = summary(yt, m.fit(*parts["train"][:2]).predict_proba(Xt)[:, 1])
    pd.DataFrame({"time": time, "y": yt, "score": score}).to_csv(SCORES, index_label="wafer")
    text = json.dumps(result, indent=2)
    (REPORTS / "06_test_metrics.json").write_text(text)
    print(text)
