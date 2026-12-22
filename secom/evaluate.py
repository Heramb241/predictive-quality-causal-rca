"""Step 6: score the chosen model on the test set, once. Later steps reuse the saved scores."""
import json

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

from secom.baselines import baselines
from secom.data import REPORTS, load, time_split
from secom.metrics import bootstrap_interval, recall_at_flag_rate, summary, threshold_for_flag_rate
from secom.models import MODEL_FILE

SCORES = REPORTS / "06_test_scores.csv"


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
    for name, m in baselines().items():
        result[name] = summary(yt, m.fit(*parts["train"][:2]).predict_proba(Xt)[:, 1])
    pd.DataFrame({"time": time, "y": yt, "score": score}).to_csv(SCORES, index_label="wafer")
    text = json.dumps(result, indent=2)
    (REPORTS / "06_test_metrics.json").write_text(text)
    print(text)
