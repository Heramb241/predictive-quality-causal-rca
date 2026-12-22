"""Step 7: SHAP values. They show what the model uses, not what causes failures."""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from secom.data import REPORTS, load, time_split
from secom.evaluate import SCORES
from secom.models import MODEL_FILE


def shap_values(pipeline, X):
    """SHAP values for the failure class, one column per feature the model received."""
    Z = pipeline[:-1].transform(X)
    values = np.asarray(shap.TreeExplainer(pipeline[-1]).shap_values(Z))
    if values.ndim == 3:  # Random Forest returns one layer per class, boosting only the failure class
        values = values[:, :, 1]
    return pd.DataFrame(values, index=X.index, columns=Z.columns)


def pick_wafers(y, score, threshold):
    """The caught failure with the highest score and the missed failure with the lowest."""
    failed = score[y == 1]
    return failed[failed >= threshold].idxmax(), failed[failed < threshold].idxmin()


def barh(ax, values, labels, title, xlabel):
    values = values[::-1]
    ax.barh(range(len(values)), values, height=0.65, color=np.where(values > 0, "#ec4647", "#257de0"))
    ax.axvline(0, color="#666666", lw=0.8)
    ax.set_yticks(range(len(values)), labels[::-1])
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)


if __name__ == "__main__":
    X, y, _ = time_split(*load())["test"]
    score = pd.read_csv(SCORES, index_col="wafer")["score"]
    threshold = json.loads((REPORTS / "06_test_metrics.json").read_text())["model"]["threshold"]
    values = shap_values(joblib.load(MODEL_FILE), X)

    top = values.abs().mean().nlargest(10)
    top.round(5).to_csv(REPORTS / "07_top_features.csv", index_label="feature", header=["mean_abs_shap"])
    fig, ax = plt.subplots(figsize=(7, 4))
    barh(ax, top.to_numpy(), list(top.index), "Features the model uses most (not causes)", "Mean |SHAP value| on test wafers")
    for bar in ax.patches:
        bar.set_color("#257de0")
    fig.tight_layout()
    fig.savefig(REPORTS / "07_top_features.png", dpi=130)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    for ax, name, wafer in zip(axes, ("Caught", "Missed"), pick_wafers(y, score, threshold)):
        row = values.loc[wafer]
        row = row[row.abs().nlargest(10).index]
        labels = [f"{f} = {X.loc[wafer, f]:.4g}" for f in row.index]
        barh(ax, row.to_numpy(), labels, f"{name} failure: wafer {wafer}, score {score[wafer]:.2f} (threshold {threshold:.2f})",
             "SHAP value (red raises the score, blue lowers it)")
        print(name, wafer, round(score[wafer], 3), row.round(4).to_dict())
    fig.tight_layout()
    fig.savefig(REPORTS / "07_two_wafers.png", dpi=130)
    print(top.round(5))
