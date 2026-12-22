"""Step 8: pick the inspection threshold from a cost table. One inspection costs 1 unit.

Assumes an inspection always finds the failure. Thresholds are chosen on validation only.
"""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from secom.data import REPORTS, load, time_split
from secom.evaluate import SCORES
from secom.models import MODEL_FILE

RATIOS = [1, 2, 5, 10, 20, 50, 100]  # cost of a missed failure / cost of an extra inspection


def cost(y, score, threshold, ratio):
    flagged = np.asarray(score) >= threshold
    return int(flagged.sum() + ratio * (np.asarray(y)[~flagged] == 1).sum())


def candidates(score):
    """Every distinct decision: each score as threshold, plus infinity for "inspect nothing"."""
    return np.append(np.unique(score), np.inf)


def best_threshold(y, score, ratio):
    """Cheapest threshold; on a tie the highest one, which inspects fewer wafers."""
    return min(candidates(score)[::-1], key=lambda t: cost(y, score, t, ratio))


if __name__ == "__main__":
    Xv, yv, _ = time_split(*load())["val"]
    val_score = joblib.load(MODEL_FILE).predict_proba(Xv)[:, 1]
    test = pd.read_csv(SCORES)
    rows = []
    for ratio in RATIOS:
        t = best_threshold(yv, val_score, ratio)
        row = {"cost_ratio": ratio, "threshold": t}
        for name, y, score in (("val", yv, val_score), ("test", test["y"], test["score"])):
            row |= {f"{name}_flagged_share": (score >= t).mean(), f"{name}_caught": int(y[score >= t].sum()),
                    f"{name}_cost": cost(y, score, t, ratio), f"{name}_cost_inspect_none": ratio * int(y.sum()),
                    f"{name}_cost_inspect_all": len(y)}
        rows.append(row)
    table = pd.DataFrame(rows).round(3)
    table.to_csv(REPORTS / "08_cost_thresholds.csv", index=False)
    print(table.T.to_string())

    # one panel per ratio because the costs have very different scales
    shown = [5, 10, 20, 50]
    fig, axes = plt.subplots(1, len(shown), figsize=(13, 3.6), sharex=True)
    for ax, ratio in zip(axes, shown):
        ts = candidates(val_score)
        share = [(val_score >= t).mean() * 100 for t in ts]
        t = best_threshold(yv, val_score, ratio)
        best = (val_score >= t).mean() * 100
        ax.plot(share, [cost(yv, val_score, u, ratio) for u in ts], color="#257de0", lw=2)
        ax.plot(best, cost(yv, val_score, t, ratio), "o", ms=9, color="#f47230", mec="white", mew=2, clip_on=False, zorder=3)
        ax.set_title(f"Miss costs {ratio}x an inspection\nbest: inspect {best:.0f} %", fontsize=10)
        ax.set_xlabel("Wafers inspected (%)")
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Total cost on validation (inspections)")
    fig.tight_layout()
    fig.savefig(REPORTS / "08_cost_curves.png", dpi=130)
