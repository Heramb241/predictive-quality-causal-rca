"""Metrics for rare failures. Accuracy is left out on purpose: "always pass" already gets about 93 %."""
import numpy as np
from sklearn.metrics import average_precision_score


def recall_at_flag_rate(y, score, rate=0.10):
    """Share of failures caught when the `rate` highest-scored wafers are inspected.

    Tied scores count as inspected in random order, so a constant score gives `rate`.
    """
    y, score = np.asarray(y), np.asarray(score)
    k = round(rate * len(y))
    cutoff = np.sort(score)[-k]
    above, tied = score > cutoff, score == cutoff
    return (y[above].sum() + y[tied].sum() * (k - above.sum()) / tied.sum()) / y.sum()


def summary(y, score):
    return {"pr_auc": average_precision_score(y, score), "recall_at_10pct": recall_at_flag_rate(y, score)}
