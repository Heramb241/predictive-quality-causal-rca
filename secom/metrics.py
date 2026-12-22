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


def threshold_for_flag_rate(score, rate=0.10):
    """Lowest score among the `rate` highest; flag a wafer when its score is >= this."""
    return np.sort(score)[-round(rate * len(score))]


def bootstrap_interval(metric, y, score, n=1000, seed=0):
    """95 % percentile interval from resampled wafers; resamples without failures are skipped."""
    y, score, rng = np.asarray(y), np.asarray(score), np.random.default_rng(seed)
    draws = (rng.integers(0, len(y), len(y)) for _ in range(n))
    return np.percentile([metric(y[i], score[i]) for i in draws if y[i].any()], [2.5, 97.5])
