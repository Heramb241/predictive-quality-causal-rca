"""Step 3: one Pipeline for all models, so every statistic is learned from training rows only."""
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

from secom.data import load, time_split


class DropMostlyMissing(SelectorMixin, BaseEstimator):
    """Drop features whose missing share in the fitted data is above max_missing."""

    def __init__(self, max_missing=0.5):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        X = validate_data(self, X, ensure_all_finite="allow-nan", dtype=float)
        self.missing_share_ = (X != X).mean(axis=0)
        return self

    def _get_support_mask(self):
        check_is_fitted(self)
        return self.missing_share_ <= self.max_missing

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags


def with_preprocessing(model):
    return make_pipeline(DropMostlyMissing(), VarianceThreshold(), SimpleImputer(strategy="median"),
                         StandardScaler(), model).set_output(transform="pandas")


if __name__ == "__main__":
    X, y, _ = time_split(*load())["train"]
    print(f"{X.shape[1]} features in, {with_preprocessing('passthrough').fit_transform(X, y).shape[1]} kept")
