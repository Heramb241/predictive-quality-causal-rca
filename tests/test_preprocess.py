import numpy as np
import pandas as pd

from secom.preprocess import with_preprocessing

nan = np.nan
TRAIN = pd.DataFrame({
    "mostly_missing": [nan, nan, nan, 1.0],
    "half_missing": [nan, nan, 1.0, 3.0],
    "constant": [7.0, 7.0, nan, 7.0],
    "good": [0.0, 2.0, 4.0, nan],
})


def test_drops_mostly_missing_and_constant_features():
    out = with_preprocessing("passthrough").fit_transform(TRAIN)
    assert list(out.columns) == ["half_missing", "good"]
    assert not out.isna().any().any()


def test_new_data_uses_training_statistics_only():
    pipe = with_preprocessing("passthrough").fit(TRAIN)
    new = pd.DataFrame({"mostly_missing": [1.0, 2.0], "half_missing": [nan, 1e6], "constant": [1.0, 2.0], "good": [nan, 1e6]})
    out = pipe.transform(new)
    # training median of "good" is 2, which is also its training mean after imputation, so it scales to 0
    assert out["good"].iloc[0] == 0
    assert list(out.columns) == ["half_missing", "good"]
    pd.testing.assert_frame_equal(out.iloc[:1], pipe.transform(new.iloc[:1]))
