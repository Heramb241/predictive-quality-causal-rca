import pandas as pd
import pytest

from secom.data import time_split


def frame(n=100):
    return pd.DataFrame({"f0": range(n)}), pd.Series([0] * n), pd.Series(pd.date_range("2008-01-01", periods=n))


def test_split_is_70_15_15_and_never_overlaps_in_time():
    parts = time_split(*frame())
    assert [len(p[1]) for p in parts.values()] == [70, 15, 15]
    assert parts["train"][2].max() < parts["val"][2].min()
    assert parts["val"][2].max() < parts["test"][2].min()
    assert sorted(i for p in parts.values() for i in p[0].index) == list(range(100))


def test_split_rejects_unsorted_rows():
    X, y, time = frame()
    with pytest.raises(ValueError):
        time_split(X, y, time[::-1])
