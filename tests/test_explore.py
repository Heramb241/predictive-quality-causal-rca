import numpy as np
import pandas as pd

from secom.data import load
from secom.explore import feature_summary, weekly_failures


def write(folder, labels):
    (folder / "secom.data").write_text("1 NaN\n2 5\n3 5\n")
    (folder / "secom_labels.data").write_text(labels)


def test_load_reads_day_first_and_sorts_rows_with_their_labels(tmp_path):
    write(tmp_path, '1 "02/10/2008 10:00:00"\n-1 "03/09/2008 10:00:00"\n-1 "01/12/2008 10:00:00"\n')
    X, y, time = load(tmp_path)
    assert list(time.dt.month) == [9, 10, 12]
    assert list(X["f0"]) == [2, 1, 3]
    assert list(y) == [0, 1, 0]


def test_load_rejects_mismatched_files(tmp_path):
    write(tmp_path, '1 "02/10/2008 10:00:00"\n')
    try:
        load(tmp_path)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_feature_summary():
    s = feature_summary(pd.DataFrame({"a": [1, 1, np.nan, 1], "b": [1, 2, 3, 4]}))
    assert list(s["missing_share"]) == [0.25, 0]
    assert list(s["constant"]) == [True, False]


def test_weekly_failures_keeps_empty_weeks():
    time = pd.Series(pd.to_datetime(["2008-07-07", "2008-07-13", "2008-07-21"]))
    w = weekly_failures(pd.Series([1, 0, 0]), time)
    assert list(w["wafers"]) == [2, 0, 1]
    assert w["failure_rate"].iloc[0] == 0.5 and np.isnan(w["failure_rate"].iloc[1])
