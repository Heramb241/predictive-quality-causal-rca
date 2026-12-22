"""Load SECOM: 1,567 wafers, 590 anonymous sensors, 1 = failed wafer."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def load(folder=ROOT / "data"):
    """Return (X, y, time), sorted by time. y is 1 for a failure, 0 for a pass."""
    X = pd.read_csv(Path(folder) / "secom.data", sep=" ", header=None).add_prefix("f")
    labels = pd.read_csv(Path(folder) / "secom_labels.data", sep=" ", header=None, names=["y", "time"])
    if len(X) != len(labels):
        raise ValueError(f"{len(X)} sensor rows but {len(labels)} labels")
    time = pd.to_datetime(labels["time"], format="%d/%m/%Y %H:%M:%S").sort_values(kind="stable")
    order = time.index
    y = (labels["y"].loc[order] == 1).astype(int)
    return X.loc[order].reset_index(drop=True), y.reset_index(drop=True), time.reset_index(drop=True)


def time_split(X, y, time, train=0.70, val=0.15):
    """Split rows already sorted by time into {"train", "val", "test"}: (X, y, time)."""
    if not time.is_monotonic_increasing:
        raise ValueError("rows must be sorted by time")
    a, b = round(len(X) * train), round(len(X) * (train + val))
    return {name: (X.iloc[s], y.iloc[s], time.iloc[s])
            for name, s in {"train": slice(a), "val": slice(a, b), "test": slice(b, None)}.items()}


if __name__ == "__main__":
    for name, (_, y, time) in time_split(*load()).items():
        print(f"{name:5} {len(y):4} wafers, {y.sum():2} failures ({y.mean():.1%}), {time.min()} to {time.max()}")
