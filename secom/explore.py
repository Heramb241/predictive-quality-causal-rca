"""Step 1: missing values, constant features and failure rate per week."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from secom.data import REPORTS, load


def feature_summary(X):
    return pd.DataFrame({"missing_share": X.isna().mean(), "constant": X.nunique() <= 1})


def weekly_failures(y, time):
    """One row per calendar week (starting Monday); weeks without wafers have a NaN rate."""
    weekly = y.groupby(time.dt.to_period("W").dt.start_time).agg(wafers="size", failures="sum").asfreq("7D", fill_value=0)
    weekly["failure_rate"] = weekly["failures"] / weekly["wafers"].where(weekly["wafers"] > 0)
    return weekly.rename_axis("week")


def plot_weekly(weekly, overall, path):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(range(len(weekly)), weekly["failure_rate"] * 100, width=0.7, color="#257de0")
    ax.axhline(overall * 100, color="#666666", lw=1)
    ax.text(8.5, overall * 100, f"overall {overall:.1%}", color="#666666", va="bottom", ha="center")
    for i, row in enumerate(weekly.itertuples()):
        ax.text(i, (row.failure_rate if row.wafers else 0) * 100 + 0.3, f"{row.failures}/{row.wafers}",
                ha="center", fontsize=8, color="#191919", bbox={"fc": "white", "ec": "none", "pad": 0.5})
    ax.set_xticks(range(len(weekly)), weekly.index.strftime("%d %b"))
    ax.set(title="Failure rate per week, 2008 (failures/wafers on each bar)", xlabel="Week starting", ylabel="Failure rate (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    X, y, time = load()
    features, weekly = feature_summary(X), weekly_failures(y, time)
    REPORTS.mkdir(exist_ok=True)
    features.round(4).to_csv(REPORTS / "01_features.csv", index_label="feature")
    weekly.round(4).to_csv(REPORTS / "01_weekly.csv")
    plot_weekly(weekly, y.mean(), REPORTS / "01_failure_rate_per_week.png")
    print(f"{len(X)} wafers, {X.shape[1]} features, {y.sum()} failures ({y.mean():.1%}), {time.min()} to {time.max()}")
    print(f"features with any missing: {(features.missing_share > 0).sum()}, over 50 % missing: {(features.missing_share > .5).sum()}, constant: {features.constant.sum()}")
    print(weekly)
