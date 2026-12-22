"""Step 2: the naive answer, defect against melt temperature with nothing adjusted for."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf

from src.dag import REPORTS
from src.simulate import simulate, true_temp_effect


def naive_effect(d):
    """(change in defect probability per +10 C, low, high) from a plain regression."""
    fit = smf.ols("defect ~ melt_temp", d).fit(cov_type="HC1")
    low, high = fit.conf_int().loc["melt_temp"]
    return 10 * fit.params["melt_temp"], 10 * low, 10 * high


def plot(d, path):
    """Defect rate against temperature: all parts together, then within bands of similar humidity."""
    d = d.assign(temp=(d["melt_temp"] / 5).round() * 5,
                 band=pd.qcut(d["humidity"], 3, labels=["dry days", "normal days", "humid days"]))
    lines = {"all parts": (d, "#f47230", 3)}
    for (band, part), color in zip(d.groupby("band", observed=True), ["#84b9f3", "#338ced", "#0e3d7e"]):
        lines[band] = (part, color, 2)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, (part, color, width) in lines.items():
        rate = part.groupby("temp")["defect"].agg(["mean", "size"]).query("size >= 200")["mean"] * 100
        ax.plot(rate.index, rate, color=color, lw=width, marker="o", ms=5, label=name)
    ax.set(title="Hotter looks worse overall, but is better at similar humidity", xlabel="Melt temperature (°C)", ylabel="Defect rate (%)")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    d = simulate()
    effect, low, high = naive_effect(d)
    print(f"correlation of melt temperature and defect: {d['melt_temp'].corr(d['defect']):+.3f}")
    print(f"naive effect of +10 C: {effect:+.4f} (95 % interval {low:+.4f} to {high:+.4f}), true: {true_temp_effect():+.4f}")
    plot(d, REPORTS / "b2_naive.png")
