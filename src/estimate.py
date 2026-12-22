"""Step 3: the effect of +10 C melt temperature on defects, adjusted for humidity, against the true value."""
import logging
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from dowhy import CausalModel
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import DataConversionWarning

from src.dag import REPORTS, graph
from src.naive import naive_effect
from src.simulate import N, simulate, true_temp_effect

for category in (FutureWarning, DeprecationWarning, DataConversionWarning):
    warnings.filterwarnings("ignore", category=category)
logging.getLogger("dowhy").setLevel(logging.ERROR)

# without the empty list DoWhy adds every other cause of defects as an interaction with temperature
PER_10C = {"control_value": 0, "treatment_value": 10, "effect_modifiers": []}


def identify(d):
    """DoWhy model and estimand, adjusting for humidity."""
    d = d.assign(machine=(d["machine"] == "B").astype(int), shift=(d["shift"] == "night").astype(int))
    model = CausalModel(d, treatment="melt_temp", outcome="defect", graph=graph())
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    # humidity and moisture are both valid, and DoWhy picks one at random in each run
    if ["humidity"] not in estimand.backdoor_variables.values():
        raise ValueError("humidity alone does not close the backdoor paths of this graph")
    estimand.set_backdoor_variables(["humidity"], key="backdoor")
    estimand.default_backdoor_id = "backdoor"
    return model, estimand


def fit_regression(d):
    model, estimand = identify(d)
    return model, estimand, model.estimate_effect(estimand, "backdoor.linear_regression", **PER_10C)


def linear_regression(d):
    _, _, result = fit_regression(d)
    # read the interval from the fitted regression: DoWhy's own method bootstraps for minutes
    low, high = np.asarray(result.estimator.model.conf_int())[1] * 10
    return result.value, low, high


def double_ml(d):
    model, estimand = identify(d)
    nuisance = {"model_y": HistGradientBoostingRegressor(max_iter=50), "model_t": HistGradientBoostingRegressor(max_iter=50)}
    result = model.estimate_effect(estimand, "backdoor.econml.dml.LinearDML", **PER_10C, method_params={
        "init_params": {**nuisance, "cv": 3, "random_state": 0}, "fit_params": {}})
    low, high = result.estimator.estimator.effect_interval(T0=0, T1=10)
    return result.value, float(low.squeeze()), float(high.squeeze())


def hot_against_cold(d, outcome):
    """Mean difference in `outcome` between hot (above 230 C) and cold parts, weighted by propensity."""
    g = nx.DiGraph([("humidity", "hot"), ("humidity", outcome), ("hot", outcome)])
    d = d[["humidity", outcome]].assign(hot=d["melt_temp"] > 230)
    model = CausalModel(d, treatment="hot", outcome=outcome, graph=g)
    return model.estimate_effect(model.identify_effect(proceed_when_unidentifiable=True), "backdoor.propensity_score_weighting",
                                 method_params={"weighting_scheme": "ips_normalized_weight"}).value


def propensity_weighting(d, draws=100):
    """Weighting needs a yes/no treatment, so scale hot against cold to 10 C by the same contrast in temperature."""
    def effect(d):
        return 10 * hot_against_cold(d, "defect") / hot_against_cold(d, "melt_temp")

    boot = [effect(d.sample(frac=1, replace=True, random_state=i).reset_index(drop=True)) for i in range(draws)]
    return effect(d), *np.percentile(boot, [2.5, 97.5])


METHODS = {"naive": naive_effect, "linear regression": linear_regression,
           "propensity weighting": propensity_weighting, "double ML": double_ml}


def plot(table, path):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    rows = table[::-1] * 100
    colors = ["#f47230" if name == "naive" else "#257de0" for name in rows.index]
    ax.hlines(rows.index, rows["low"], rows["high"], color=colors, lw=2)
    ax.scatter(rows["effect"], rows.index, color=colors, s=60, zorder=3)
    ax.axvline(0, color="#cccccc", lw=1)
    ax.axvline(true_temp_effect() * 100, color="#191919", lw=1.5, ls="--")
    ax.annotate("true effect", (true_temp_effect() * 100, 1), xycoords=("data", "axes fraction"), xytext=(4, -2),
                textcoords="offset points", va="top")
    ax.margins(y=0.25)
    ax.set(title="Effect of +10 °C melt temperature, with 95 % intervals", xlabel="Change in defect rate (percentage points)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    d = simulate()
    print("adjusting for:", identify(d)[1].get_backdoor_variables())
    table = pd.DataFrame({name: method(d) for name, method in METHODS.items()}, index=["effect", "low", "high"]).T
    # one data set can be off by luck, so repeat the fast methods on 20 others
    others = [simulate(N, seed) for seed in range(1, 21)]
    table["mean_of_20_data_sets"] = pd.Series({n: np.mean([METHODS[n](o)[0] for o in others]) for n in ("naive", "linear regression")})
    table["true"] = true_temp_effect()
    table.round(4).to_csv(REPORTS / "b3_estimates.csv", index_label="method")
    print(table.round(4).to_string())
    plot(table, REPORTS / "b3_estimates.png")
