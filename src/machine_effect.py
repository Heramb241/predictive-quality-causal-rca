"""Step 5: effect of holding pressure on machine A and on machine B, from one regression per machine."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.dag import REPORTS
from src.simulate import PRESSURE_BEST, PRESSURE_CURVE, simulate, true_pressure_effect

CENTER = 600  # bar, the average setting


def fit_machine(d, machine, adjust="humidity + "):
    """Defect regression for one machine. bar100 is the pressure in units of 100 bar from CENTER.

    adjust="" leaves humidity out, which gives the naive answer for melt temperature.
    """
    d = d[d["machine"] == machine].assign(bar100=lambda d: (d["pressure"] - CENTER) / 100)
    return smf.ols(f"defect ~ {adjust}melt_temp + cooling_time + bar100 + I(bar100 ** 2)", d).fit(cov_type="HC1")


def pressure_effects(d):
    """Change in defect probability for +10 bar at CENTER, per machine, with a 95 % interval."""
    rows = {}
    for machine in "AB":
        fit = fit_machine(d, machine)
        low, high = fit.conf_int().loc["bar100"] / 10
        rows[machine] = {"effect": fit.params["bar100"] / 10, "low": low, "high": high, "true": true_pressure_effect(machine, CENTER)}
    return pd.DataFrame(rows).T


def plot(d, path):
    pressure = np.linspace(500, 700, 81)
    x = (pressure - CENTER) / 100
    terms = np.column_stack([x, x**2])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, machine in zip(axes, "AB"):
        fit = fit_machine(d, machine)
        names = ["bar100", "I(bar100 ** 2)"]
        estimate = terms @ fit.params[names]
        error = 1.96 * np.sqrt(np.einsum("ij,jk,ik->i", terms, fit.cov_params().loc[names, names], terms))
        best, curve = PRESSURE_BEST[machine], PRESSURE_CURVE[machine]
        true = curve * (((pressure - best) / 100) ** 2 - ((CENTER - best) / 100) ** 2)
        ax.fill_between(pressure, 100 * (estimate - error), 100 * (estimate + error), color="#cce3fd", label="95 % interval")
        ax.plot(pressure, 100 * estimate, color="#257de0", lw=2, label="estimated")
        ax.plot(pressure, 100 * true, color="#191919", lw=1.5, ls="--", label="true")
        ax.set(title=f"Machine {machine}", xlabel="Holding pressure (bar)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"Change in defect rate against {CENTER} bar\n(percentage points)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    d = simulate()
    table = pressure_effects(d)
    table.round(5).to_csv(REPORTS / "b5_pressure_by_machine.csv", index_label="machine")
    print(table.round(5).to_string())
    plot(d, REPORTS / "b5_pressure_by_machine.png")
