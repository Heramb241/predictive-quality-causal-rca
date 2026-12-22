"""Step 7: the setting per machine with the lowest estimated defect rate, checked on new simulated parts."""
import numpy as np
import pandas as pd

from src.dag import REPORTS
from src.machine_effect import CENTER, fit_machine
from src.simulate import PRESSURE_BEST, simulate

# Settings to choose from. They stay inside the range seen in the data, where the regression can be trusted.
TEMPS = np.arange(220, 241)  # C
PRESSURES = np.arange(520, 681, 5)  # bar


def suggest(d, machine, adjust="humidity + "):
    """(melt temperature, pressure) with the lowest estimated defect probability."""
    b = fit_machine(d, machine, adjust).params
    x = (PRESSURES - CENTER) / 100
    temp = TEMPS[np.argmin(b["melt_temp"] * TEMPS)]
    pressure = PRESSURES[np.argmin(b["bar100"] * x + b["I(bar100 ** 2)"] * x**2)]
    return int(temp), int(pressure)


def defect_rate(machine, temp=None, pressure=None, n=200_000, seed=1000):
    """Defect rate on new parts, with the settings forced, or as the operators run it today."""
    d = simulate(n, seed, melt_temp=temp, pressure=pressure)
    return d.loc[d["machine"] == machine, "defect"].mean()


def compare_policies(d):
    rows = []
    for machine in "AB":
        policies = {
            "today": (None, None),
            "naive suggestion": suggest(d, machine, adjust=""),
            "causal suggestion": suggest(d, machine),
            "true best": (int(TEMPS[-1]), int(PRESSURE_BEST[machine])),
        }
        rows += [{"machine": machine, "policy": name, "melt_temp": t, "pressure": p, "defect_rate": defect_rate(machine, t, p)}
                 for name, (t, p) in policies.items()]
    return pd.DataFrame(rows).astype({"melt_temp": "Int64", "pressure": "Int64"})


if __name__ == "__main__":
    table = compare_policies(simulate())
    table.round(4).to_csv(REPORTS / "b7_settings.csv", index=False)
    print(table.round(4).to_string(index=False))
