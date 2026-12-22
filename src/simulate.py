"""Simulated injection moulding with known causes, so an estimated effect can be checked against the truth.

Humidity is the confounder: it makes the material moist (more defects) and makes operators raise the
melt temperature (fewer defects). Shift follows humidity but has no effect.
"""
import numpy as np
import pandas as pd

N, SEED = 20_000, 0

# True effects on the defect probability
BASE = 0.22
TEMP_PER_C = -0.004  # +10 C lowers the defect probability by 4 points
MOISTURE_PER_PCT = 2.4  # +0.1 % moisture raises it by 24 points
COOLING_PER_S = -0.01  # +1 s lowers it by 1 point
PRESSURE_BEST = {"A": 630.0, "B": 660.0}  # bar
PRESSURE_CURVE = {"A": 0.05, "B": 0.12}  # added defects 100 bar away from the best pressure


def defect_probability(d):
    """True defect probability of each part."""
    best, curve = d["machine"].map(PRESSURE_BEST), d["machine"].map(PRESSURE_CURVE)
    p = (BASE
         + TEMP_PER_C * (d["melt_temp"] - 230)
         + MOISTURE_PER_PCT * (d["moisture"] - 0.15)
         + COOLING_PER_S * (d["cooling_time"] - 20)
         + curve * ((d["pressure"] - best) / 100) ** 2)
    return p.clip(0, 1)


def simulate(n=N, seed=SEED, melt_temp=None, pressure=None):
    """Simulate n parts. Giving melt_temp or pressure forces that setting, as an experiment would."""
    rng = np.random.default_rng(seed)
    humidity = rng.normal(50, 10, n).clip(20, 80)  # %
    d = pd.DataFrame({
        "humidity": humidity,
        "moisture": 0.15 + 0.003 * (humidity - 50) + rng.normal(0, 0.01, n),  # %
        "melt_temp": 230 + 0.5 * (humidity - 50) + rng.normal(0, 5, n),  # C, operators react to humidity
        "pressure": rng.normal(600, 50, n),  # bar
        "cooling_time": rng.normal(20, 3, n),  # s
        "machine": rng.choice(["A", "B"], n),
        "shift": np.where(rng.random(n) < 1 / (1 + np.exp(-(humidity - 50) / 10)), "night", "day"),
    })
    u = rng.random(n)  # drawn before the settings are forced, so runs with one seed differ only by the setting
    if melt_temp is not None:
        d["melt_temp"] = melt_temp
    if pressure is not None:
        d["pressure"] = pressure
    d["defect"] = (u < defect_probability(d)).astype(int)
    return d


def true_temp_effect():
    """True change in defect probability for +10 C melt temperature."""
    return 10 * TEMP_PER_C


def true_pressure_effect(machine, at):
    """True change in defect probability per +10 bar, at pressure `at`."""
    return 10 * 2 * PRESSURE_CURVE[machine] * (at - PRESSURE_BEST[machine]) / 100**2


if __name__ == "__main__":
    d = simulate()
    p = defect_probability(d)
    print(d.describe().round(3).to_string())
    print(d.groupby("machine")["defect"].mean())
    print("share of probabilities cut off at 0 or 1:", ((p == 0) | (p == 1)).mean())
