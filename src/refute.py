"""Step 4: try to break the regression estimate with DoWhy's refutation tests.

They catch a fragile estimate. They cannot tell whether a confounder is missing from the graph.
"""
import numpy as np
import pandas as pd

from src.dag import REPORTS
from src.estimate import fit_regression
from src.simulate import simulate

TESTS = {  # name: (what a sound estimate should do, options)
    "placebo_treatment_refuter": ("effect becomes 0", {"placebo_type": "permute"}),
    "random_common_cause": ("effect stays the same", {}),
    "data_subset_refuter": ("effect stays the same", {"subset_fraction": 0.8}),
}


def refute(d, simulations=100):
    """One row per test. It passes when the new effects are consistent with what is expected (p > 0.05)."""
    model, estimand, result = fit_regression(d)
    rows = {}
    for name, (expected, options) in TESTS.items():
        # a RandomState, not a number: with a number the subset test draws the same subset every time
        r = model.refute_estimate(estimand, result, method_name=name, num_simulations=simulations,
                                  random_state=np.random.RandomState(0), **options)
        rows[name] = {"expected": expected, "effect": r.estimated_effect, "new_effect": r.new_effect,
                      "p_value": float(r.refutation_result["p_value"])}
    table = pd.DataFrame(rows).T
    return table.assign(passed=table["p_value"] > 0.05)


if __name__ == "__main__":
    table = refute(simulate())
    table[["effect", "new_effect", "p_value"]] = table[["effect", "new_effect", "p_value"]].astype(float).round(4)
    table.to_csv(REPORTS / "b4_refutation.csv", index_label="test")
    print(table.to_string())
