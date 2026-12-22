# predictive-quality-causal-rca

Part A predicts which semiconductor wafers will fail, using the SECOM data set. Part B (not started) will look for causes.

## Result

The model is not good enough to use. On the test period it ranks failures about as well as chance.

| | Validation PR-AUC | Test PR-AUC | Test: failures caught when inspecting the top 10 % |
|---|---|---|---|
| Always pass (chance level) | 0.072 | 0.038 | 10 % expected from random picks |
| Logistic regression | 0.068 | 0.063 | 1 of 9 |
| **Random Forest (chosen on validation)** | **0.119** | **0.069** (95 % interval 0.026 to 0.205) | **1 of 9** (95 % interval 0 to 50 %) |

The test period has only 9 failures in 235 wafers, so every test number is very uncertain. The validation score is optimistic, because the model was the best of 14 candidates there.

With the threshold that flags 10 % of validation wafers, the test confusion matrix is:

| | Flagged | Not flagged |
|---|---|---|
| Failed | 3 | 6 |
| Passed | 38 | 188 |

That threshold flagged 17 % of the test wafers, not 10 %: the scores drift over time.

Accuracy is not reported, because "always pass" already gets about 93 %.

## Why it is weak

The process changed. The failure rate was 10 to 23 % per week until late August 2008 and mostly under 6 % after that.

![Failure rate per week](reports/01_failure_rate_per_week.png)

The model relies most on feature 59. In the training period its median was 10.4 for failed wafers and 1.4 for passed ones. In the validation and test periods that gap is gone.

## What the model uses, not what causes failures

![Top 10 features](reports/07_top_features.png)

SHAP shows which features the model uses. It does **not** show causes. "Feature 59 causes failures" would be a wrong reading: it may only move together with something else that changed, and its link to failures did not last. Finding causes is the job of Part B.

Two failed wafers from the test set, one caught and one missed:

![One caught and one missed failure](reports/07_two_wafers.png)

Feature 59 lowers the score of both, although both failed.

## Choosing the threshold by cost

One inspection costs 1 unit and is assumed to find every failure. The threshold is chosen on validation.

| A missed failure costs | Best share to inspect (validation) | Test cost with that threshold | Test cost, inspect nothing | Test cost, inspect all |
|---|---|---|---|---|
| 5 inspections or less | 0 % | same as inspecting nothing | 45 (at 5) | 235 |
| 10 | 19 % | 121 | 90 | 235 |
| 20 | 38 % | 183 | 180 | 235 |
| 50 | 98 % | 234 | 450 | 235 |

![Cost curves](reports/08_cost_curves.png)

The more a miss costs, the lower the threshold. On the test period the model never clearly beats the better of the two simple policies, "inspect nothing" and "inspect all".

## Method

- Split by time: first 70 % of wafers for training, next 15 % for validation, last 15 % for test.
- Drop features with over 50 % missing values or no variance, fill gaps with the median, scale. All of this is in one scikit-learn `Pipeline`, fitted on training rows only (590 features in, 444 kept).
- Class imbalance is handled with `class_weight="balanced"`.
- Models and thresholds are chosen on validation. The test set was scored once and the scores were saved; steps 7 and 8 reuse them.

## Run it

Download SECOM from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/179/secom) and put `secom.data` and `secom_labels.data` in `data/`. The raw data is not committed.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
```

Then run the steps in order with `.venv\Scripts\python -m <module>`:

`secom.explore`, `secom.data`, `secom.preprocess`, `secom.baselines`, `secom.models`, `secom.evaluate`, `secom.explain`, `secom.cost`

`secom.evaluate` stops if `reports/06_test_scores.csv` exists, so the test set is not used again by accident.

## Data source and citation

M. McCann and A. Johnston. "SECOM," UCI Machine Learning Repository, 2008. [Online]. Available: https://doi.org/10.24432/C54305.

The data comes from <https://archive.ics.uci.edu/dataset/179/secom> and is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode). The files in `reports/` are derived from it.
