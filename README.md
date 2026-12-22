# predictive-quality-causal-rca

Part A predicts which semiconductor wafers will fail, using the SECOM data set. Part B shows how to find causes, using a simulated process where the true answer is known.

- [Results](#results)
- [Limits](#limits)
- [Part A: predicting failures](#part-a-predicting-failures)
- [Part B: causes, on a simulated process](#part-b-causes-on-a-simulated-process)

## Results

**Part A, on the SECOM test period (235 wafers, 9 failures):**

| Model | PR-AUC (test) | Recall at 10 % flagged |
|---|---|---|
| Always pass | 0.038 | 0 % |
| Logistic regression | 0.063 | 11 % (1 of 9) |
| Gradient Boosting | 0.063 | 11 % (1 of 9) |
| Random Forest (chosen on validation) | 0.069 | 11 % (1 of 9) |

Flagging 10 % of wafers at random would also catch about 1 of 9, so no model is useful yet.

**Part B, effect of +10 °C melt temperature on the defect rate, in percentage points:**

| Method | Estimate | True value |
|---|---|---|
| Naive regression | +2.6 | -4.0 |
| DoWhy backdoor (linear) | -4.7 | -4.0 |
| Double ML | -4.6 | -4.0 |

The naive answer has the wrong sign. Adjusting for humidity recovers the true direction and roughly the true size.

## Limits

- **Part A gives no physical root cause.** SECOM features are anonymous, so nobody can say what "feature 59" is on the machine.
- **Part B is simulated.** It proves the method, not a finding about a real plant.

## Part A: predicting failures

### Scores in detail

The model is not good enough to use. On the test period it ranks failures about as well as chance.

| | Validation PR-AUC | Test PR-AUC | Test: failures caught when inspecting the top 10 % |
|---|---|---|---|
| Always pass (chance level) | 0.072 | 0.038 | 0 of 9, it flags nothing |
| Logistic regression | 0.068 | 0.063 | 1 of 9 |
| Gradient Boosting | 0.103 | 0.063 | 1 of 9 |
| **Random Forest (chosen on validation)** | **0.119** | **0.069** (95 % interval 0.026 to 0.205) | **1 of 9** (95 % interval 0 to 50 %) |

The test period has only 9 failures in 235 wafers, so every test number is very uncertain. The Random Forest's validation score is optimistic, because the model was the best of 14 candidates there.

With the threshold that flags 10 % of validation wafers, the test confusion matrix is:

| | Flagged | Not flagged |
|---|---|---|
| Failed | 3 | 6 |
| Passed | 38 | 188 |

That threshold flagged 17 % of the test wafers, not 10 %: the scores drift over time.

Accuracy is not reported, because "always pass" already gets about 93 %.

### Why it is weak

The process changed. The failure rate was 10 to 23 % per week until late August 2008 and mostly under 6 % after that.

![Failure rate per week](reports/01_failure_rate_per_week.png)

The model relies most on feature 59. In the training period its median was 10.4 for failed wafers and 1.4 for passed ones. In the validation and test periods that gap is gone.

### What the model uses, not what causes failures

![Top 10 features](reports/07_top_features.png)

SHAP shows which features the model uses. It does **not** show causes. "Feature 59 causes failures" would be a wrong reading: it may only move together with something else that changed, and its link to failures did not last. Finding causes needs a different method, shown in Part B.

Two failed wafers from the test set, one caught and one missed:

![One caught and one missed failure](reports/07_two_wafers.png)

Feature 59 lowers the score of both, although both failed.

### Choosing the threshold by cost

One inspection costs 1 unit and is assumed to find every failure. The threshold is chosen on validation.

| A missed failure costs | Best share to inspect (validation) | Test cost with that threshold | Test cost, inspect nothing | Test cost, inspect all |
|---|---|---|---|---|
| 5 inspections or less | 0 % | same as inspecting nothing | 45 (at 5) | 235 |
| 10 | 19 % | 121 | 90 | 235 |
| 20 | 38 % | 183 | 180 | 235 |
| 50 | 98 % | 234 | 450 | 235 |

![Cost curves](reports/08_cost_curves.png)

The more a miss costs, the lower the threshold. On the test period the model never clearly beats the better of the two simple policies, "inspect nothing" and "inspect all".

### Method

- Split by time: first 70 % of wafers for training, next 15 % for validation, last 15 % for test.
- Drop features with over 50 % missing values or no variance, fill gaps with the median, scale. All of this is in one scikit-learn `Pipeline`, fitted on training rows only (590 features in, 444 kept).
- Class imbalance is handled with `class_weight="balanced"`.
- Models and thresholds are chosen on validation. The chosen model was scored on the test set once and the scores were saved; steps 7 and 8 reuse them. Gradient Boosting was scored on it later, only to fill the comparison table. Nothing was chosen from that number.

### Run Part A

Download SECOM from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/179/secom) and put `secom.data` and `secom_labels.data` in `data/`. The raw data is not committed.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
```

Then run the steps in order with `.venv\Scripts\python -m <module>`:

`secom.explore`, `secom.data`, `secom.preprocess`, `secom.baselines`, `secom.models`, `secom.evaluate`, `secom.explain`, `secom.cost`

`secom.evaluate` stops if `reports/06_test_scores.csv` exists, so the test set is not used again by accident.

## Part B: causes, on a simulated process

SECOM sensors are anonymous, so a causal claim about them cannot be checked. Part B uses a simulated injection moulding process ([src/simulate.py](src/simulate.py)) where the true effects are known. The numbers below show that the method works. They say nothing about SECOM or a real machine.

**Result:** the plain correlation says a hotter melt causes *more* defects. Adjusting for humidity shows the opposite, and matches the truth.

### 1. The causal graph

![Causal graph](reports/b1_dag.png)

Humidity makes the material moist, which causes defects. It also makes operators raise the melt temperature, which prevents some. So humidity must be adjusted for. Shift follows humidity but has no effect.

### 2. The naive answer is wrong

![Defect rate against melt temperature](reports/b2_naive.png)

Hot parts are mostly made on humid days, so heat gets the blame for moisture.

### 3. The adjusted answer

Effect of +10 °C melt temperature on the defect rate, from 20,000 parts:

| Method | Effect (points) | 95 % interval |
|---|---|---|
| Naive regression | +2.6 | +1.7 to +3.5 |
| Linear regression, adjusted for humidity | -4.7 | -5.9 to -3.5 |
| Propensity score weighting | -4.9 | -6.5 to -3.3 |
| Double ML | -4.6 | -5.8 to -3.4 |
| **True effect** | **-4.0** | |

![Estimates against the true effect](reports/b3_estimates.png)

The adjusted estimates are a little too strong in this data set, but the truth is inside every interval. Over 20 other data sets the adjusted regression averages -4.2.

Propensity weighting needs a yes/no treatment, so it compares parts above and below 230 °C and scales the difference to 10 °C.

### 4. Refutation tests

| Test | Expected | Effect before | Effect after | p-value | Passed |
|---|---|---|---|---|---|
| Placebo treatment | becomes 0 | -4.7 | 0.0 | 0.90 | yes |
| Random common cause | stays the same | -4.7 | -4.7 | 0.94 | yes |
| Data subset (80 %) | stays the same | -4.7 | -4.7 | 0.94 | yes |

These tests catch a fragile estimate. They cannot reveal a confounder that is missing from the graph. That still depends on process knowledge.

### 5. Holding pressure matters more on machine B

| Machine | Effect of +10 bar at 600 bar (points) | 95 % interval | True |
|---|---|---|---|
| A | -0.3 | -0.5 to -0.1 | -0.3 |
| B | -1.5 | -1.7 to -1.4 | -1.4 |

![Pressure effect per machine](reports/b5_pressure_by_machine.png)

This is one regression per machine, with a curved pressure effect.

### 6. Can an algorithm find the graph?

![Graph found by the PC algorithm](reports/b6_discovered_graph.png)

Partly. With 20,000 parts the PC algorithm finds all 8 connections and invents none. It cannot tell the direction of the three dashed ones: "humidity drives temperature" and "temperature drives humidity" fit the data equally well. With 5,000 parts or fewer it also misses the link from melt temperature to defects, the one this analysis is about.

### 7. Suggested settings

Settings are limited to 220 to 240 °C and 520 to 680 bar, the range seen in the data. Each is tested on new simulated parts.

| Machine | Policy | Melt temperature | Pressure | Defect rate |
|---|---|---|---|---|
| A | Today | set by operators | varies | 23.9 % |
| A | Naive suggestion | 220 °C | 635 bar | 26.3 % |
| A | **Causal suggestion** | **240 °C** | **640 bar** | **18.2 %** |
| A | True best | 240 °C | 630 bar | 18.2 % |
| B | Today | set by operators | varies | 29.3 % |
| B | Naive suggestion | 220 °C | 655 bar | 26.0 % |
| B | **Causal suggestion** | **240 °C** | **655 bar** | **18.1 %** |
| B | True best | 240 °C | 660 bar | 18.0 % |

240 °C is the upper limit of the allowed range, because the simulated temperature effect is a straight line. On a real machine, too much heat burns the material, so that limit must come from the process.

### Run Part B

EconML needs older library versions than Part A, so Part B has its own environment.

```powershell
python -m venv .venv-causal
.venv-causal\Scripts\python -m pip install -r requirements-causal.txt
.venv-causal\Scripts\python -m pytest
```

Then run the steps with `.venv-causal\Scripts\python -m <module>`:

`src.simulate`, `src.dag`, `src.naive`, `src.estimate`, `src.refute`, `src.machine_effect`, `src.discovery`, `src.prescribe`

## Data source and citation

M. McCann and A. Johnston. "SECOM," UCI Machine Learning Repository, 2008. [Online]. Available: https://doi.org/10.24432/C54305.

The data comes from <https://archive.ics.uci.edu/dataset/179/secom> and is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode). The files in `reports/` are derived from it.
