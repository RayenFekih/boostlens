# Where each line of the report comes from

What `apply()` does with these findings (confirming a question with `invalid=`) is in
[experiments.md](experiments.md).

No LLM is involved in `diagnose()`. Every line is a sentence written in advance in the code. An `if`
decides whether it appears, and the numbers are filled in.

- **Assumptions:** choices the code had to make, or things it cannot know.
- **Findings:** measured numbers compared with a threshold.

## Assumptions

| Reason (when) | Assumption shown | Code |
|---|---|---|
| Neither `context.time_column` nor `context.group_column` is set | No time column given, so I used random folds. | `lens.py` |
| `context.group_column` is set, `context.time_column` is not | No time column given, so I used folds that keep each `<group column>` together, in random order. | `lens.py` |
| `context.group_column` is not set | No group column given, so I assumed rows are independent. | `lens.py` |
| `X_test` is not passed | No test set given, so I locked away N of M rows as one. Your model was trained on them, so it is not scored on them. | `lens.py` |
| No `X_test`, and some rows fit neither side (happens with time **and** group) | Respecting time and groups leaves N rows out of training and test. | `lens.py` |
| Both `time_column` and `group_column` are set | Each validation fold trains on about N and validates on about M of the R remaining rows. | `lens.py` |
| Always: a fitted model does not say which weights it was trained with | I don't know whether the model was trained with sample_weight, so refits use none. | `lens.py` |
| `context.feature_descriptions` is empty | No feature descriptions given, so feature ideas can only rely on column names. | `lens.py` |
| Folds train on less than half of the rows you passed (on average) | Refits train on about N rows, fewer than the M you passed, so the train/validation gap can look larger than your model's. | `lens.py` |
| The model has a `best_iteration` (it used early stopping) | The model used early stopping, so refits train exactly N rounds. | `lens.py` |
| Neither a time nor a group column is set | Shift between training and validation rows was not checked: without a time or group column the folds are random, so they cannot differ. | `lens.py` |
| A validation fold has fewer groups than `shift_inner_folds` (3) | Shift between training and validation rows was not checked: a validation fold has too few groups to test. | `lens.py` |
| Any setting differs from its default | Settings changed from their defaults: name=value. | `lens.py` |

If `time_column` is set but `group_column` is not (or the reverse), only the missing one is stated.

## Findings

Terms:
- **Gap, score:** averaged over the 5 folds. Higher is better, so errors count as negative.
- **Noise:** the standard deviation of that same number across folds.
- **Error metric:** any `neg_*` metric, such as RMSE or log loss.

| Check | Reported when | Code |
|---|---|---|
| `overfitting` | training minus validation is above the noise **and** above 0.07 (error metrics: 25% of the validation error) | `diagnostics.py` |
| `underfitting` | skill on the training data is below 0.2 by more than the noise. Skill = (training − guess) / (perfect − guess), where the guess ignores the features | `diagnostics.py` |
| `boosting_rounds`, too many | the best round beats the last one by more than the noise **and** 0.005 (error metrics: 2%) | `diagnostics.py` |
| `boosting_rounds`, too few | not "too many", and the last fifth of the rounds still gained more than the noise **and** 0.005 (2%) | `diagnostics.py` |
| `leakage`, one feature | a small model on that feature alone reaches AUC 0.98 (regression: R² 0.95) in validation | `diagnostics.py` |
| `leakage`, whole model | no single feature does, but your model reaches AUC 0.99 (R² 0.98). It names the features whose shuffling costs the most score | `diagnostics.py` |
| `leakage`, dominance | neither of the above, the model beats the guess on every fold, and one feature has 80% or more of the SHAP contributions | `diagnostics.py` |
| `conflicting_labels` | more than 1% of rows have identical features but different labels (regression: targets more than 1 standard deviation apart) | `diagnostics.py` |
| `constant_columns` | a feature has a single value | `diagnostics.py` |
| `duplicate_rows` | more than 1% of rows repeat another row in every column, target included | `diagnostics.py` |
| `id_like_columns` | a feature without decimals is distinct on 95% or more of rows | `diagnostics.py` |
| `excluded_features` | the model uses a feature listed in `constraints.exclude` | `diagnostics.py` |
| `imbalance`, rare class | the rarer class is under 10% of rows (classification only; severity info) | `diagnostics.py` |
| `imbalance`, accuracy | the above, and the metric is `accuracy` | `diagnostics.py` |
| `imbalance`, small folds | a validation fold holds fewer than 20 rows of the rarer class | `diagnostics.py` |
| `shift` | a small model tells training rows from validation rows with an AUC above the noise **and** 0.55. Only with a time or group column. It names the features whose value distributions differ most (KS distance for numbers, total variation for categories) | `diagnostics.py` |
| `split_columns` | the model uses the time or group column as a feature | `lens.py` |
| `test_set`, shared groups | your `X_test` has a group that is also in `X_train` | `lens.py` |
| `test_set`, time order | your `X_test` starts before `X_train` ends | `lens.py` |

The numbers 0.07, 25%, 0.2, 0.005 and 2% are defaults, tuned on synthetic data only. They, the
number of folds and the test shares are all in `src/boostlens/config.py`. Override them with
`Settings(...)` or `BOOSTLENS_*` environment variables.

## Questions

| Check | Question |
|---|---|
| `leakage` | Is 'feature' already known at the moment you make a prediction? (whole model: "Are 'a', 'b', 'c' all known...") |
| `shift` | Do you expect 'a', 'b' to keep changing like this by time (or groups)? |
| `split_columns` | Will 'column' carry any meaning for the rows you predict on? |

The leakage checks always use AUC or R², whatever metric you chose.
