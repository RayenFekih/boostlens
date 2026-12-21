# Where each line of the report comes from

No LLM is involved in `diagnose()`. Every line is a sentence written in advance in the code. An `if`
decides whether it appears, and the numbers are filled in.

- **Assumptions:** choices the code had to make, or things it cannot know.
- **Findings:** measured numbers compared with a threshold.

## Assumptions

| Reason (when) | Assumption shown | Code |
|---|---|---|
| `context.time_column` is not set | No time column given, so I used random folds. | `lens.py` |
| `context.group_column` is not set | No group column given, so I assumed rows are independent. | `lens.py` |
| `X_test` is not passed | No test set given, so I locked away N of M rows as one. Your model was trained on them, so it is not scored on them. | `lens.py` |
| No `X_test`, and some rows fit neither side (happens with time **and** group) | Respecting time and groups leaves N rows out of training and test. | `lens.py` |
| Both `time_column` and `group_column` are set | Each validation fold trains on about N and validates on about M of the R remaining rows. | `lens.py` |
| Always: a fitted model does not say which weights it was trained with | I don't know whether the model was trained with sample_weight, so refits use none. | `lens.py` |
| Folds train on less than half of the rows you passed (on average) | Refits train on about N rows, fewer than the M you passed, so the train/validation gap can look larger than your model's. | `lens.py` |
| The model has a `best_iteration` (it used early stopping) | The model used early stopping, so refits train exactly N rounds. | `lens.py` |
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
| `split_columns` | the model uses the time or group column as a feature | `lens.py` |
| `test_set`, shared groups | your `X_test` has a group that is also in `X_train` | `lens.py` |
| `test_set`, time order | your `X_test` starts before `X_train` ends | `lens.py` |

The numbers 0.07, 25%, 0.2, 0.005 and 2% are defaults, tuned on synthetic data only. They, the
number of folds and the test shares are all in `src/boostlens/config.py`. Override them with
`Settings(...)` or `BOOSTLENS_*` environment variables.

## Questions

Only `split_columns` asks one so far: "Will 'column' carry any meaning for the rows you predict on?"
