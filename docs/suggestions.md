# Suggestions: what is sent, and what code accepts

`suggest()` asks a language model for experiments. This page lists everything the model receives
and every rule code applies to its answer. The code is in `src/boostlens/advisor.py`.

## What is sent

One request: a fixed system prompt and one JSON summary. Nothing else. The system prompt tells the
model what boostlens is, how the summary fields are produced (cross-validation on refits, score
signs, the no-feature baseline, what each check means, why assumptions limit the evidence), the
XGBoost defaults, and that it should build on the findings instead of repeating them.

| Field | Content | Can be sensitive? |
|---|---|---|
| `task` | "binary classification" or "regression" | no |
| `rows` | number of rows given | no |
| `features` | the model's column names | yes, names can reveal the domain |
| `context` | what you put in `Context`: description, time and group column names, `feature_descriptions`, `priority`, `constraints.keep` and `.exclude`. Empty fields are left out | yes, it is free text you wrote |
| `model_class` | `XGBClassifier` or `XGBRegressor` | no |
| `model_params` | your model's values for the allowed parameters below, when set | no |
| `scores` | metric name; training, validation, validation std and no-feature baseline scores | no |
| `findings` | for each finding: check name, severity, message, evidence numbers and feature names, and the question | names only |
| `assumptions` | the report's assumption sentences | no |

Never sent: rows, cell values, group or category values, the test set, your API key.
A test (`test_summary_holds_no_data_values`) checks that no value of the training data appears.

See the exact request before paying for it: `build_request(...)` prints the text and a rough token
count and sends nothing. Counts are about 4 characters per token; providers count differently and
some add template overhead.

## What the model may answer

```json
{"suggestions": [
  {"kind": "set_params", "reason": "...", "params": {"max_depth": 3}},
  {"kind": "drop_features", "reason": "...", "features": ["name"]},
  {"kind": "advice", "text": "..."}
]}
```

JSON is taken from the first `{` to the last `}`, so prose or code fences around it are ignored.

## Allowed parameters

| Parameter | Type | Range |
|---|---|---|
| `n_estimators` | integer | 10 to 2000 |
| `max_depth` | integer | 1 to 12 |
| `learning_rate` | number | 0.005 to 0.5 |
| `min_child_weight` | number | 0 to 100 |
| `gamma` | number | 0 to 20 |
| `subsample` | number | 0.3 to 1 |
| `colsample_bytree` | number | 0.3 to 1 |
| `reg_alpha` | number | 0 to 100 |
| `reg_lambda` | number | 0 to 100 |
| `scale_pos_weight` | number, classifiers only | 0.1 to 1000 |

Early stopping and everything else are not allowed. Ranges are inclusive. A whole number written
as `300.0` is accepted for an integer parameter; `true` and strings are not numbers.

## Why a proposal is refused

A refused proposal is kept in `Plan.rejected` with its reason. The others are kept.

| Reason shown | Rule |
|---|---|
| `unknown kind '...'` | kind must be `set_params`, `drop_features` or `advice` |
| `a suggestion must be a JSON object` | each item must be an object |
| `set_params needs a non-empty params object` | no parameters given |
| `parameter '...' is not allowed` | not on the allowlist (or `scale_pos_weight` on a regressor) |
| `name=value must be an integer/a number from low to high` | wrong type or outside the range |
| `drop_features needs a non-empty list of feature names` | no names given |
| `unknown feature(s): ...` | not a column the model uses |
| `feature(s) ... must not be dropped` | listed in `constraints.keep`, or is the time or group column |
| `dropping these would leave fewer than half of the features` | at least half must remain |
| `advice needs text` | empty advice |
| `scaling or normalizing features does nothing for tree boosters` | the reason or text suggests scaling, normalizing or standardizing |
| `duplicate of an earlier suggestion` | same kind and content as one already accepted |
| `more than 6 suggestions` | only the first 6 acceptable ones are kept |

Order is the model's ranking.

## When the answer is unusable

If the reply has no JSON object, cannot be parsed, or has no `suggestions` list, code asks once
more, naming the problem. After a second failure it raises `SuggestionError`, which carries the raw
answers (`.answers`) and the tokens spent (`.usage`). A reply that parses but has only refused
items is not an error: it gives an empty plan with the reasons.

## Not yet

Nothing here trains or changes a model. `apply()` (stage 3) will test the accepted experiments.
`BoostLens.suggest()` is wired in stage 2c.
