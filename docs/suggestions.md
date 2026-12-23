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
| `context` | what you put in `Context`: description, `target` (what the target means), time and group column names, `feature_descriptions`, `priority`, `constraints.keep` and `.exclude`. Empty fields are left out | yes, it is free text you wrote |
| `feature_types` | which of the model's features are numeric and which categorical, and (in `auto()`) which are new | names only |
| `tried` | `auto()` rounds after the first: up to 15 changes already tested, each with its decision and gain (or the rule that refused it) | names only |
| `dateparts_allowed` | the date parts a new feature may take from the time column (only when it holds datetimes) | no |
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
  {"kind": "add_feature", "reason": "...", "op": "ratio", "inputs": ["a", "b"]},
  {"kind": "add_feature", "reason": "...", "op": "datepart", "inputs": ["time"], "part": "hour"},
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

## New features

The model names an operation and its inputs; code computes the column and names it
(`src/boostlens/features.py`). No code from the model is ever run.

| `op` | Inputs | New column | Name |
|---|---|---|---|
| `ratio` | two numeric features | a / b, NaN where b is 0 | `a_per_b` |
| `difference` | two numeric features | a - b | `a_minus_b` |
| `product` | two numeric features | a * b | `a_times_b` (inputs sorted) |
| `sum` | two numeric features | a + b | `a_plus_b` (inputs sorted) |
| `datepart` | the time column | `hour`, `dayofweek`, `weekofyear` or `month` | `time_hour`, ... |

No single-column transforms: trees ignore any monotone change of one column. A date part is allowed
only if the development rows cover one full cycle of it (a day for `hour`, a week for `dayofweek`, a
year for `weekofyear` and `month`); otherwise time-based validation would score values the training
rows never held. `year` never repeats, so it is not offered. The prompt asks for a new feature only
when the description, `target` or `feature_descriptions` give a domain reason for it.

## Why a proposal is refused

A refused proposal is kept in `Plan.rejected` with its reason. The others are kept.

| Reason shown | Rule |
|---|---|
| `unknown kind '...'` | kind must be `set_params`, `drop_features`, `add_feature` or `advice` |
| `a suggestion must be a JSON object` | each item must be an object |
| `set_params needs a non-empty params object` | no parameters given |
| `parameter '...' is not allowed` | not on the allowlist (or `scale_pos_weight` on a regressor) |
| `name=value must be an integer/a number from low to high` | wrong type or outside the range |
| `drop_features needs a non-empty list of feature names` | no names given |
| `unknown feature(s): ...` | not a column the model uses |
| `feature(s) ... must not be dropped` | listed in `constraints.keep`, or is the time or group column |
| `dropping these would leave fewer than half of the features` | at least half must remain |
| `unknown operation ...`, `unknown date part ...` | not in the tables above |
| `'x' is not numeric` | a categorical input to a two-column operation |
| `'x' is not a current feature of the model` | inputs must be the model's own numeric features, still in use: excluded and confirmed-invalid ones never feed a new feature |
| `... needs two different input columns` | two inputs, not the same one twice |
| `datepart needs context.time_column, holding datetimes` / `datepart takes only the time column` | date parts come only from the time column |
| `the rows cover N days, less than one full cycle of ...` | the cycle rule above |
| `'name' is already added` / `a column named 'name' already exists` | duplicates (also with swapped inputs of `product` or `sum`) and clashes |
| `at most 5 new features` | `Settings(max_features_added=...)` |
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
