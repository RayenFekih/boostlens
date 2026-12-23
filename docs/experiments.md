# Experiments: what `apply()` and `auto()` do, and why they keep a change

`apply()` tests experiments (usually the ones `suggest()` returned) and keeps the ones that help.
No LLM call and no cost: everything runs locally. The code is in `src/boostlens/experiments.py`.

## What it touches

Nothing of yours. It never changes your model or your data. It refits clones of your model on the
same cross-validation folds `diagnose()` uses, and returns a `Result`: every step with its numbers,
the winning setup, a refit winner (`result.model`) and `result.to_python()`.

Refits use the lens's `random_state` when your model has none, so differences are not seed noise.
Early stopping is replaced by fixed rounds, as in `diagnose()`. Both appear in the assumptions, with
"I don't know whether the model was trained with sample_weight, so refits use none".

## One rule, two exceptions

A score can say whether a change helps. It cannot say whether a change is *allowed* or *valid*.
So two kinds of step run first, in this order, and are not judged by score. The baseline is
measured again after each, so everything later is judged against the corrected one.

1. **Constraints** you declared in `Context`.
2. **Corrections** you confirmed with `invalid=[...]`.

Then every experiment, in the plan's order, is judged by the one rule below. Accepted changes stack:
each experiment is compared with the best setup so far.

## Corrections: `invalid`

`apply(plan, invalid=["PWF", "TWF", "HDF"])`. The lens looks up which finding of the last
`diagnose()` flagged each name (running it if there is none), and records it on the trial.

| Finding | Question the report asks | You confirm by |
|---|---|---|
| `leakage` | Is 'X' already known at the moment you make a prediction? | listing X (answer: no) |
| `id_like_columns` | none (the message says X looks like an identifier) | listing X |
| `split_columns` | Will 'X' carry any meaning for the rows you predict on? | listing X (answer: no) |

The feature is removed because you said so, not because the score rises. It usually falls: that is
the honest score. The trial shows it, e.g. `score -0.17 (0.985 to 0.816), 11 to 8 features`.

Errors (a `ValueError`, nothing runs):
- A name no finding flags. The message points to
  `Context(constraints=Constraints(exclude=[...]))`, the place for "never use this". So `invalid`
  is not a back door for arbitrary drops.
- A name in `constraints.keep`: resolve the contradiction in the context.
- The time or group column, unless `diagnose()` raised `split_columns` for it. That only happens
  when the model uses it as a feature. Confirming it removes it from the model's features only;
  the column stays in your data for splitting.
- Nothing would be left of the features.

A plan experiment that drops an already-removed feature is skipped ("already removed"). A drop of a
flagged feature you did *not* confirm is judged by score, so it is rejected if the score falls, and
the reason says: "If X cannot be known when you predict, confirm it with invalid=[...]".

## Constraints supported

| Constraint | Supported | How it is applied |
|---|---|---|
| `keep` | yes | experiments that drop it are refused; naming it in `invalid` is an error |
| `exclude` | yes | removed first, if the model uses it; the trade is recorded |
| `max_model_bytes` | yes | size of the serialized booster (`save_raw`), averaged over folds. A candidate over the limit is rejected. If your model is already over, the first experiment that brings it inside is accepted even at a lower score, and the trade is recorded |
| model speed | no | prediction time is noisy and machine-dependent |
| interpretability | no | no definition to measure yet (a later `max_features` or `max_depth` limit could stand in) |

## The rule for everything else

For each experiment, per fold: `candidate score - best score so far` (higher is better, so errors
work unchanged). It is accepted when the mean difference is larger than both

- `noise_multiplier` (default 1) times the standard deviation of the differences, and
- the minimum size: `min_gain` (0.005), or `min_gain_relative` (2%) of the error for `neg_*`
  metrics.

A tie within noise is not an improvement. Every trial also scores training, so it can say what
happened to the gap. Reasons you will see:

| Situation | Reason text |
|---|---|
| Better than noise and minimum | `validation average_precision 0.816 to 0.825: better by 0.0098, more than the noise 0.0097 and the minimum 0.005` |
| Overfitting fix that lowers validation | `gap fell 0.054 to 0.042, but validation roc_auc fell 0.946 to 0.766` |
| Within noise | `validation did not improve beyond noise (+5.6e-05, noise 0.00032)` |
| Gain smaller than the minimum | `the gain 0.0028 is under the minimum size 0.005` |
| Worse | `validation roc_auc fell 0.946 to 0.822` |
| Constant column dropped | `no effect: the model never splits on a constant column` |
| Over `max_model_bytes` | `the model would be 376,736 bytes, over max_model_bytes 129,206` |
| Refused by the allowlist or `keep` | the same reason `suggest()` gives |
| Skipped | `advice cannot be tested`, `no change: the model already has these values`, `already removed`, `time limit of 900 s reached` |

Every proposal is validated again by `advisor.check_proposal` against the current features, so
experiments you write by hand get the same allowlist, ranges and `keep` protection as LLM ones.

## Trial and result

A `Trial` has `kind` (`constraint`, `correction`, `experiment`), `decision` (`accepted`,
`rejected`, `skipped`), `reason`, the experiment, the finding and question a correction answers,
the parameters and removed features in force afterwards, `before` and `after` measures
(`train`, `validation`, `validation_std`, `gap`, `size`, `features`), the per-fold validation
scores, `gain`, `noise`, `trade` and `seconds`.

`trade` is set when something was accepted without being judged by score or at a lower score. It
reads like `score -0.010 (0.985 to 0.975), 11 to 8 features, model 4.1x smaller`.

A `Result` has the baselines (`original`, `after_constraints`, `after_corrections`), the trials,
the kept `params`, `removed` and `features`, `test`, the assumptions, `model`, `to_dict()` and
`to_python()`.

## The locked test set

Used once, at the end, and never to decide. Your original setup and the winner are refit on the
same development rows and both scored on the test set (`result.test["original"]` and `["final"]`).
Your own model is not scored: when the test set was split from `X_train`, it was trained on those
rows. If your original setup used a leaking feature, its test score looks perfect too; the winner's
is the honest one.

## `to_python()`

Returns the model class, every plain-valued parameter (your model's, plus the kept changes, plus
the seed) and the feature list, ending in `model.fit(X_train[FEATURES], y_train)`. Parameters that
are not plain values (callbacks, early stopping) are left out; the rounds are fixed instead.

## Limits

`max_seconds` (default 900) stops before the next experiment; the rest are skipped. A plan is
capped by `suggest()` at 6 experiments.

## New features

An experiment can add a feature: `ratio`, `difference`, `product` or `sum` of two numeric
features, or a date part (`hour`, `dayofweek`, `weekofyear`, `month`) of the time column. It is
data (`FeatureSpec`), computed by code, and judged by the same rule as any other change. The rules
and refusal reasons are in [suggestions.md](suggestions.md#new-features). In short:

- inputs are the model's own numeric features still in use, so an excluded or confirmed-invalid
  column never feeds a new feature
- a date part needs one full cycle of it in the development rows
- at most `Settings.max_features_added` (5); dropping a new feature removes it
- `result.added` lists them, `result.transform(X)` builds the model's columns for new rows, and
  `to_python()` writes an `add_features(df)` function

## `auto()`

```python
result = lens.auto(invalid=[...], budget_trials=50, max_rounds=3, max_cost_usd=None)
print(lens.auto(dry_run=True))  # worst-case calls, tokens, cost and refits; sends nothing
```

1. Constraints and `invalid` are applied first, as in `apply()`.
2. Each round builds a lens of the best setup so far (same rows, folds and locked test set),
   diagnoses it, and asks the LLM. From round 2 the summary adds `tried`: the changes already
   tested, with decision and gain, so they are not proposed again.
3. The plan is tested with the one rule, against the best so far. Kept changes stack.
4. The loop stops, and `result.stopped` says why: a round kept nothing; `max_rounds`;
   `budget_trials` (experiments trained, skips not counted); `max_seconds`; an unusable answer; or
   before a round whose worst case (two calls of the full `max_tokens`) could pass `max_cost_usd`.
5. The locked test set is scored once, at the end.

`max_cost_usd` defaults to `Settings.auto_max_cost_usd` (0.50). Prices
(`BOOSTLENS_LLM_PRICE_INPUT` and `_OUTPUT`) are read as USD per million tokens, with no conversion;
without prices the cost is counted as 0, the cap cannot stop the run, and an assumption says so.

**Questions only you can answer.** `auto()` never decides a leak. Features `diagnose()` flagged
(leakage, id-like, split column) that you did not list in `invalid` and the final model still uses
are listed in `result.open_questions`, under "Unanswered, so the score may be inflated". A new
feature is not asked about: it is known whenever its inputs are.

**Selection bias.** A loop that tests many changes keeps the lucky ones more often. Measured on
20 clean synthetic datasets with 50 near-neutral candidates each (small parameter changes, and
new features built only from noise columns): 4 of 995 tested were kept (0.4%), each with a gain
just over the 0.005 minimum. Below the 5% we set as the bar, so `auto()` uses the same rule as
`apply()`. 4 of the 20 runs kept one such change: treat a single small gain as a hint, and look at
`result.test`.

## Not in stage 4

- **Duplicate rows and conflicting labels.** Fixing them changes the data, which `apply()` never
  does. A later `dedupe` option would need a rule for which copy to keep, folds and the test set
  rebuilt after deduping (copies spanning train and validation inflate scores), before and after
  scored on the same rows, and the step written into `to_python()`.
- Model speed and interpretability constraints.
- Undo and history: neither `apply()` nor `auto()` changes anything, so there is nothing to undo.
  Every step is in `result.trials`.
- New features that need fitting (group means, target or frequency encoding), single-column
  transforms, and any parameter outside the allowlist.
