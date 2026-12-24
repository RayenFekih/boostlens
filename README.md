# boostlens

A Python library that diagnoses why an XGBoost model underperforms, suggests fixes, tests them and
shows proof.

**Status:** early development. `BoostLens(...)` validates inputs and splits the data, and
`diagnose()` checks for overfitting, underfitting, a wrong number of boosting rounds, leakage,
conflicting labels, class imbalance, shift over time and basic data problems. `suggest()` asks a
language model for ranked experiments and keeps only those that code validates. `apply()` tests
them on the same folds, keeps what beats the noise, and exports the winner as plain Python.
`auto()` repeats that in rounds, within limits on trials, time and cost, and can add features.

## API

```python
from boostlens import BoostLens, Context

# model: a fitted XGBClassifier or XGBRegressor

lens = BoostLens(
    model, X_train, y_train, metric="average_precision",
    context=Context(  # optional
        description="Predict machine failures from sensor readings",
        time_column="timestamp",
        group_column="machine_id",
        priority="recall",
    ),
    llm="gpt-6-luna",  # any model name on an OpenAI-compatible API; see below
)
report = lens.diagnose()          # read-only
plan = lens.suggest()             # ranked experiments
result = lens.apply(plan[:3], invalid=["PWF"])  # test chosen ones; see below
best = lens.auto(budget_trials=50, max_cost_usd=0.5)  # see "Letting it run"
```

## Suggestions from a language model

```bash
pip install "boostlens[llm]"
```

`suggest()` sends a short summary (feature names, your context text, scores, findings; never rows
or the test set) and returns a `Plan` of validated experiments. `suggest(dry_run=True)` returns the
exact request and a rough size, and sends nothing. What is sent and what code refuses is listed in
[docs/suggestions.md](docs/suggestions.md).

Pass the key in one of these ways, first match wins:

1. In code: `llm=OpenAICompatible(model="...", api_key=my_key, base_url="https://...")`
2. Environment variables: `BOOSTLENS_LLM_API_KEY`, `BOOSTLENS_LLM_BASE_URL`, `BOOSTLENS_LLM_MODEL`
   (or the usual `OPENAI_API_KEY` and `OPENAI_BASE_URL`), then `llm="model-name"`
3. A `.env` file in the working directory with the same names (see `.env.example`)
4. Any object with `complete(system, user)` returning a `Completion`, for other providers or tests

Any OpenAI-compatible server works, including a local one such as Ollama. The key never appears in
a repr, a report or an error message.

## Testing the suggestions

`apply()` trains each experiment on the same folds as `diagnose()` and keeps a change only if it
beats the fold noise and a minimum size. Your model and data are never changed. Two kinds of step
are applied first and are not judged by score, because a score cannot say whether they are right:

- constraints you declared in `Context(constraints=Constraints(exclude=[...], max_model_bytes=...))`
- features you confirm are invalid with `invalid=["PWF"]`: a feature `diagnose()` flagged as
  leakage, an identifier, or a split column, and that you answered "no" to ("is it known when you
  predict?"). The score then falls to its honest level and every later experiment is judged from it

```python
result = lens.apply(plan, invalid=["PWF", "TWF", "HDF"])
print(result)               # every step, its numbers and why it was kept or rejected
result.test                 # locked test set: your original setup and the winner, scored once
result.model                # the winner, refit on all development rows
print(result.to_python())   # the winning pipeline as plain Python
```

## Letting it run

`auto()` repeats diagnose, suggest and apply on the best setup so far, and may add features built
from your columns (ratios, products, date parts; computed by code, never by running LLM output).
It stops when a round keeps nothing or a limit is hit. Only you can confirm a leak: pass `invalid=`,
and anything still unanswered is listed on the result.

```python
print(lens.auto(dry_run=True))     # worst-case cost; sends nothing
result = lens.auto(invalid=["PWF", "TWF", "HDF"], max_rounds=3, max_cost_usd=0.5)
print(result)                      # rounds, every step, why it stopped, open questions
```

Describe the problem for better feature ideas:
`Context(description=..., target="1 if the machine failed", feature_descriptions={...})`.
Details: [docs/experiments.md](docs/experiments.md).

## Try it on public data

```bash
uv run python benchmarks/datasets.py ai4i
```

Cases: `ai4i`, `ai4i-clean`, `diabetes`, `diabetes-nogroup`, `bike`, `bike-clean`, `california`.
Data comes from the UCI repository (CC BY 4.0) and scikit-learn, and is downloaded into `data/`. Results are in
[docs/datasets.md](docs/datasets.md); how every line of a report is decided is in
[docs/report-rules.md](docs/report-rules.md).

## How it compares

Against Optuna and FLAML at the same number of trials, on the same folds and locked test set
([docs/evaluation.md](docs/evaluation.md)):

| Case (test set) | Original | boostlens | Best tuner, same trials | Best tuner, 50 trials |
|---|---|---|---|---|
| AI4I without leaks, average precision | 0.769 | **0.841** (6 trials) | 0.777 | 0.793 |
| Diabetes 130, average precision | 0.200 | 0.215 (4 trials) | 0.209 | **0.216** |
| Bike Sharing without leaks, RMSE | 70.4 | 70.4 (2 trials) | 68.7 | **65.0** |
| California housing, RMSE | 0.452 | 0.452 (2 trials) | 0.452 | **0.436** |

boostlens wins where new features matter, matches the tuners on Diabetes with 4 trials instead of
50, and gives up too early where plain tuning helps. On the published AI4I and Bike Sharing data
the tuners score higher by using columns that leak the answer. boostlens asks about those columns
and reports the honest score once you confirm them. Its advice was right on all five planted
problems (leak, too many rounds, imbalance, a ratio feature, nothing to fix).

## Development

Needs [uv](https://docs.astral.sh/uv/). Python 3.11 or newer; development uses 3.12.

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format .
```
