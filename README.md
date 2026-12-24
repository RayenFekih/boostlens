<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo.svg" alt="boostlens" width="360">
  </picture>
</p>

<p align="center">
  <b>Find out why your XGBoost model underperforms, test the fixes, and keep only what is proven.</b>
</p>

<p align="center">
  <a href="https://github.com/RayenFekih/boostlens/actions/workflows/ci.yml"><img src="https://github.com/RayenFekih/boostlens/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/XGBoost-classifier%20%7C%20regressor-0e7c86" alt="XGBoost classifier or regressor">
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
</p>

<p align="center">
  <img src="docs/assets/demo.gif" alt="boostlens on AI4I: diagnose finds a leak, you confirm it, the LLM suggests experiments, apply keeps the two that beat the noise, and the winner exports as plain Python" width="860">
</p>

Auto-tuners search for a higher score. boostlens first asks whether the score can be trusted, then
tests each fix against the noise of your own cross-validation:

- **Diagnose with rules, not guesses.** Overfitting, underfitting, too many boosting rounds,
  leakage, conflicting labels, imbalance, shift over time and data basics, each a plain check
  with its evidence.
- **Ask, don't assume.** When a feature looks too good, it asks you whether it is known at
  prediction time. Only you can confirm a leak.
- **Let an LLM suggest, let code decide.** The model sees a short summary (never rows, never the
  test set), proposes experiments in a fixed JSON schema, and code validates, trains and scores
  every one.
- **Proof you can keep.** Every step is logged with its numbers and the reason it was kept. A
  locked test set is used once, and the winner exports as plain Python.

## Install

boostlens is not on PyPI yet. Install it from GitHub:

```bash
pip install "boostlens[llm] @ git+https://github.com/RayenFekih/boostlens.git"
```

`diagnose()` needs no LLM. Leave out `[llm]` to install without the `openai` package.

## Quick start

```python
from boostlens import BoostLens

# model: a fitted XGBClassifier or XGBRegressor; X: a pandas DataFrame
lens = BoostLens(model, X, y, metric="average_precision")
print(lens.diagnose())
```

On the [AI4I predictive maintenance](https://archive.ics.uci.edu/dataset/601) data:

```text
Scores
  - average_precision: validation 0.985 (+/- 0.0085 across folds), training 1, ignoring the features 0.0339
Findings
  - [warning] leakage: The model is almost perfect in validation (AUC 0.993), which is rare on real data. It would lose the most without 'PWF', 'TWF', 'HDF'.
  - [info] imbalance: Only 3.4% of rows (271 of 8000) belong to the rarer class.
Questions for you
  - Are 'PWF', 'TWF', 'HDF' all known at the moment you make a prediction?
Assumptions
  - No time column given, so I used random folds.
  - No test set given, so I locked away 2000 of 10000 rows as one. Your model was trained on them, so it is not scored on them.
  ...
```

Tell it more and it checks more: `Context(time_column=..., group_column=..., priority="recall",
description=..., feature_descriptions={...})`. Time and group columns are enforced by code on every
split, including the test set.

## Suggest, test, repeat

```python
lens = BoostLens(model, X, y, metric="average_precision", llm="gpt-6-luna")

plan = lens.suggest()                         # ranked experiments, validated by code
result = lens.apply(plan, invalid=["PWF"])    # test them; invalid= answers the leak question
print(result)                                 # every step, its numbers, why it was kept
print(result.to_python())                     # the winner as plain Python

print(lens.auto(dry_run=True))                # worst-case cost; sends nothing
result = lens.auto(invalid=["PWF", "TWF", "HDF"], max_rounds=3, max_cost_usd=0.5)
```

`auto()` repeats diagnose, suggest and apply on the best setup so far. It can add features built
from your columns (ratios, products, differences, date parts), computed by code and never by
running LLM output. It stops when a round keeps nothing, or at a limit on trials, time or cost.

Any OpenAI-compatible API works, including a local server such as Ollama. Pass the key as
`OpenAICompatible(api_key=...)`, as `BOOSTLENS_LLM_API_KEY` (or `OPENAI_API_KEY`), or in a `.env`
file (see [.env.example](.env.example)). It never appears in a repr, a report or an error.

## How it compares

Against Optuna and FLAML at the same number of trials, on the same folds and the same locked test
set ([full results](docs/evaluation.md)):

| Case (test set) | Original | boostlens | Best tuner, same trials | Best tuner, 50 trials |
|---|---|---|---|---|
| AI4I without leaks, average precision | 0.769 | **0.841** (6 trials) | 0.777 | 0.793 |
| Diabetes 130, average precision | 0.200 | 0.215 (4 trials) | 0.209 | **0.216** |
| Bike Sharing without leaks, RMSE | 70.4 | 70.4 (2 trials) | 68.7 | **65.0** |
| California housing, RMSE | 0.452 | 0.452 (2 trials) | 0.452 | **0.436** |

boostlens wins where new features matter, matches 50 tuner trials on Diabetes with 4, and gives up
too early where plain tuning helps. On the published AI4I and Bike Sharing data the tuners score
higher by using columns that leak the answer. boostlens asks about those columns and reports the
honest score once you confirm them. Its advice was right on all five planted problems.

## Guardrails

- A locked test set that the LLM never sees, scored once at the end
- No raw rows sent to the LLM, and every field that is sent is listed in
  [docs/suggestions.md](docs/suggestions.md)
- No free-form code execution: new features are declared as data and built by code
- A change is kept only if it beats the fold-to-fold noise and a minimum size
- Limits on trials, time and LLM cost, with a dry run that sends nothing

## Documentation

| Page | What is in it |
|---|---|
| [docs/report-rules.md](docs/report-rules.md) | Every line of the report and the rule behind it |
| [docs/suggestions.md](docs/suggestions.md) | What is sent to the LLM, the JSON schema, what code refuses |
| [docs/experiments.md](docs/experiments.md) | How `apply()` and `auto()` decide, and new features |
| [docs/datasets.md](docs/datasets.md) | What `diagnose()` finds on public datasets |
| [docs/evaluation.md](docs/evaluation.md) | Against Optuna and FLAML, and the LLM on planted problems |

Try it on public data (downloaded into `data/`): `uv run python benchmarks/datasets.py ai4i`.
Cases: `ai4i`, `ai4i-clean`, `diabetes`, `diabetes-nogroup`, `bike`, `bike-clean`, `california`.

## Development

Needs [uv](https://docs.astral.sh/uv/). Python 3.11 or newer; development uses 3.12.

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format .
```

The GIF above is drawn by `uv run --with pillow python docs/assets/demo.py` (needs Chrome or Edge).
