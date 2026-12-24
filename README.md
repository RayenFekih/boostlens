<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RayenFekih/boostlens/main/docs/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/RayenFekih/boostlens/main/docs/assets/logo.svg" alt="boostlens" width="360">
  </picture>
</p>

<p align="center">
  <b>Find out why your XGBoost model underperforms, test the fixes, and keep only what is proven.</b>
</p>

<p align="center">
  <a href="https://pypi.org/project/boostlens/"><img src="https://img.shields.io/pypi/v/boostlens" alt="PyPI version"></a>
  <a href="https://github.com/RayenFekih/boostlens/actions/workflows/ci.yml"><img src="https://github.com/RayenFekih/boostlens/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+">
  <a href="https://github.com/RayenFekih/boostlens/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/XGBoost-classifier%20%7C%20regressor-0e7c86" alt="XGBoost classifier or regressor">
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/RayenFekih/boostlens/main/docs/assets/diagram.gif" alt="The boostlens pipeline on AI4I: your model, diagnose() finds a leak, suggest() asks an LLM for ideas, apply() keeps the two that beat the noise, and the result is proven on a locked test set" width="900">
</p>

Auto-tuners chase a higher score. boostlens first checks whether the score can be trusted, then
tests each fix against the noise of your own cross-validation. It works on its own, and an LLM
can add ideas on top.

```bash
pip install boostlens            # diagnose and test, no LLM
pip install "boostlens[llm]"     # adds the client for suggestions from a language model
```

## Without an LLM: diagnose, then test your own ideas

```python
from boostlens import BoostLens

# model: a fitted XGBClassifier or XGBRegressor; X: a pandas DataFrame
lens = BoostLens(model, X, y, metric="average_precision")
print(lens.diagnose())
```

On the [AI4I predictive maintenance](https://archive.ics.uci.edu/dataset/601) data:

```text
Findings
  - [warning] leakage: The model is almost perfect in validation (AUC 0.993), which is rare on real data. It would lose the most without 'PWF', 'TWF', 'HDF'.
  - [info] imbalance: Only 3.4% of rows (271 of 8000) belong to the rarer class.
Questions for you
  - Are 'PWF', 'TWF', 'HDF' all known at the moment you make a prediction?
```

Eleven rule-based checks (overfitting, boosting rounds, leakage, imbalance, shift, data basics and
more), each with its evidence and the assumptions it made. Then test your own changes on the same
folds. A change is kept only if it beats the fold-to-fold noise:

```python
from boostlens import Experiment

result = lens.apply(
    [Experiment("set_params", "validation peaks early", params={"n_estimators": 34}),
     Experiment("drop_features", "may also be failure flags", features=["OSF", "RNF"])],
    invalid=["PWF", "TWF", "HDF"],   # your answer: not known when I predict
)
print(result)
```

```text
Validation
  - Your model, refit on the folds: validation 0.9852
  - After corrections you confirmed: validation 0.8155
  - Final: validation 0.8312
Steps
  - 1. [accepted] correction: PWF, TWF, HDF -- PWF, TWF, HDF removed (you confirmed this is not known when you predict). ...
  - 2. [accepted] experiment: Set n_estimators=34 -- validation peaks early -- validation average_precision 0.8155 to 0.8312: better by 0.016, more than the noise 0.014 and the minimum 0.005
  - 3. [rejected] experiment: Drop OSF, RNF -- may also be failure flags -- validation average_precision fell 0.8312 to 0.7905
Locked test set
  - your original setup, refit: 0.95
  - final: 0.8462
```

The 0.95 was the leak. `result.to_python()` gives the winner as plain Python.

## With an LLM: suggestions, and rounds on their own

```python
from boostlens import Context, OpenAICompatible

llm = OpenAICompatible(model="your-model", base_url="https://your-provider/v1")  # any OpenAI-compatible API
context = Context(
    description="Predict machine failure from sensor readings",
    feature_descriptions={"Torque": "torque on the tool, in Nm"},  # one entry per unclear column
)
lens = BoostLens(model, X, y, metric="average_precision", llm=llm, context=context)

plan = lens.suggest()                                 # ranked experiments, checked by code
result = lens.apply(plan, invalid=["PWF", "TWF", "HDF"])

result = lens.auto(invalid=["PWF", "TWF", "HDF"], max_cost_usd=0.5)   # repeat until nothing helps
```

The LLM gets a short summary (feature names, your context, scores and findings), never rows and
never the test set. It proposes parameter changes, columns to drop and new features from two of
your columns, such as torque times rotational speed (mechanical power). Code validates each one
and builds every feature itself. `auto(dry_run=True)` shows the worst-case cost and sends nothing.
A local Ollama server works too. The key comes from `api_key=`, `BOOSTLENS_LLM_API_KEY` (or
`OPENAI_API_KEY`) or a `.env` file, and never appears in a report.

On AI4I without the leaking flags, `auto()` added two physical features and raised test average
precision from 0.769 to 0.841, where Optuna and FLAML reached at most 0.803 in 50 trials
([evaluation](https://github.com/RayenFekih/boostlens/blob/main/docs/evaluation.md)).

## Learn more

- [examples/quickstart.ipynb](https://github.com/RayenFekih/boostlens/blob/main/examples/quickstart.ipynb): the whole walk-through on AI4I
- [docs/report-rules.md](https://github.com/RayenFekih/boostlens/blob/main/docs/report-rules.md): every line of the report and its rule
- [docs/suggestions.md](https://github.com/RayenFekih/boostlens/blob/main/docs/suggestions.md): what is sent to the LLM and what code refuses
- [docs/experiments.md](https://github.com/RayenFekih/boostlens/blob/main/docs/experiments.md): how `apply()` and `auto()` decide
- [docs/evaluation.md](https://github.com/RayenFekih/boostlens/blob/main/docs/evaluation.md): against Optuna and FLAML, and the LLM on planted problems

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```
