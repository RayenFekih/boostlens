# boostlens

A Python library that diagnoses why an XGBoost model underperforms, suggests fixes, tests them and
shows proof.

**Status:** early development. The package is a skeleton; none of the API below works yet.

## Proposed API

```python
from boostlens import BoostLens

lens = BoostLens(model, X_train, y_train, metric="roc_auc",
                 description="Predict customer churn", llm="any-provider")
report = lens.diagnose()          # read-only
plan = lens.suggest()             # ranked experiments
result = lens.apply(plan[:3])     # test chosen ones
best = lens.auto(budget_trials=50, max_cost_usd=2)
```

## Development

Needs [uv](https://docs.astral.sh/uv/). Python 3.11 or newer; development uses 3.12.

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format .
```
