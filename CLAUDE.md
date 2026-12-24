# boostlens: XGBoost model advisor

## Goal
`boostlens` is a Python library that diagnoses why an XGBoost model underperforms, suggests fixes,
tests them, and shows proof. It is not just another auto-tuner.

## Status
Stage 1 (`diagnose()`) is done: inputs, splits, report, CI, and every check listed under Design,
tried on AI4I, Diabetes 130 and Bike Sharing (`docs/datasets.md`). Stage 2 (`suggest()`) is done: client, advisor,
validation (`docs/suggestions.md`), tried with both models on the six dataset cases. Stage 3
(`apply()`) is done: constraints and confirmed corrections first, then one noise rule
(`docs/experiments.md`), a locked test check and `to_python()`, tried on the six cases. Stage 4
(`auto()` and feature generation) is done: rounds with stop rules and a cost cap, row-wise new
features as data, tried on four cases (`ai4i-clean` gained most, from power and temperature-rise
features). Stage 5 (evaluation) is done (`docs/evaluation.md`): against Optuna and FLAML at equal
trials on six cases (wins where features matter, gives up too early where plain tuning helps), and
Luna passed all five planted LLM cases. Stage 6 (release) is done: 0.1.0 on PyPI under MIT, published by `release.yml` through trusted
publishing on a version tag (`rc` tags go to TestPyPI). Next: plan stage 7, extras.

Commit messages follow Conventional Commits (`feat:`, `fix:`, `chore:`, `docs:`).

## Layout
`src/boostlens/`, with each module created in its stage (no empty stubs):
`config.py` (all tunable numbers, `pydantic-settings`, `BOOSTLENS_*` variables), `lens.py`
(public API, data split), `diagnostics.py`, `report.py`, `llm.py`, `advisor.py`
(prompt, JSON schema, validation), `features.py` (new features as data: ops, checks, pandas code),
`experiments.py` (apply, auto, scoring, export).
`tests/`, `benchmarks/datasets.py` (public datasets), `benchmarks/evaluate.py` (tuners, LLM
rubric, tables; `eval` dependency group), `benchmarks/results/` (committed), `data/` (downloaded and
LLM answer cache, gitignored).
`docs/report-rules.md` maps every line of the report to its rule: update it with each new one.

## Decisions
- Python `>=3.11`, develop on 3.12
- Version 1 takes `XGBClassifier` / `XGBRegressor` and pandas input
- Test set: optional `X_test`/`y_test`; if omitted, set aside 20% of `X_train`
- Time and group together: validation and test hold the later rows of some groups, training the
  earlier rows of the other groups; other rows are unused
- A problem is flagged when it exceeds CV noise and a minimum size (overridable)
- The given model has seen `X_train`: CV diagnostics refit clones, and the user's model is not
  scored on a test set split from `X_train`
- SHAP values come from XGBoost's `pred_contribs`, without the `shap` package
- Only the user confirms a leak (`invalid=`); `auto()` lists unanswered questions, never decides
- New features are row-wise only (two-column ops, cyclic date parts), so they need no fitting
- LLM prices are read as USD; `max_cost_usd` caps `auto()`. Dev `.env` prices are in a local currency, not USD

## Proposed API (not final)
```python
from boostlens import BoostLens, Context

lens = BoostLens(
    model, X_train, y_train, metric="average_precision",
    context=Context(  # optional
        description="Predict machine failures from sensor readings",
        time_column="timestamp",
        group_column="machine_id",
        priority="recall",
    ),
    llm="any-provider",
)
report = lens.diagnose()          # read-only
plan = lens.suggest()             # ranked experiments
result = lens.apply(plan[:3])     # test chosen ones
best = lens.auto(invalid=[...], budget_trials=50, max_cost_usd=0.5)
```

## Inputs
Required: `model`, `X_train`, `y_train`, `metric`. The task type is inferred.
Optional `context=Context(...)`:

| Field | Use |
|---|---|
| `description` | Problem and domain, for the LLM's feature ideas |
| `time_column` | Time-based validation |
| `group_column` | Each group stays entirely in train or in validation |
| `feature_descriptions` | Meaning of unclear column names |
| `priority` | Which errors cost more, e.g. `"recall"` |
| `constraints` | Features that must not be dropped or used, model size or speed limits |

- `diagnose()` works without context and states its assumptions
  ("no time column given, so I used random folds")
- When something is suspicious, the report asks a targeted question, e.g. whether a near-perfect
  predictor is known at prediction time
- Code enforces `time_column`, `group_column` and `constraints`, on every split including the test
  set; never rely on the LLM for them

## Modes
- Advise (default): diagnose and explain only
- Approve: run experiments the user accepts
- Auto: tune and drop or add features within set limits

## Design
1. Code computes diagnostics (overfitting, underfitting, boosting rounds, leakage, imbalance,
   train/validation shift, conflicting labels, data basics). Each check is one function, so new
   ones are easy to add.
2. The LLM reads a short summary and proposes actions in a fixed JSON schema.
3. Code validates each proposal, trains and scores it.
4. Keep a change only if it beats cross-validation noise.

Every run produces a structured record: diagnostics, suggestion, parameters, scores, decision.
Changes can be undone. The winning pipeline exports as plain Python.

## Guardrails
- A locked test set the LLM never sees
- No free-form code execution in v1
- No raw rows sent to the LLM by default
- Free text and column names can be sensitive: document everything sent to the LLM
- Limits on trials, time and cost
- No normalization or scaling suggestions for tree boosters

## Build order
Goal: a published library and a portfolio showcase. Each stage gets its own plan first.

1. `diagnose()`, rules only, binary classification and regression; CI; check the PyPI name is free
2. `suggest()`, LLM explains and ranks
3. `apply()`, hyperparameters and feature removal
4. `auto()` and feature generation
5. Evaluation
6. PyPI 0.1.0, license, public repo, README with results, diagram and GIF
7. Extras: Streamlit demo, then MLflow logging (parent run per session, child per experiment).
   Optional extras that the core never imports

Later checks: weak segments, SHAP stability, calibration and decision threshold, categorical
features.

## Models
- Dev: hosted API first (Tuna AI, `https://api.tunai.tn/v1`). Default `gpt-6-luna`; GPT-OSS 120B
  (`openai/gpt-oss-120b`) padded plans with changes that did nothing on AI4I, so it is no longer
  used. Dev prices in `.env` are not USD
- Local later: `qwen3.5:4b` through Ollama on an RTX 4050 Laptop GPU (6 GB), same client
- Switch by config: own small client (`llm.py`) using the `openai` package (optional `llm` extra)
- If the local model is loaded, train XGBoost on CPU
- Key order: `OpenAICompatible(api_key=...)`, then `BOOSTLENS_LLM_*` or `OPENAI_*` variables, then
  an optional `.env`. Never committed, never in a repr, report or error
- Never read or edit a real `.env` (denied in `.claude/settings.json`); only edit `.env.example`
- Before any paid LLM call, tell the user the token estimate and cost, and wait for the OK

## Evaluation
Keep it small and free where possible; extend only when a decision needs it.

- Stage 1 data: synthetic sets with planted problems, AI4I 2020 Predictive Maintenance,
  Diabetes 130-US hospitals, Bike Sharing. No bank or insurance data
- Every check is tested on planted data, where it must fire, and clean data, where it must not
- Compare with plain Optuna and FLAML on six cases, same number of trials (boostlens's own, and 50),
  3 seeds
- LLM: Luna only (GPT-OSS dropped), five planted cases with a code rubric plus `apply()` on the
  real ones: valid JSON rate, refusals, rubric passes, score gain
- Tests use a fake LLM; paid runs are started by hand
