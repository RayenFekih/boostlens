# Changelog

## 0.1.0 (2026-12-24)

First release.

- `diagnose()`: eleven rule-based checks (overfitting, underfitting, boosting rounds, leakage,
  conflicting labels, constant columns, duplicate rows, ID-like columns, excluded features,
  imbalance, shift), each with its evidence, the assumptions made and questions for you.
  Random, grouped, time-based and time-and-group splits, and a locked test set.
- `suggest()`: an LLM, through any OpenAI-compatible API, proposes experiments from a short
  summary (never rows, never the test set) in a fixed JSON schema; code validates each one.
- `apply()`: tests experiments on the same folds and keeps a change only if it beats the
  fold-to-fold noise. Leaks you confirm with `invalid=` are removed first. Exports the winner as
  plain Python with `to_python()`.
- `auto()`: rounds of diagnose, suggest and apply, with new row-wise features (ratios, products,
  differences, sums, date parts) built by code, and limits on rounds, trials, time and cost.
- Evaluation against Optuna and FLAML, and of the LLM on planted problems: see
  [docs/evaluation.md](https://github.com/RayenFekih/boostlens/blob/main/docs/evaluation.md).
