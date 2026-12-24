# What `diagnose()` finds on public datasets

Run any case with `uv run python benchmarks/datasets.py <case>`. The loader is
[benchmarks/datasets.py](../benchmarks/datasets.py); data goes to `data/` (gitignored).

All three datasets come from the [UCI Machine Learning Repository](https://archive.ics.uci.edu)
under CC BY 4.0. See each page for its authors and the paper to cite:
[AI4I 2020](https://archive.ics.uci.edu/dataset/601) (predictive maintenance, 10,000 rows),
[Diabetes 130-US hospitals](https://archive.ics.uci.edu/dataset/296) (101,766 rows) and
[Bike Sharing](https://archive.ics.uci.edu/dataset/275) (17,389 rows).
Stage 5 adds California housing (20,640 block groups, 1990 U.S. census, from StatLib), which
scikit-learn downloads with `fetch_california_housing`.

Each case fits `XGBClassifier` or `XGBRegressor` (200 trees, depth 4) on all rows, then diagnoses it.
Cases ending in `-clean` drop the columns that give the target away.

| Case | Context | Findings | Time |
|---|---|---|---|
| `ai4i` | none | **leakage** (AUC 0.993, names `PWF`, `TWF`, `HDF`: the failure-mode flags), imbalance (3.4%) | 2s |
| `ai4i-clean` | none | overfitting (average precision 1.00 in training, 0.78 in validation), imbalance | 2s |
| `diabetes` | patients as groups | overfitting (0.43 against 0.21), too many rounds (peak near 51 of 200), 3 constant columns | 30s |
| `diabetes-nogroup` | none | the same, with scores equal within 0.001 | 16s |
| `bike` | time | **leakage** (R² 0.995, names `registered` and `casual`), ID-like `instant`, shift | 4s |
| `bike-clean` | time | overfitting (RMSE 28 in training, 73 in validation), shift | 3s |
| `california` | none | overfitting (RMSE 0.33 in training, 0.48 in validation) | 3s |

## What it shows

- **Leakage is found where it exists.** On AI4I no single flag gives the answer away (each covers
  one failure type), so the whole-model rule catches them. Shuffling columns one at a time names the
  right ones; SHAP shares named sensor columns instead.
- **Honest models are not called leaky.** Both `-clean` cases have no leakage finding.
- **Overfitting is real here.** Plain XGBoost with 200 trees overfits all three datasets.
- **Grouping patients changed little on Diabetes**, because most patients have one or two rows.
- **Shift on Bike Sharing is true but expected.** The validation rows are the latest months, and
  `yr`, `mnth` and `season` reveal the time directly. Any seasonal data with a time split behaves
  this way, and the question tells you to judge whether it matters.
- **Overfitting on `bike-clean` is partly drift.** Rentals grew from 2011 to 2012, so errors on later
  rows are larger for more than one reason.

## Thresholds

None changed after these runs. The defaults in [config.py](../src/boostlens/config.py) produced
findings that each hold up on inspection, and no check fired on a case where it should not. Three
datasets cannot show how often a check is wrong, so treat the defaults as reasonable, not proven.
