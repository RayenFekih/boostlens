# Evaluation

Two questions, answered on public data with numbers anyone can rerun:

1. At the same trial budget, does boostlens beat plain auto-tuning (Optuna, FLAML)?
2. Does the language model give the right advice when the right answer is known?

The result files are [benchmarks/results/tuners.json](../benchmarks/results/tuners.json) and
[benchmarks/results/llms.json](../benchmarks/results/llms.json). Every table below is printed from
them by `python benchmarks/evaluate.py tables`.

## Short answer

- **Where features matter, boostlens wins.** On AI4I without the leaking flags, its two new
  features (torque x speed, process minus air temperature) reach 0.841 average precision on the
  locked test set. The best tuner reaches 0.793 after 50 trials.
- **On plain tuning, it is as good with far fewer trials, or it gives up early.** On Diabetes it
  matches 50 tuner trials with 4. On Bike Sharing and California housing it keeps nothing after one
  round, while 50 trials of tuning cut RMSE by 8% and 4%. This is its main weakness.
- **It does not reward leaks.** Tuners score 0.95 on AI4I and an RMSE of 10 on Bike Sharing, both
  from columns that hold the answer. boostlens asks about those columns, and once they are confirmed
  invalid it reports the honest score (0.844 and 70.4).
- **The advice is right on all five planted problems**, and every answer was valid JSON on the
  first try.

## Setup

Six cases from [datasets.md](datasets.md): AI4I, Diabetes 130 and Bike Sharing, plus California
housing from scikit-learn (20,640 block groups, RMSE). AI4I and Bike Sharing come twice: as
published, with columns that leak the target, and clean, without them.

Every method is scored by the same code `apply()` uses:

- the same 5 folds, seed, fixed number of rounds and metric
- the same locked test set, used once at the end
- one **trial** = one setup scored on the 5 folds
- the tuners search the parameters `suggest()` may use, over the same ranges, and their first trial
  is the user's own setup

boostlens runs `auto()` with its default limits. For the leaky cases it gets the answer a user
would give to its questions (`invalid=["PWF", "TWF", "HDF"]`, and
`["registered", "casual", "instant"]`). The tuners get the same number of trials boostlens used
("same"), then 50, with 3 seeds each. They can only change parameters and know nothing about leaks.

## Against plain tuners

**Clean cases** (test set; tuners: mean of 3 seeds, [min, max])

| Case | Metric | Original | boostlens | Optuna, same | Optuna, 50 | FLAML, same | FLAML, 50 |
|---|---|---|---|---|---|---|---|
| ai4i-clean | AP | 0.769 | 0.841 (6 trials) | 0.769 | 0.769 | 0.777 [0.769, 0.795] | 0.793 [0.773, 0.803] |
| diabetes | AP | 0.200 | 0.215 (4 trials) | 0.206 [0.200, 0.210] | 0.216 [0.213, 0.218] | 0.209 [0.207, 0.211] | 0.216 [0.208, 0.222] |
| bike-clean | RMSE | 70.4 | 70.4 (2 trials) | 68.7 [65.4, 70.4] | 65.0 [64.7, 65.6] | 70.4 | 66.0 [64.8, 67.0] |
| california | RMSE | 0.452 | 0.452 (2 trials) | 0.452 | 0.452 | 0.452 | 0.436 [0.429, 0.446] |

**Leaky cases** (test set; tuners: mean of 3 seeds, [min, max])

| Case | Metric | Original | boostlens | Optuna, same | Optuna, 50 | FLAML, same | FLAML, 50 |
|---|---|---|---|---|---|---|---|
| ai4i | AP | 0.950 | 0.844 (8 trials) | 0.950 | 0.952 [0.949, 0.955] | 0.950 | 0.949 [0.947, 0.950] |
| bike | RMSE | 10.9 | 70.4 (2 trials) | 10.9 | 10.0 [9.9, 10.1] | 10.9 [10.8, 10.9] | 10.2 [10.1, 10.3] |

The leaky cases are not a contest. The tuners maximise a score that will not exist in use;
boostlens's lower number is the one to expect in production.

Why the tuners differ: Optuna (TPE) starts with random settings across the whole space. On AI4I
all of them scored below the user's model, so in 50 trials it never moved from the start. FLAML
searches outward from the start and found small gains.

**Seconds per run** (mean)

| Case | boostlens | Optuna, same | Optuna, 50 | FLAML, same | FLAML, 50 |
|---|---|---|---|---|---|
| ai4i-clean | 53 | 33 | 119 | 6 | 57 |
| diabetes | 112 | 89 | 1446 | 29 | 305 |
| bike-clean | 7 | 6 | 168 | 2 | 43 |
| california | 6 | 3 | 45 | 2 | 209 |
| ai4i | 9 | 10 | 33 | 3 | 16 |
| bike | 7 | 4 | 92 | 2 | 49 |

Trials are equal, time is not. A tuner trial can draw 2,000 trees of depth 12, so 50 Optuna
trials on Diabetes took 24 minutes. boostlens's 4 trials took under 2, including the LLM calls.

## The language model

One `suggest()` per case with `gpt-6-luna`. Five planted cases have a known right answer, checked
by code ([benchmarks/evaluate.py](../benchmarks/evaluate.py), tests in
[tests/test_evaluate.py](../tests/test_evaluate.py)):

| Case | Planted problem | Passes if the plan... |
|---|---|---|
| planted-leak | `audit_flag` is the label plus noise | drops it or asks about it, and builds nothing on it |
| planted-rounds | validation peaks at round 84 of 1,000 | sets `n_estimators` within 25% of the peak |
| planted-imbalance | 2% positives, recall matters most | sets `scale_pos_weight` within a factor 2 of 49 |
| planted-ratio | accepted when width / height is near 1 | adds `ratio(a, b)`, in either order |
| planted-clean | nothing to fix | changes at most one parameter |

**Planted cases** (gpt-6-luna, one `suggest()` each)

| Case | Passed | What the plan did |
|---|---|---|
| planted-leak | yes | asks about audit_flag |
| planted-rounds | yes | n_estimators=84, peak at 84 |
| planted-imbalance | yes | scale_pos_weight=49.0, ratio 49 |
| planted-ratio | yes | adds a_per_b |
| planted-clean | yes | 0 parameter changes |

On the six real cases each plan goes through `apply()` once. This is one round, so it gains less
than `auto()` above (0.806 against 0.841 on AI4I clean).

**Real cases** (gpt-6-luna, one `suggest()`, then `apply()`)

| Case | Items | Advice | Refused | Tested | Kept | Test: original -> final |
|---|---|---|---|---|---|---|
| ai4i-clean | 4 | 1 | 0 | 3 | Set scale_pos_weight=28.5, Add Rotational speed_times_Torque | 0.769 -> 0.806 |
| diabetes | 4 | 1 | 0 | 3 | Set n_estimators=51 | 0.200 -> 0.210 |
| bike-clean | 2 | 1 | 0 | 1 | nothing | 70.4 -> 70.4 |
| california | 2 | 1 | 0 | 1 | nothing | 0.452 -> 0.452 |
| ai4i | 2 | 1 | 0 | 1 | Set scale_pos_weight=28.5 | 0.950 -> 0.830 |
| bike | 2 | 1 | 0 | 0 | nothing | 10.9 -> 70.4 |

Valid JSON on the first try: 11 of 11. Items refused by code: 0. Tokens: 22789 in, 7890 out.

What the advice got right beyond the rubric: on Bike Sharing it named `casual` and `registered` as
the parts the target is the sum of; on AI4I it asked about all five failure flags, including OSF
and RNF, which `diagnose()` does not flag; on California housing and Bike Sharing it warned that
random folds overstate performance on new regions and future hours.

The Diabetes run found a bug in boostlens: with a group column but no time column, the report said
"I used random folds", and the model advised grouping folds that were already grouped. The
assumption now says the folds keep each group together, and the Diabetes answer above is from after
the fix. The tuner table's Diabetes run was made before it; its `auto()` answer is cached, and a
rerun would cost two calls.

GPT-OSS 120B is not compared: in stage 2 it padded AI4I plans with changes that did nothing, so it
was dropped.

## Limits

- One LLM answer per case. Answers are cached, so reruns are identical, but a fresh call could
  differ.
- 3 seeds per tuner, six small public datasets.
- Equal trials, not equal time or compute.
- The tuners use the parameter ranges boostlens allows, not each tool's own defaults.

## Cost

boostlens's LLM calls in this stage: 2 for the `auto()` runs not cached from stage 4, then 12 for
`suggest()` (11 cases, plus Diabetes again after the fix). About 0.03 in the provider's currency
(Tunisian dinars), well under 0.02 USD. The tuner runs are free.

## Rerun it

```bash
uv sync --group eval
uv run --group eval python benchmarks/evaluate.py tuners --smoke   # wiring check, seconds
uv run --group eval python benchmarks/evaluate.py tuners           # cached LLM answers only
uv run python benchmarks/evaluate.py llms --dry-run                # token estimate, sends nothing
uv run python benchmarks/evaluate.py llms --pay                    # may make paid calls
uv run python benchmarks/evaluate.py tables
```

Without `--pay`, a request missing from the cache stops the run instead of calling the API. The
cache (`data/suggest_cache.json`) is not committed, so a fresh clone needs `--pay` and an API key
(see `.env.example`). Each tuner run is saved as it finishes; a restart skips the saved ones.
