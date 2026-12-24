"""Compare boostlens with plain tuners at the same trial budget. See docs/evaluation.md.

    uv run --group eval python benchmarks/evaluate.py tuners --smoke     # free, synthetic, quick
    uv run --group eval python benchmarks/evaluate.py tuners             # cached LLM answers only
    uv run --group eval python benchmarks/evaluate.py tuners --pay       # may make paid LLM calls

Every method is scored by the same code `apply()` uses (`Evaluator`): same folds, seed, fixed
rounds and metric, and the winner is scored once on the same locked test set. Optuna and FLAML
search the parameters `suggest()` may use, starting from the user's own setup; they cannot add or
drop features and know nothing about leaks. LLM answers are cached in data/ (gitignored), so a
rerun never pays twice.
"""

import argparse
import hashlib
import json
import pathlib
import sys
import time
import warnings

import datasets
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from boostlens import BoostLens, Completion, OpenAICompatible
from boostlens.advisor import CLASSIFIER_ONLY, DEFAULTS, PARAMS
from boostlens.experiments import Config, Evaluator, Run, finish

ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "suggest_cache.json"
RESULTS = ROOT / "benchmarks" / "results"
MODEL = "gpt-6-luna"
CASES = ["ai4i-clean", "diabetes", "bike-clean", "california", "ai4i", "bike"]
INVALID = {"ai4i": ["PWF", "TWF", "HDF"], "bike": ["registered", "casual", "instant"]}
SEEDS = (0, 1, 2)
BIG = 50  # the larger tuner budget, in trials
LOG_SCALE = {"learning_rate", "scale_pos_weight"}


class CachedLLM:
    """The real client, with every answer cached by request. `pay=False` refuses to call."""

    def __init__(self, model: str = MODEL, pay: bool = False):
        self.model, self.pay, self.paid = model, pay, 0
        self.store = json.loads(CACHE.read_text()) if CACHE.exists() else {}
        self.inner = OpenAICompatible(model=model) if pay else None
        self.price_input = self.inner.price_input if pay else None
        self.price_output = self.inner.price_output if pay else None
        self.max_tokens = self.inner.max_tokens if pay else 4000

    def complete(self, system: str, user: str) -> Completion:
        key = hashlib.sha256(f"{self.model}\n{system}\n{user}".encode()).hexdigest()
        if key not in self.store:
            if not self.pay:
                raise RuntimeError("not in the cache: rerun with --pay to make a paid call")
            done = self.inner.complete(system, user)
            self.store[key] = [
                done.text,
                done.prompt_tokens,
                done.completion_tokens,
                done.reasoning_tokens,
            ]
            CACHE.write_text(json.dumps(self.store))
            self.paid += 1
        return Completion(*self.store[key])


# --- the search space and the user's starting point ----------------------------------------


def space(classifier: bool) -> dict:
    """name: (low, high, integer, log). The parameters and ranges `suggest()` may use."""
    return {
        name: (low, high, integer, name in LOG_SCALE)
        for name, (low, high, integer) in PARAMS.items()
        if classifier or name not in CLASSIFIER_ONLY
    }


def start(evaluator: Evaluator, ranges: dict) -> dict:
    """The user's own values (XGBoost's default where unset), inside the ranges."""
    params = evaluator.template.get_params()
    point = {}
    for name, (low, high, integer, _) in ranges.items():
        value = params.get(name)
        value = DEFAULTS[name] if value is None else value
        value = min(max(value, low), high)
        point[name] = int(value) if integer else float(value)
    return point


def score(evaluator: Evaluator, params: dict) -> float:
    return float(evaluator.score(Config(params=dict(params))).validation.mean())


# --- the methods ----------------------------------------------------------------------------


def run_optuna(lens: BoostLens, trials: int, seed: int) -> tuple[dict, Evaluator]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    evaluator = Evaluator(lens)
    ranges = space(lens.classifier)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(start(evaluator, ranges))

    def objective(trial):
        params = {
            name: (trial.suggest_int if integer else trial.suggest_float)(name, low, high, log=log)
            for name, (low, high, integer, log) in ranges.items()
        }
        return score(evaluator, params)

    study.optimize(objective, n_trials=trials)
    return dict(study.best_params), evaluator


def run_flaml(lens: BoostLens, trials: int, seed: int) -> tuple[dict, Evaluator]:
    from flaml import tune
    from flaml.tune.searcher.blendsearch import CFO

    evaluator = Evaluator(lens)
    ranges = space(lens.classifier)
    config = {}
    for name, (low, high, integer, log) in ranges.items():
        if integer:
            config[name] = (tune.lograndint if log else tune.randint)(low, high + 1)
        else:
            config[name] = (tune.loguniform if log else tune.uniform)(low, high)
    search = CFO(
        metric="score",
        mode="max",
        space=config,
        points_to_evaluate=[start(evaluator, ranges)],
        low_cost_partial_config={"n_estimators": 10},
        seed=seed,
    )
    analysis = tune.run(
        lambda params: {"score": score(evaluator, params)},
        config=config,
        metric="score",
        mode="max",
        num_samples=trials,
        search_alg=search,
        verbose=0,
    )
    best = analysis.best_config
    return {name: best[name] for name in ranges}, evaluator


def tuned(lens: BoostLens, case: str, method: str, budget: str, trials: int, seed: int) -> dict:
    began = time.time()
    run = {"optuna": run_optuna, "flaml": run_flaml}[method]
    params, evaluator = run(lens, trials, seed)
    result = finish(lens, Run(Config(params=params), [], {}, [], evaluator))
    return {
        "case": case,
        "method": method,
        "budget": budget,
        "seed": seed,
        "trials": trials,
        "metric": lens.metric,
        "validation": score(evaluator, params),
        "test_original": result.test["original"],
        "test_final": result.test["final"],
        "seconds": round(time.time() - began, 1),
        "params": {k: round(v, 4) if isinstance(v, float) else v for k, v in params.items()},
    }


def final_validation(result) -> float:
    """Validation score of the setup `apply()` or `auto()` ended with."""
    for trial in reversed(result.trials):
        if trial.decision == "accepted":
            return trial.after["validation"]
    return result.baselines["original"]["validation"]


def with_boostlens(lens: BoostLens, case: str, pay: bool) -> dict:
    began = time.time()
    lens.llm = llm = CachedLLM(pay=pay)
    result = lens.auto(invalid=INVALID.get(case, []))
    tested = sum(1 for t in result.trials if t.kind == "experiment" and t.gain is not None)
    kept = [
        t.experiment.what
        for t in result.trials
        if t.kind == "experiment" and t.decision == "accepted"
    ]
    return {
        "case": case,
        "method": "boostlens",
        "budget": "own",
        "seed": None,
        "trials": tested + 1,  # the experiments trained, plus the starting setup
        "metric": lens.metric,
        "validation": final_validation(result),
        "test_original": result.test["original"],
        "test_final": result.test["final"],
        "seconds": round(time.time() - began, 1),
        "kept": kept,
        "removed": result.removed,
        "added": [spec.name for spec in result.added],
        "stopped": result.stopped,
        "llm_calls": sum(r["calls"] for r in result.rounds),
        "llm_paid_now": llm.paid,
        "open_questions": result.open_questions,
    }


# --- commands ---------------------------------------------------------------------------------


def smoke() -> None:
    """Both tuners, 3 trials, on a small synthetic set: checks the wiring in seconds, for free."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd"))
    y = pd.Series((X.a * X.b + X.c > 0).astype(int))
    model = XGBClassifier(n_estimators=20, max_depth=2).fit(X, y)
    lens = BoostLens(model, X, y, "roc_auc")
    for method in ("optuna", "flaml"):
        print(json.dumps(tuned(lens, "smoke", method, "smoke", 3, 0)))


def tuners(cases: list[str], pay: bool) -> None:
    """Saves after every run and skips runs already saved, so it can be stopped and restarted."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "tuners.json"

    def save(record: dict) -> None:
        results = json.loads(path.read_text()) if path.exists() else {}  # another run may write
        kept = [r for r in results.get(record["case"], []) if key(r) != key(record)]
        results[record["case"]] = kept + [record]
        path.write_text(json.dumps(results, indent=1))

    def key(record: dict) -> tuple:
        return record["method"], record["budget"], record["seed"]

    for case in cases:
        done = json.loads(path.read_text()).get(case, []) if path.exists() else []
        done = {key(r): r for r in done}
        lens = datasets.lens(case)
        own = done.get(("boostlens", "own", None))
        if own is None:
            own = with_boostlens(lens, case, pay)
            save(own)
        print(case, "boostlens:", json.dumps(own), flush=True)
        for method in ("optuna", "flaml"):
            for budget, trials in (("same", own["trials"]), ("big", BIG)):
                for seed in SEEDS:
                    if (method, budget, seed) in done:
                        continue
                    record = tuned(lens, case, method, budget, trials, seed)
                    save(record)
                    print(case, method, budget, seed, record["test_final"], flush=True)


def main() -> None:
    warnings.simplefilter("ignore")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["tuners"])
    parser.add_argument("--smoke", action="store_true", help="synthetic data, 3 trials, free")
    parser.add_argument("--pay", action="store_true", help="allow paid LLM calls on cache misses")
    parser.add_argument("--cases", nargs="+", default=CASES, choices=list(datasets.CASES))
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        tuners(args.cases, args.pay)


if __name__ == "__main__":
    sys.exit(main())
