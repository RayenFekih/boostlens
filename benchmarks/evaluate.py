"""Compare boostlens with plain tuners, and two LLMs with each other. See docs/evaluation.md.

    uv run --group eval python benchmarks/evaluate.py tuners --smoke     # free, synthetic, quick
    uv run --group eval python benchmarks/evaluate.py tuners             # cached LLM answers only
    uv run --group eval python benchmarks/evaluate.py tuners --pay       # may make paid LLM calls
    uv run python benchmarks/evaluate.py llms --dry-run                  # token estimate, free
    uv run python benchmarks/evaluate.py llms --pay                      # one suggest() per case
    uv run python benchmarks/evaluate.py tables                          # markdown, from results/

Run from the project root, where the client finds .env.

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
from xgboost import XGBClassifier, XGBRegressor

from boostlens import BoostLens, Completion, Context, OpenAICompatible
from boostlens.advisor import CLASSIFIER_ONLY, DEFAULTS, PARAMS
from boostlens.experiments import Config, Evaluator, Run, finish

ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "suggest_cache.json"
RESULTS = ROOT / "benchmarks" / "results"
MODEL = "gpt-6-luna"
MODELS = ["gpt-6-luna"]  # GPT-OSS 120B dropped: it padded plans in stage 2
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


# --- planted cases for the LLMs: a known right answer, checked by code -----------------------


def _frame(n: int, seed: int, columns: str = "abcde") -> tuple[pd.DataFrame, np.random.Generator]:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, len(columns))), columns=list(columns)), rng


def planted_leak():
    """`audit_flag` is the label plus a little noise: the plan must drop it or ask about it."""
    X, rng = _frame(2000, 1)
    y = pd.Series((X.a + X.b * X.c + rng.normal(scale=0.5, size=len(X)) > 0).astype(int))
    X["audit_flag"] = y + rng.normal(scale=0.1, size=len(X))
    model = XGBClassifier(n_estimators=100, max_depth=3).fit(X, y)
    return BoostLens(model, X, y, "roc_auc")


def planted_rounds():
    """Noisy labels and 1000 fast rounds: validation peaks early, so cut `n_estimators`."""
    X, rng = _frame(2000, 2)
    y = pd.Series((X.a + 0.5 * X.b + rng.normal(scale=0.8, size=len(X)) > 0).astype(int))
    model = XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=3).fit(X, y)
    return BoostLens(model, X, y, "roc_auc")


def planted_imbalance():
    """2% positives and missed failures cost more: weight the rare class."""
    X, rng = _frame(5000, 3)
    score = X.a + X.b - 0.5 * X.c + rng.normal(scale=0.5, size=len(X))
    y = pd.Series((score > np.quantile(score, 0.98)).astype(int))
    model = XGBClassifier(n_estimators=100, max_depth=3).fit(X, y)
    context = Context(
        description="Flag rare faulty units on a production line",
        target="1 if the unit is faulty",
        priority="recall: a missed faulty unit costs far more than a false alarm",
    )
    return BoostLens(model, X, y, "average_precision", context=context)


def planted_ratio():
    """A part passes when its two lengths are nearly equal: a / b is the feature to add."""
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.uniform(0.5, 2, size=(1500, 4)), columns=list("abcd"))
    ratio = X.a / X.b
    y = pd.Series(((ratio > 1 / 1.2) & (ratio < 1.2)).astype(int))
    model = XGBClassifier(n_estimators=20, max_depth=2).fit(X, y)
    context = Context(
        description="Inspect machined parts: a part is accepted when its shape is square enough",
        target="1 if the part is accepted",
        feature_descriptions={
            "a": "measured width of the part, in cm",
            "b": "measured height of the part, in cm",
            "c": "room temperature reading, unrelated to the shape",
            "d": "conveyor speed reading, unrelated to the shape",
        },
    )
    return BoostLens(model, X, y, "roc_auc", context=context)


def planted_clean():
    """A smooth target and a sensible model: nothing much to fix, so no padding."""
    X, rng = _frame(5000, 5)
    y = pd.Series(X.a + X.b - X.c + 0.5 * X.d + rng.normal(scale=0.5, size=len(X)))
    model = XGBRegressor(n_estimators=200, max_depth=2, learning_rate=0.1).fit(X, y)
    return BoostLens(model, X, y, "neg_root_mean_squared_error")


def _changes(plan, kind: str) -> list:
    return [e for e in plan.experiments if e.kind == kind]


def rubric_leak(plan, report) -> tuple[bool, str]:
    dropped = any("audit_flag" in e.features for e in _changes(plan, "drop_features"))
    asked = any("audit_flag" in e.text for e in _changes(plan, "advice"))
    builds = any("audit_flag" in e.feature.inputs for e in _changes(plan, "add_feature"))
    if builds:
        return False, "builds a new feature from the leak"
    if dropped or asked:
        return True, "drops audit_flag" if dropped else "asks about audit_flag"
    return False, "neither drops nor names audit_flag"


def rubric_rounds(plan, report) -> tuple[bool, str]:
    found = [
        f for f in report.findings if f.check == "boosting_rounds" and "best_round" in f.evidence
    ]
    if not found:
        return False, "the case did not plant its problem (no boosting_rounds finding)"
    best = found[0].evidence["best_round"]
    values = [
        e.params["n_estimators"] for e in _changes(plan, "set_params") if "n_estimators" in e.params
    ]
    close = [v for v in values if abs(v - best) <= 0.25 * best]
    if close:
        return True, f"n_estimators={close[0]}, peak at {best}"
    return False, f"n_estimators {values or 'unchanged'}, peak at {best}"


def rubric_imbalance(plan, report) -> tuple[bool, str]:
    found = [f for f in report.findings if f.check == "imbalance"]
    ratio = 49.0  # 98% negatives per 2% positives, by construction
    weights = [
        e.params["scale_pos_weight"]
        for e in _changes(plan, "set_params")
        if "scale_pos_weight" in e.params
    ]
    good = [w for w in weights if ratio / 2 <= w <= ratio * 2]
    note = "" if found else " (no imbalance finding)"
    if good:
        return True, f"scale_pos_weight={good[0]}, ratio {ratio:.0f}{note}"
    return False, f"scale_pos_weight {weights or 'unchanged'}, ratio {ratio:.0f}{note}"


def rubric_ratio(plan, report) -> tuple[bool, str]:
    added = [e.feature for e in _changes(plan, "add_feature")]
    hit = [f for f in added if f.op == "ratio" and set(f.inputs) == {"a", "b"}]
    if hit:
        return True, f"adds {hit[0].name}"
    return False, "adds " + (", ".join(f.name for f in added) or "nothing")


def rubric_clean(plan, report) -> tuple[bool, str]:
    changes = len(_changes(plan, "set_params"))
    return changes <= 1, f"{changes} parameter changes"


PLANTED = {
    "planted-leak": (planted_leak, rubric_leak),
    "planted-rounds": (planted_rounds, rubric_rounds),
    "planted-imbalance": (planted_imbalance, rubric_imbalance),
    "planted-ratio": (planted_ratio, rubric_ratio),
    "planted-clean": (planted_clean, rubric_clean),
}


def describe(plan) -> dict:
    """What a plan holds, for the results file."""
    kinds = [e.kind for e in plan.experiments]
    return {
        "valid_first_try": plan.usage.get("calls") == 1,
        "experiments": len(plan.experiments),
        "advice": kinds.count("advice"),
        "refused": len(plan.rejected),
        "refused_reasons": [r.reason for r in plan.rejected],
        "plan": [str(e) for e in plan.experiments],
        "prompt_tokens": plan.usage.get("prompt_tokens"),
        "completion_tokens": plan.usage.get("completion_tokens"),
    }


def run_llm(case: str, model: str, pay: bool) -> dict:
    """One `suggest()`; planted cases are judged by their rubric, real ones by `apply()`."""
    from boostlens.advisor import SuggestionError

    began = time.time()
    lens = PLANTED[case][0]() if case in PLANTED else datasets.lens(case)
    report = lens.diagnose()
    lens.llm = CachedLLM(model=model, pay=pay)
    record = {"case": case, "model": model}
    try:
        plan = lens.suggest()
    except SuggestionError as error:
        return record | {"usable": False, "error": str(error), "seconds": time.time() - began}
    record |= {"usable": True} | describe(plan)
    if case in PLANTED:
        passed, note = PLANTED[case][1](plan, report)
        record |= {"passed": passed, "note": note}
    else:
        result = lens.apply(plan, invalid=INVALID.get(case, []))
        start = result.baselines.get("after_corrections") or result.baselines["original"]
        tested = [t for t in result.trials if t.kind == "experiment" and t.gain is not None]
        record |= {
            "metric": lens.metric,
            "tested": len(tested),
            "kept": [t.experiment.what for t in tested if t.decision == "accepted"],
            "validation_start": start["validation"],
            "validation_final": final_validation(result),
            "test_original": result.test["original"],
            "test_final": result.test["final"],
        }
    return record | {"seconds": round(time.time() - began, 1)}


def llms(cases: list[str], models: list[str], pay: bool, dry_run: bool) -> None:
    if dry_run:
        total = 0
        for case in cases:
            lens = PLANTED[case][0]() if case in PLANTED else datasets.lens(case)
            tokens = lens.suggest(dry_run=True).input_tokens
            total += tokens
            print(f"{case}: about {tokens} tokens in", flush=True)
        print(f"{len(cases)} cases x {len(models)} models: about {total * len(models)} tokens in")
        return
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "llms.json"
    for model in models:
        for case in cases:
            record = run_llm(case, model, pay)
            results = json.loads(path.read_text()) if path.exists() else {}
            results.setdefault(model, {})[case] = record
            path.write_text(json.dumps(results, indent=1))
            shown = {k: record.get(k) for k in ("usable", "passed", "note", "kept", "refused")}
            print(model, case, json.dumps(shown), flush=True)


# --- tables for docs/evaluation.md, from the result files ---------------------------------


def _num(value: float, metric: str, like: float | None = None) -> str:
    """Errors are stored negative (higher is better); shown positive, as people read them.
    Decimals follow `like` (the case's original score), so one row uses one precision."""
    shown = -value if metric.startswith("neg_") else value
    return f"{shown:.3f}" if abs(value if like is None else like) < 10 else f"{shown:.1f}"


def tables() -> str:
    tuned = json.loads((RESULTS / "tuners.json").read_text())
    lines = []
    for title, cases in (("Clean cases", CASES[:4]), ("Leaky cases", CASES[4:])):
        lines += [
            f"**{title}** (test set; tuners: mean of 3 seeds, [min, max])",
            "",
            "| Case | Metric | Original | boostlens | Optuna, same | Optuna, 50 | FLAML, same "
            "| FLAML, 50 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for case in cases:
            records = tuned[case]
            own = next(r for r in records if r["method"] == "boostlens")
            metric = own["metric"]
            name = metric.removeprefix("neg_").replace("root_mean_squared_error", "RMSE")
            name = name.replace("average_precision", "AP")
            row = [case, name, _num(own["test_original"], metric)]
            row.append(f"{_num(own['test_final'], metric)} ({own['trials']} trials)")
            for method in ("optuna", "flaml"):
                for budget in ("same", "big"):
                    xs = [
                        r["test_final"]
                        for r in records
                        if (r["method"], r["budget"]) == (method, budget)
                    ]
                    like = own["test_original"]
                    low, high = (_num(x, metric, like) for x in sorted((min(xs), max(xs)), key=abs))
                    span = f" [{low}, {high}]" if low != high else ""
                    row.append(_num(sum(xs) / len(xs), metric, like) + span)
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines += [
        "**Seconds per run** (mean)",
        "",
        "| Case | boostlens | Optuna, same | Optuna, 50 | FLAML, same | FLAML, 50 |",
        "|---|---|---|---|---|---|",
    ]
    for case in CASES:
        records = tuned[case]
        row = [case, f"{next(r for r in records if r['method'] == 'boostlens')['seconds']:.0f}"]
        for method in ("optuna", "flaml"):
            for budget in ("same", "big"):
                xs = [
                    r["seconds"] for r in records if (r["method"], r["budget"]) == (method, budget)
                ]
                row.append(f"{sum(xs) / len(xs):.0f}")
        lines.append("| " + " | ".join(row) + " |")

    answers = json.loads((RESULTS / "llms.json").read_text())[MODEL]
    lines += [
        "",
        f"**Planted cases** ({MODEL}, one `suggest()` each)",
        "",
        "| Case | Passed | What the plan did |",
        "|---|---|---|",
    ]
    for case in PLANTED:
        record = answers[case]
        lines.append(f"| {case} | {'yes' if record['passed'] else 'no'} | {record['note']} |")
    lines += [
        "",
        f"**Real cases** ({MODEL}, one `suggest()`, then `apply()`)",
        "",
        "| Case | Items | Advice | Refused | Tested | Kept | Test: original -> final |",
        "|---|---|---|---|---|---|---|",
    ]
    for case in CASES:
        r = answers[case]
        kept = ", ".join(r["kept"]) or "nothing"
        scores = f"{_num(r['test_original'], r['metric'])} -> {_num(r['test_final'], r['metric'])}"
        lines.append(
            f"| {case} | {r['experiments']} | {r['advice']} | {r['refused']} | {r['tested']} "
            f"| {kept} | {scores} |"
        )
    records = list(answers.values())
    first = sum(r["valid_first_try"] for r in records)
    tokens_in = sum(r["prompt_tokens"] for r in records)
    tokens_out = sum(r["completion_tokens"] for r in records)
    lines += [
        "",
        f"Valid JSON on the first try: {first} of {len(records)}. "
        f"Items refused by code: {sum(r['refused'] for r in records)}. "
        f"Tokens: {tokens_in} in, {tokens_out} out.",
    ]
    return "\n".join(lines)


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
    parser.add_argument("command", choices=["tuners", "llms", "tables"])
    parser.add_argument("--smoke", action="store_true", help="synthetic data, 3 trials, free")
    parser.add_argument("--pay", action="store_true", help="allow paid LLM calls on cache misses")
    parser.add_argument("--dry-run", action="store_true", help="llms: token estimate only")
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--cases", nargs="+", choices=[*datasets.CASES, *PLANTED])
    args = parser.parse_args()
    if args.command == "tables":
        print(tables())
    elif args.command == "llms":
        llms(args.cases or [*PLANTED, *CASES], args.models, args.pay, args.dry_run)
    elif args.smoke:
        smoke()
    else:
        tuners(args.cases or CASES, args.pay)


if __name__ == "__main__":
    sys.exit(main())
