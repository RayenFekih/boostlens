"""Test experiments on the folds `diagnose()` uses, and decide which ones to keep.

Two kinds of step are not judged by score, because the score cannot say whether they are right:
constraints you declared, and corrections you confirmed. They run first. Everything else is judged
by one rule: accept a change only if it beats the best so far by more than the fold noise and a
minimum size. This module never changes the user's model or data.
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import get_scorer

from boostlens.advisor import DEFAULTS, SuggestionError, check_proposal
from boostlens.diagnostics import refit_template
from boostlens.features import FeatureSpec, add_columns
from boostlens.report import Estimate, Experiment, Plan, Report, Result, Trial

if TYPE_CHECKING:
    from boostlens.lens import BoostLens

# The findings whose features the user can confirm are invalid.
CORRECTABLE = {
    "leakage": "you confirmed this is not known when you predict",
    "id_like_columns": "you confirmed this is an identifier, not a predictor",
    "split_columns": "you confirmed this means nothing for the rows you predict on",
}


@dataclass
class Config:
    """A model setup: parameter changes on top of the user's model, features removed and added."""

    params: dict = field(default_factory=dict)
    removed: list[str] = field(default_factory=list)
    added: list[FeatureSpec] = field(default_factory=list)

    def key(self) -> tuple:
        return (
            tuple(sorted(self.params.items())),
            tuple(sorted(self.removed)),
            frozenset(self.added),
        )

    def raw(self, lens: BoostLens) -> list[str]:
        """The user's features still in use."""
        return [f for f in lens.features if f not in self.removed]

    def features(self, lens: BoostLens) -> list[str]:
        """Every feature the model trains on: the user's still in use, then the new ones."""
        return [*self.raw(lens), *(spec.name for spec in self.added)]

    def rows(self, X: pd.DataFrame, lens: BoostLens) -> pd.DataFrame:
        """The model's columns for the rows of X."""
        return add_columns(X, self.added)[self.features(lens)]

    def but(self, params=None, removed=(), added=None) -> Config:
        """A copy with more parameter changes, more features removed, or new `added`."""
        return Config(
            {**self.params, **(params or {})},
            [*self.removed, *removed],
            list(self.added if added is None else added),
        )


@dataclass(frozen=True)
class Scores:
    train: np.ndarray  # one score per fold, higher is better
    validation: np.ndarray
    size: float  # serialized model size in bytes, averaged over folds
    n_features: int


@dataclass
class Run:
    """The state of one `apply()` or `auto()` session. `finish()` turns it into a `Result`."""

    config: Config
    trials: list[Trial]
    baselines: dict  # measures before and after each precondition
    assumptions: list[str]
    evaluator: Evaluator
    best: Scores | None = None  # scores of `config`
    flagged: dict = field(default_factory=dict)  # correctable features in the first report
    constants: set = field(default_factory=set)  # constant columns in the first report
    over: bool = False  # the setup is still over max_model_bytes
    tested: int = 0  # experiments trained and judged
    seconds: float | None = None  # the time limit, for messages


class Evaluator:
    """Scores a configuration on the lens's folds. Results are cached, so no refit repeats."""

    def __init__(self, lens: BoostLens):
        self.lens = lens
        self.template, self.fixed_rounds = refit_template(lens.model)
        self.seeded = self.template.random_state is None
        if self.seeded:  # one seed for every candidate, so differences are not seed noise
            self.template.set_params(random_state=lens.random_state)
        self.scorer = get_scorer(lens.metric)
        self._cache: dict[tuple, Scores] = {}

    def score(self, config: Config) -> Scores:
        key = config.key()
        if key not in self._cache:
            lens = self.lens
            X = config.rows(lens._X, lens)
            train, validation, sizes = [], [], []
            for fit_rows, held_out in lens._folds:
                model = clone(self.template).set_params(**config.params)
                model.fit(X.iloc[fit_rows], lens._y[fit_rows], verbose=False)
                train.append(self.scorer(model, X.iloc[fit_rows], lens._y[fit_rows]))
                validation.append(self.scorer(model, X.iloc[held_out], lens._y[held_out]))
                sizes.append(len(model.get_booster().save_raw(raw_format="ubj")))
            self._cache[key] = Scores(
                np.array(train), np.array(validation), float(np.mean(sizes)), X.shape[1]
            )
        return self._cache[key]


def measure(scores: Scores) -> dict:
    return {
        "train": float(scores.train.mean()),
        "validation": float(scores.validation.mean()),
        "validation_std": float(scores.validation.std(ddof=1)),
        "gap": float((scores.train - scores.validation).mean()),
        "size": scores.size,
        "features": scores.n_features,
    }


def _show(metric: str, value: float) -> str:
    """Errors are stored negated so higher is better; show them as the error."""
    return f"{-value:.4g}" if metric.startswith("neg_") else f"{value:.4g}"


def trade(metric: str, before: Scores, after: Scores) -> str:
    """What was given up or gained, e.g. 'score -0.010 (0.985 to 0.975), 11 to 8 features'."""
    b, a = before.validation.mean(), after.validation.mean()
    parts = []
    if a != b:
        word = "error" if metric.startswith("neg_") else "score"
        change = (b - a) if metric.startswith("neg_") else (a - b)
        parts.append(f"{word} {change:+.3g} ({_show(metric, b)} to {_show(metric, a)})")
    if before.n_features != after.n_features:
        parts.append(f"{before.n_features} to {after.n_features} features")
    ratio = before.size / after.size
    if ratio > 1.05:
        parts.append(f"model {ratio:.1f}x smaller")
    elif ratio < 0.95:
        parts.append(f"model {1 / ratio:.1f}x larger")
    return ", ".join(parts) or "no change in score, features or size"


def judge(lens: BoostLens, best: Scores, candidate: Scores) -> tuple[bool, str, float, float]:
    """The one rule. Returns (accepted, reason, gain, noise)."""
    metric, settings = lens.metric, lens.settings
    error = metric.startswith("neg_")
    noun = metric.removeprefix("neg_")
    differences = candidate.validation - best.validation
    gain = float(differences.mean())
    noise = settings.noise_multiplier * float(differences.std(ddof=1))
    base = float(best.validation.mean())
    minimum = settings.min_gain_relative * abs(base) if error else settings.min_gain
    now = float(candidate.validation.mean())
    moved = f"{_show(metric, base)} to {_show(metric, now)}"
    if _show(metric, base) == _show(metric, now):  # too small to see in 4 digits
        moved = f"by {abs(base - now):.2g} from {_show(metric, base)}"
    if gain > noise and gain > minimum:
        return (
            True,
            f"validation {noun} {moved}: better by {abs(gain):.2g}, more than the noise "
            f"{noise:.2g} and the minimum {minimum:.2g}",
            gain,
            noise,
        )
    if gain < 0:
        verdict = f"validation {noun} {'rose' if error else 'fell'} {moved}"
    elif gain == 0:
        verdict = "no effect on the score"
    elif gain <= noise:
        verdict = f"validation did not improve beyond noise (+{gain:.2g}, noise {noise:.2g})"
    else:
        verdict = f"the gain {gain:.2g} is under the minimum size {minimum:.2g}"
    gap_before = float((best.train - best.validation).mean())
    gap_after = float((candidate.train - candidate.validation).mean())
    if gap_before - gap_after > minimum and gain <= noise:
        return False, f"gap fell {gap_before:.2g} to {gap_after:.2g}, but {verdict}", gain, noise
    return False, verdict, gain, noise


def _setting(params: dict, name: str):
    """The value a parameter has now; XGBoost's default when the model leaves it unset."""
    value = params.get(name)
    return DEFAULTS.get(name) if value is None else value


def _flagged(report: Report) -> dict[str, tuple[str, str | None]]:
    """Features the report flagged as correctable: name -> (check, question)."""
    found: dict[str, tuple[str, str | None]] = {}
    for finding in report.findings:
        if finding.check not in CORRECTABLE:
            continue
        evidence = finding.evidence
        names = [evidence["feature"]] if "feature" in evidence else evidence.get("top_features", [])
        for name in names:
            found.setdefault(name, (finding.check, finding.question))
    return found


def _check_invalid(lens: BoostLens, invalid: list[str], flagged: dict) -> None:
    context = lens.context
    for name in invalid:
        if name in context.constraints.keep:
            raise ValueError(
                f"'{name}' is in constraints.keep, so it cannot also be invalid. "
                "Resolve the contradiction in the context."
            )
        if name in flagged:
            continue
        if name in (context.time_column, context.group_column):
            raise ValueError(
                f"'{name}' defines the split. It can only be confirmed invalid when the model "
                "uses it as a feature and diagnose() raised a split_columns finding."
            )
        raise ValueError(
            f"diagnose() raised no leakage, id_like_columns or split_columns finding for "
            f"'{name}'. If the model must never use it, put it in "
            "Context(constraints=Constraints(exclude=[...]))."
        )


def begin(lens: BoostLens, invalid: list[str] | tuple = ()) -> Run:
    """Measure the user's setup, then apply constraints and confirmed corrections, in that order."""
    invalid = list(dict.fromkeys(invalid))
    report = lens._report or lens.diagnose()
    flagged = _flagged(report)
    _check_invalid(lens, invalid, flagged)
    constants = {
        name
        for f in report.findings
        if f.check == "constant_columns"
        for name in f.evidence["features"]
    }
    evaluator = Evaluator(lens)
    run = Run(Config(), [], {}, [], evaluator, flagged=flagged, constants=constants)
    run.best = evaluator.score(run.config)
    run.baselines["original"] = measure(run.best)
    context, metric = lens.context, lens.metric

    def step(kind, features, finding, question, reason, candidate_config):
        candidate = evaluator.score(candidate_config)
        if candidate.n_features == 0:
            raise ValueError("Nothing would be left of the model's features.")
        run.trials.append(
            Trial(
                kind=kind,
                decision="accepted",
                reason=reason,
                features=features,
                finding=finding,
                question=question,
                params=dict(candidate_config.params),
                removed=list(candidate_config.removed),
                added=[spec.name for spec in candidate_config.added],
                before=measure(run.best),
                after=measure(candidate),
                fold_scores=[float(v) for v in candidate.validation],
                trade=trade(metric, run.best, candidate),
            )
        )
        run.best, run.config = candidate, candidate_config

    excluded = [f for f in context.constraints.exclude if f in lens.features]
    if excluded:
        step(
            "constraint",
            excluded,
            "excluded_features",
            None,
            f"{', '.join(excluded)} in constraints.exclude, so the model may not use "
            f"{'it' if len(excluded) == 1 else 'them'}",
            run.config.but(removed=excluded),
        )
        run.baselines["after_constraints"] = measure(run.best)

    for check, why in CORRECTABLE.items():
        names = [n for n in invalid if flagged[n][0] == check]
        if not names:
            continue
        question = next(flagged[n][1] for n in names)
        step(
            "correction",
            names,
            check,
            question,
            f"{', '.join(names)} removed ({why}). Not judged by score; the new score is the "
            "honest baseline",
            run.config.but(removed=names),
        )
    if invalid:
        run.baselines["after_corrections"] = measure(run.best)
    limit = context.constraints.max_model_bytes
    run.over = limit is not None and run.best.size > limit
    return run


def test_plan(
    lens: BoostLens,
    run: Run,
    experiments: list[Experiment],
    deadline: float,
    budget: int | None = None,
    round_: int = 0,
) -> int:
    """Test each experiment against the best so far; update `run`. Returns how many were kept.

    `deadline` is a `time.monotonic()` value; `budget` caps experiments trained in the whole run.
    """
    context, metric = lens.context, lens.metric
    evaluator = run.evaluator
    limit = context.constraints.max_model_bytes
    current = {**evaluator.template.get_params()}
    kept = 0

    def record(experiment, decision, reason, config=None, **fields):
        config = config or run.config
        run.trials.append(
            Trial(
                kind="experiment",
                decision=decision,
                reason=reason,
                experiment=experiment,
                params=dict(config.params),
                removed=list(config.removed),
                added=[spec.name for spec in config.added],
                before=measure(run.best),
                round=round_,
                **fields,
            )
        )

    for experiment in experiments:
        began = time.monotonic()
        config = run.config
        if began > deadline:
            record(experiment, "skipped", f"time limit of {run.seconds:g} s reached")
            continue
        if experiment.kind == "advice":
            record(experiment, "skipped", "advice cannot be tested")
            continue
        if budget is not None and run.tested >= budget:
            record(experiment, "skipped", f"trial budget of {budget} used")
            continue
        remaining = config.features(lens)
        columns = lens._columns(config.raw(lens), config.added)
        if experiment.kind == "drop_features":
            new = [n for n in experiment.features if n in remaining]
            if not new:
                record(experiment, "skipped", "already removed")
                continue
            proposal = {"kind": "drop_features", "reason": experiment.reason, "features": new}
        elif experiment.kind == "add_feature":
            spec = experiment.feature
            if spec in config.added:
                record(experiment, "skipped", "already added")
                continue
            proposal = {
                "kind": "add_feature",
                "reason": experiment.reason,
                "op": spec.op,
                "inputs": list(spec.inputs),
                "part": spec.part,
            }
        else:
            changed = {
                name: value
                for name, value in experiment.params.items()
                if config.params.get(name, _setting(current, name)) != value
            }
            if not changed:
                record(experiment, "skipped", "no change: the model already has these values")
                continue
            proposal = {"kind": "set_params", "reason": experiment.reason, "params": changed}
        try:
            check_proposal(proposal, remaining, context, lens.classifier, columns)
        except ValueError as error:
            record(experiment, "rejected", str(error))
            continue
        if experiment.kind == "drop_features":  # a new feature is dropped by removing its spec
            names = {spec.name for spec in config.added}
            candidate_config = config.but(
                removed=[n for n in new if n not in names],
                added=[spec for spec in config.added if spec.name not in new],
            )
        elif experiment.kind == "add_feature":
            candidate_config = config.but(added=[*config.added, spec])
        else:
            candidate_config = config.but(params=changed)
        candidate = evaluator.score(candidate_config)
        run.tested += 1
        accepted, reason, gain, noise = judge(lens, run.best, candidate)
        shared = dict(
            after=measure(candidate),
            fold_scores=[float(v) for v in candidate.validation],
            gain=gain,
            noise=noise,
            seconds=time.monotonic() - began,
        )
        if limit is not None and candidate.size > limit:
            record(
                experiment,
                "rejected",
                f"the model would be {candidate.size:,.0f} bytes, over max_model_bytes {limit:,}",
                **shared,
            )
            continue
        line = None
        if run.over:  # the starting model breaks max_model_bytes: the first fix inside it wins
            accepted = True
            line = trade(metric, run.best, candidate)
            reason = f"brings the model inside max_model_bytes {limit:,}, not judged by score"
            run.over = False
        if not accepted:
            if experiment.kind == "drop_features" and set(new) <= run.constants:
                reason = "no effect: the model never splits on a constant column"
            elif experiment.kind == "drop_features" and any(n in run.flagged for n in new):
                names = ", ".join(n for n in new if n in run.flagged)
                reason += (
                    f". If {names} cannot be known when you predict, confirm it with "
                    f"invalid=[...] instead of judging it by score"
                )
            record(experiment, "rejected", reason, **shared)
            continue
        record(experiment, "accepted", reason, candidate_config, trade=line, **shared)
        run.best, run.config = candidate, candidate_config
        kept += 1
    return kept


def conclude(lens: BoostLens, run: Run) -> None:
    """The assumptions behind every score in the run."""
    evaluator = run.evaluator
    if evaluator.seeded:
        run.assumptions.append(
            f"Your model has no random_state, so every refit uses {lens.random_state}; "
            "differences are then not seed noise."
        )
    if evaluator.fixed_rounds:
        run.assumptions.append(
            f"The model used early stopping, so refits train exactly {evaluator.fixed_rounds} "
            "rounds."
        )
    run.assumptions.append(
        "I don't know whether the model was trained with sample_weight, so refits use none."
    )
    if run.over:
        limit = lens.context.constraints.max_model_bytes
        run.assumptions.append(f"The model is still over max_model_bytes {limit:,}.")


def apply_plan(
    lens: BoostLens,
    experiments: Plan | list[Experiment],
    invalid: list[str] | tuple = (),
    max_seconds: float | None = None,
) -> Run:
    """Constraints, then corrections, then each experiment in order. Never touches the test set."""
    seconds = lens.settings.max_seconds if max_seconds is None else max_seconds
    deadline = time.monotonic() + seconds
    items = list(experiments.experiments if isinstance(experiments, Plan) else experiments)
    run = begin(lens, invalid)
    run.seconds = seconds
    test_plan(lens, run, items, deadline)
    conclude(lens, run)
    return run


def _literal_params(model) -> dict:
    """The model's parameters that are plain values, for `to_python()`. Unset ones are left out."""
    kept = {}
    for name, value in model.get_params().items():
        if value is None or name in ("callbacks", "early_stopping_rounds"):
            continue
        try:
            ast.literal_eval(repr(value))
        except (ValueError, SyntaxError):
            continue
        kept[name] = value
    return kept


def finish(lens: BoostLens, run: Run) -> Result:
    """Refit the original setup and the winner on all development rows, score both on the test set.

    The locked test set is used here once and never decides anything.
    """
    evaluator, config = run.evaluator, run.config
    test = {}
    for key, setup in (("original", Config()), ("final", config)):
        model = clone(evaluator.template).set_params(**setup.params)
        model.fit(setup.rows(lens._X, lens), lens._y, verbose=False)
        test[key] = float(evaluator.scorer(model, setup.rows(lens._X_test, lens), lens._y_test))
        if key == "final":
            winner = model
    assumptions = [
        *run.assumptions,
        "Test scores come from refits on the development rows only, so your own model, which may "
        "have seen the test rows, is not scored.",
    ]
    return Result(
        metric=lens.metric,
        trials=run.trials,
        baselines=run.baselines,
        params=dict(config.params),
        removed=list(config.removed),
        features=config.features(lens),
        added=list(config.added),
        test=test,
        assumptions=assumptions,
        model_class=type(winner).__name__,
        model_params=_literal_params(winner),
        model=winner,
    )


# --- auto() ----------------------------------------------------------------------------------

TRIED_SHOWN = 15  # changes listed to the LLM in later rounds
OUTPUT_TOKENS = 4000  # worst-case answer size when the LLM object does not say


def _prices(llm) -> tuple[float, float] | None:
    price_input = getattr(llm, "price_input", None)
    price_output = getattr(llm, "price_output", None)
    return None if price_input is None or price_output is None else (price_input, price_output)


def _cost(prices, prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens * prices[0] + completion_tokens * prices[1]) / 1e6


def _tried(run: Run) -> list[dict]:
    """The changes tested so far, for the LLM: what, the decision and the gain. No values."""
    tried = []
    for trial in run.trials:
        if trial.kind != "experiment" or trial.decision == "skipped" or trial.experiment is None:
            continue
        item = {"change": trial.experiment.what, "decision": trial.decision}
        if trial.gain is None:  # refused by a rule before training
            item["why"] = trial.reason[:150]
        else:
            item["gain"] = round(trial.gain, 4)
        tried.append(item)
    return tried[-TRIED_SHOWN:]


def child_lens(lens: BoostLens, run: Run) -> BoostLens:
    """A lens of the current best setup, to diagnose it and ask about it. Same rows and folds."""
    from boostlens.lens import BoostLens

    config = run.config
    model = clone(run.evaluator.template).set_params(**config.params)
    model.fit(config.rows(lens._X, lens), lens._y, verbose=False)
    child = BoostLens(
        model,
        add_columns(lens._X, config.added),
        lens._y,
        lens.metric,
        X_test=add_columns(lens._X_test, config.added),
        y_test=lens._y_test,
        context=lens.context,
        settings=lens.settings,
        random_state=lens.random_state,
    )
    child.llm = lens.llm
    child._added = tuple(config.added)
    return child


def _open_questions(reports: list[Report], invalid: list[str], result: Result) -> list[str]:
    """Questions about your features the final model still uses, that `invalid` did not answer.

    A new feature is left out: it is known whenever its inputs are, and they are asked about.
    """
    new = {spec.name for spec in result.added}
    questions = []
    for report in reports:
        for name, (_, question) in _flagged(report).items():
            if name in invalid or name in new or name not in result.features:
                continue
            text = question or f"'{name}' looks like an identifier: is it a real predictor?"
            if text not in questions:
                questions.append(text)
    return questions


def auto_run(
    lens: BoostLens,
    invalid: list[str],
    budget_trials: int,
    max_rounds: int,
    max_cost_usd: float,
    max_seconds: float | None,
    dry_run: bool,
) -> Result | Estimate:
    """Rounds of diagnose, suggest and test, each on the best setup so far. See BoostLens.auto."""
    llm = lens.llm
    prices = _prices(llm)
    output = getattr(llm, "max_tokens", None) or OUTPUT_TOKENS
    if dry_run:
        request = lens._ask(dry_run=True)
        calls = 2 * max_rounds
        cost = None if prices is None else calls * _cost(prices, request.input_tokens, output)
        return Estimate(
            max_rounds,
            request.input_tokens,
            output,
            calls,
            cost,
            max_cost_usd,
            budget_trials * len(lens._folds),
        )
    if llm is None:
        raise SuggestionError(
            "No LLM configured: pass llm='<model name>' or an object with complete().", [], {}
        )
    seconds = lens.settings.max_seconds if max_seconds is None else max_seconds
    deadline = time.monotonic() + seconds
    run = begin(lens, invalid)
    run.seconds = seconds
    reports = [lens._report]
    rounds: list[dict] = []
    spent = 0.0
    stopped = f"max_rounds ({max_rounds}) reached"
    for number in range(1, max_rounds + 1):
        if time.monotonic() > deadline:
            stopped = f"time limit of {seconds:g} s reached"
            break
        if run.tested >= budget_trials:
            stopped = f"trial budget of {budget_trials} used"
            break
        child = child_lens(lens, run)
        reports.append(child.diagnose())
        tried = _tried(run)
        if prices is not None:
            request = child._ask(tried, dry_run=True)
            worst = 2 * _cost(prices, request.input_tokens, output)
            if spent + worst > max_cost_usd:
                stopped = (
                    f"the next round could cost up to {worst:.4f} USD, more than the "
                    f"{max_cost_usd - spent:.4f} left of max_cost_usd"
                )
                break
        try:
            plan = child._ask(tried)
        except SuggestionError as error:
            usage = error.usage
            if prices is not None and usage:
                spent += _cost(prices, usage["prompt_tokens"], usage["completion_tokens"])
            stopped = f"no usable answer from the LLM in round {number} ({error})"
            break
        usage = plan.usage
        cost = (
            None
            if prices is None
            else _cost(prices, usage["prompt_tokens"], usage["completion_tokens"])
        )
        spent += cost or 0.0
        kept = test_plan(lens, run, plan.experiments, deadline, budget_trials, number)
        rounds.append(
            {
                "round": number,
                "calls": usage["calls"],
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "cost_usd": cost,
                "proposed": len(plan.experiments),
                "refused": len(plan.rejected),
                "accepted": kept,
            }
        )
        if kept == 0:
            stopped = f"round {number} kept no change"
            break
    conclude(lens, run)
    if prices is None:
        run.assumptions.append(
            "No LLM prices set, so cost was counted as 0 and max_cost_usd could not stop the run."
        )
    result = finish(lens, run)
    result.rounds = rounds
    result.stopped = stopped
    result.cost_usd = None if prices is None else spent
    result.open_questions = _open_questions(reports, invalid, result)
    return result
