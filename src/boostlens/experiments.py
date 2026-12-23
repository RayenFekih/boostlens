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

from boostlens.advisor import DEFAULTS, check_proposal
from boostlens.diagnostics import refit_template
from boostlens.features import FeatureSpec, add_columns
from boostlens.report import Experiment, Plan, Report, Result, Trial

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
    """What `apply_plan` found. `BoostLens.apply()` turns it into a `Result`."""

    config: Config
    trials: list[Trial]
    baselines: dict  # measures before and after each precondition
    assumptions: list[str]
    evaluator: Evaluator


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


def apply_plan(
    lens: BoostLens,
    experiments: Plan | list[Experiment],
    invalid: list[str] | tuple = (),
    max_seconds: float | None = None,
) -> Run:
    """Constraints, then corrections, then each experiment in order. Never touches the test set."""
    started = time.monotonic()
    seconds = lens.settings.max_seconds if max_seconds is None else max_seconds
    items = list(experiments.experiments if isinstance(experiments, Plan) else experiments)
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
    context, metric = lens.context, lens.metric
    evaluator = Evaluator(lens)
    config = Config()
    best = evaluator.score(config)
    baselines = {"original": measure(best)}
    trials: list[Trial] = []

    def step(kind, features, finding, question, reason, candidate_config):
        nonlocal best, config
        candidate = evaluator.score(candidate_config)
        if candidate.n_features == 0:
            raise ValueError("Nothing would be left of the model's features.")
        trials.append(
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
                before=measure(best),
                after=measure(candidate),
                fold_scores=[float(v) for v in candidate.validation],
                trade=trade(metric, best, candidate),
            )
        )
        best, config = candidate, candidate_config

    excluded = [f for f in context.constraints.exclude if f in lens.features]
    if excluded:
        step(
            "constraint",
            excluded,
            "excluded_features",
            None,
            f"{', '.join(excluded)} in constraints.exclude, so the model may not use "
            f"{'it' if len(excluded) == 1 else 'them'}",
            config.but(removed=excluded),
        )
        baselines["after_constraints"] = measure(best)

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
            config.but(removed=names),
        )
    if invalid:
        baselines["after_corrections"] = measure(best)

    limit = context.constraints.max_model_bytes
    over = limit is not None and best.size > limit
    current = {**evaluator.template.get_params()}

    def skipped(experiment, reason, kind="experiment"):
        trials.append(
            Trial(
                kind=kind,
                decision="skipped",
                reason=reason,
                experiment=experiment,
                params=dict(config.params),
                removed=list(config.removed),
                added=[spec.name for spec in config.added],
                before=measure(best),
            )
        )

    def rejected(experiment, reason, **fields):
        trials.append(
            Trial(
                kind="experiment",
                decision="rejected",
                reason=reason,
                experiment=experiment,
                params=dict(config.params),
                removed=list(config.removed),
                added=[spec.name for spec in config.added],
                before=measure(best),
                **fields,
            )
        )

    for experiment in items:
        began = time.monotonic()
        if began - started > seconds:
            skipped(experiment, f"time limit of {seconds:g} s reached")
            continue
        if experiment.kind == "advice":
            skipped(experiment, "advice cannot be tested")
            continue
        remaining = config.features(lens)
        columns = lens._columns(config.raw(lens), config.added)
        if experiment.kind == "drop_features":
            new = [n for n in experiment.features if n in remaining]
            if not new:
                skipped(experiment, "already removed")
                continue
            proposal = {"kind": "drop_features", "reason": experiment.reason, "features": new}
        elif experiment.kind == "add_feature":
            spec = experiment.feature
            if spec in config.added:
                skipped(experiment, "already added")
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
                skipped(experiment, "no change: the model already has these values")
                continue
            proposal = {"kind": "set_params", "reason": experiment.reason, "params": changed}
        try:
            check_proposal(proposal, remaining, context, lens.classifier, columns)
        except ValueError as error:
            rejected(experiment, str(error))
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
        shared = dict(
            after=measure(candidate),
            fold_scores=[float(v) for v in candidate.validation],
            seconds=time.monotonic() - began,
        )
        inside = limit is None or candidate.size <= limit
        accepted, reason, gain, noise = judge(lens, best, candidate)
        shared |= {"gain": gain, "noise": noise}
        line = None
        if not inside:
            rejected(
                experiment,
                f"the model would be {candidate.size:,.0f} bytes, over max_model_bytes {limit:,}",
                **shared,
            )
            continue
        if over:  # the starting model breaks max_model_bytes: the first fix inside the limit wins
            accepted = True
            line = trade(metric, best, candidate)
            reason = f"brings the model inside max_model_bytes {limit:,}, not judged by score"
            over = False
        if not accepted:
            if experiment.kind == "drop_features" and set(new) <= constants:
                reason = "no effect: the model never splits on a constant column"
            elif experiment.kind == "drop_features" and any(n in flagged for n in new):
                names = ", ".join(n for n in new if n in flagged)
                reason += (
                    f". If {names} cannot be known when you predict, confirm it with "
                    f"invalid=[...] instead of judging it by score"
                )
            rejected(experiment, reason, **shared)
            continue
        trials.append(
            Trial(
                kind="experiment",
                decision="accepted",
                reason=reason,
                experiment=experiment,
                params=dict(candidate_config.params),
                removed=list(candidate_config.removed),
                added=[spec.name for spec in candidate_config.added],
                before=measure(best),
                trade=line,
                **shared,
            )
        )
        best, config = candidate, candidate_config

    assumptions = []
    if evaluator.seeded:
        assumptions.append(
            f"Your model has no random_state, so every refit uses {lens.random_state}; "
            "differences are then not seed noise."
        )
    if evaluator.fixed_rounds:
        assumptions.append(
            f"The model used early stopping, so refits train exactly {evaluator.fixed_rounds} "
            "rounds."
        )
    assumptions.append(
        "I don't know whether the model was trained with sample_weight, so refits use none."
    )
    if over:
        assumptions.append(f"The model is still over max_model_bytes {limit:,}.")
    return Run(config, trials, baselines, assumptions, evaluator)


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
