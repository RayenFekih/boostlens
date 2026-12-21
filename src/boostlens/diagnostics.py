"""The rule-based checks.

`collect` refits the model on each fold once and keeps the results in an `Evidence` object. A
check is a function from that evidence to a list of findings. To add one, write it and list it
in `CHECKS`.

All scores follow scikit-learn's convention that higher is better, so errors are negative.
"""

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import get_scorer
from xgboost import XGBModel

from boostlens.report import Finding

CURVE_POINTS = 25  # how many boosting rounds are scored along the way


@dataclass(frozen=True)
class Thresholds:
    """A problem is reported when it exceeds both the fold-to-fold noise and a minimum size.

    The `_relative` sizes apply to `neg_*` metrics (errors and losses), whose scale depends on the
    data. The others apply to scores such as AUC or R².
    """

    noise_multiplier: float = 1.0  # times the standard deviation across folds
    gap: float = 0.07  # overfitting: train minus validation
    gap_relative: float = 0.25  # the same, as a share of the validation error
    skill: float = 0.2  # underfitting: share of the way from a no-feature guess to perfect
    rounds: float = 0.005  # boosting rounds: score lost after the peak, or still being gained
    rounds_relative: float = 0.02


@dataclass(frozen=True)
class Evidence:
    """Per fold results. Arrays have one entry per fold; `curve` is (folds, rounds scored)."""

    metric: str
    train: np.ndarray
    validation: np.ndarray
    baseline: np.ndarray  # validation score of a guess that ignores the features
    rounds: np.ndarray  # the boosting rounds scored in `curve`
    curve: np.ndarray  # validation score after that many rounds
    fixed_rounds: int | None  # set when early stopping was replaced by this round count
    thresholds: Thresholds

    @property
    def is_error(self) -> bool:
        return self.metric.startswith("neg_")

    @property
    def name(self) -> str:
        return self.metric.removeprefix("neg_")

    def show(self, score: float) -> str:
        """A score as the user thinks of it: errors as positive numbers."""
        return f"{-score if self.is_error else score:.3g}"

    def is_large(self, values: np.ndarray, minimum: float) -> bool:
        """Is the mean of per fold `values` above both the minimum and the noise?"""
        noise = self.thresholds.noise_multiplier * values.std(ddof=1)
        return bool(values.mean() > max(minimum, noise))


def collect(
    model: XGBModel,
    X: pd.DataFrame,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    metric: str,
    classifier: bool,
    thresholds: Thresholds,
) -> Evidence:
    template, fixed_rounds = _refit_template(model)
    scorer = get_scorer(metric)
    dummy = DummyClassifier(strategy="prior") if classifier else DummyRegressor()
    train_scores, validation_scores, baselines, fitted = [], [], [], []
    for train, validation in folds:
        fold_model = clone(template).fit(X.iloc[train], y[train], verbose=False)
        fitted.append((fold_model, X.iloc[validation], y[validation]))
        train_scores.append(scorer(fold_model, X.iloc[train], y[train]))
        validation_scores.append(scorer(fold_model, X.iloc[validation], y[validation]))
        guess = clone(dummy).fit(X.iloc[train], y[train])
        with warnings.catch_warnings():  # precision of a guess that never predicts 1, for example
            warnings.simplefilter("ignore")
            baselines.append(scorer(guess, X.iloc[validation], y[validation]))

    total = min(m.get_booster().num_boosted_rounds() for m, _, _ in fitted)
    rounds = np.unique(np.linspace(1, total, min(total, CURVE_POINTS)).round().astype(int))
    curve = [
        [scorer(_first_rounds(m, template, k), X_val, y_val) for k in rounds]
        for m, X_val, y_val in fitted
    ]
    return Evidence(
        metric=metric,
        train=np.array(train_scores),
        validation=np.array(validation_scores),
        baseline=np.array(baselines),
        rounds=rounds,
        curve=np.array(curve),
        fixed_rounds=fixed_rounds,
        thresholds=thresholds,
    )


def _refit_template(model: XGBModel) -> tuple[XGBModel, int | None]:
    """An unfitted copy of the model. Early stopping needs an `eval_set`, so it is replaced."""
    template = clone(model)
    best = getattr(model, "best_iteration", None)
    if best is None:
        return template, None
    template.set_params(early_stopping_rounds=None, callbacks=None, n_estimators=best + 1)
    return template, best + 1


def _first_rounds(model: XGBModel, template: XGBModel, rounds: int) -> XGBModel:
    """The same model, cut after `rounds` boosting rounds."""
    cut = clone(template)
    cut.load_model(model.get_booster()[: int(rounds)].save_raw())
    return cut


def overfitting(e: Evidence) -> list[Finding]:
    gap = e.train - e.validation
    if e.is_error:
        minimum = e.thresholds.gap_relative * abs(e.validation.mean())
    else:
        minimum = e.thresholds.gap
    if not e.is_large(gap, minimum):
        return []
    return [
        Finding(
            check="overfitting",
            severity="problem",
            message=f"The model does much better on data it learned from: {e.name} is "
            f"{e.show(e.train.mean())} in training and "
            f"{e.show(e.validation.mean())} in validation.",
            evidence={
                "train": float(e.train.mean()),
                "validation": float(e.validation.mean()),
                "gap_std": float(gap.std(ddof=1)),
            },
        )
    ]


def underfitting(e: Evidence) -> list[Finding]:
    # Skill: 0 is no better than the guess, 1 is perfect. The perfect error is 0, else the score 1.
    perfect = 0.0 if e.is_error else 1.0
    possible = perfect - e.baseline
    if (possible <= 0).any():
        return []
    skill = (e.train - e.baseline) / possible
    if not e.is_large(e.thresholds.skill - skill, 0.0):
        return []
    return [
        Finding(
            check="underfitting",
            severity="problem",
            message=f"Even on its own training data the model barely beats a guess that ignores "
            f"the features ({e.name} {e.show(e.train.mean())} against "
            f"{e.show(e.baseline.mean())}). Either the model is too limited or the features carry "
            "little signal.",
            evidence={
                "train": float(e.train.mean()),
                "baseline": float(e.baseline.mean()),
                "skill": float(skill.mean()),
            },
        )
    ]


def boosting_rounds(e: Evidence) -> list[Finding]:
    total = int(e.rounds[-1])
    if len(e.rounds) < 5:
        return []
    if e.is_error:
        minimum = e.thresholds.rounds_relative * abs(e.validation.mean())
    else:
        minimum = e.thresholds.rounds
    mean = e.curve.mean(axis=0)
    best = int(mean.argmax())
    late = int(np.searchsorted(e.rounds, 0.8 * total))  # start of the last fifth
    if e.is_large(e.curve[:, best] - e.curve[:, -1], minimum):
        message = (
            f"Too many boosting rounds: validation {e.name} peaks around round {e.rounds[best]} "
            f"({e.show(mean[best])}) and is {e.show(mean[-1])} after all {total}."
        )
        advised = int(e.rounds[best])
    elif e.is_large(e.curve[:, -1] - e.curve[:, late], minimum):
        message = (
            f"Possibly too few boosting rounds: validation {e.name} is still improving at the last "
            f"one ({e.show(mean[late])} at round {e.rounds[late]}, {e.show(mean[-1])} at {total})."
        )
        advised = None
    else:
        return []
    return [
        Finding(
            check="boosting_rounds",
            severity="warning",
            message=message,
            evidence={"rounds": total, "best_round": int(e.rounds[best]), "try_rounds": advised},
        )
    ]


CHECKS: list[Callable[[Evidence], list[Finding]]] = [overfitting, underfitting, boosting_rounds]
