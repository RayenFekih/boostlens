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
from sklearn.metrics import get_scorer, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import DMatrix, XGBClassifier, XGBModel, XGBRegressor

from boostlens.config import Settings
from boostlens.report import Finding


@dataclass(frozen=True)
class Evidence:
    """The development rows and what the fold models did with them.

    Score arrays have one entry per fold; `curve` is (folds, rounds scored).
    """

    data: pd.DataFrame  # every column given, including time and group
    y: np.ndarray
    features: list[str]
    excluded: list[str]  # features the user said must not be used
    classifier: bool
    strength: float  # AUC or R² of the whole model in validation
    alone: dict[str, float]  # AUC or R² of each feature on its own
    contribution: dict[str, float]  # each feature's share of the validation predictions
    needed: dict[str, float]  # score lost when one feature is shuffled; only if near-perfect
    minority_rows: list[int]  # rows of the rarer class in each validation fold (classifiers)
    shift_by: str | None  # "time", "groups" or "time and groups"; None when folds are random
    shift: np.ndarray | None  # per fold AUC of telling training rows from validation rows
    shifted: dict[str, float]  # how different each feature is: 0 identical, 1 no overlap
    metric: str
    train: np.ndarray
    validation: np.ndarray
    baseline: np.ndarray  # validation score of a guess that ignores the features
    rounds: np.ndarray  # the boosting rounds scored in `curve`
    curve: np.ndarray  # validation score after that many rounds
    fixed_rounds: int | None  # set when early stopping was replaced by this round count
    settings: Settings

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
        noise = self.settings.noise_multiplier * values.std(ddof=1)
        return bool(values.mean() > max(minimum, noise))


def collect(
    model: XGBModel,
    data: pd.DataFrame,
    features: list[str],
    excluded: list[str],
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    metric: str,
    classifier: bool,
    settings: Settings,
    time_column: str | None = None,
    group_column: str | None = None,
    seed: int = 0,
) -> Evidence:
    X = data[features]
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
    rounds = np.unique(np.linspace(1, total, min(total, settings.curve_points)).round().astype(int))
    curve = [
        [scorer(_first_rounds(m, template, k), X_val, y_val) for k in rounds]
        for m, X_val, y_val in fitted
    ]
    strength = float(np.mean([_strength(m, a, b, classifier) for m, a, b in fitted]))
    limit = settings.leak_model_auc if classifier else settings.leak_model_r2
    needed = _needed(fitted, features, classifier, seed) if strength >= limit else {}
    shift_by = " and ".join(
        label for label, column in (("time", time_column), ("groups", group_column)) if column
    )
    shift = _shift(model, X, data, group_column, folds, settings, seed) if shift_by else None
    rare = np.argmin(np.bincount(y.astype(int))) if classifier else None
    return Evidence(
        minority_rows=[int((y[val] == rare).sum()) for _, val in folds] if classifier else [],
        shift_by=shift_by or None,
        shift=None if shift is None else shift[0],
        shifted={} if shift is None else shift[1],
        data=data,
        y=y,
        features=features,
        excluded=excluded,
        classifier=classifier,
        strength=strength,
        needed=needed,
        alone={name: _alone(model, X[[name]], y, folds, classifier) for name in features},
        contribution=_contributions(model, fitted, features),
        metric=metric,
        train=np.array(train_scores),
        validation=np.array(validation_scores),
        baseline=np.array(baselines),
        rounds=rounds,
        curve=np.array(curve),
        fixed_rounds=fixed_rounds,
        settings=settings,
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


def _strength(model: XGBModel, X: pd.DataFrame, y: np.ndarray, classifier: bool) -> float:
    """AUC or R²: unlike the user's metric, both say how close to perfect a model is."""
    if classifier:
        return roc_auc_score(y, model.predict_proba(X)[:, 1])
    return r2_score(y, model.predict(X))


def _alone(model: XGBModel, column: pd.DataFrame, y, folds, classifier: bool) -> float:
    """How well a small model predicts the target from this one feature."""
    small = (XGBClassifier if classifier else XGBRegressor)(
        n_estimators=30,
        max_depth=3,
        enable_categorical=model.enable_categorical,
        missing=model.missing,
        n_jobs=model.n_jobs,
    )
    scores = []
    for train, validation in folds:
        small.fit(column.iloc[train], y[train])
        scores.append(_strength(small, column.iloc[validation], y[validation], classifier))
    return float(np.mean(scores))


def _needed(fitted, features: list[str], classifier: bool, seed: int) -> dict[str, float]:
    """How much each feature matters: the score lost when its values are shuffled."""
    rng = np.random.default_rng(seed)
    lost = dict.fromkeys(features, 0.0)
    for model, X, y in fitted:
        base = _strength(model, X, y, classifier)
        for name in features:
            shuffled = X.copy()
            shuffled[name] = X[name].iloc[rng.permutation(len(X))].set_axis(X.index)
            lost[name] += (base - _strength(model, shuffled, y, classifier)) / len(fitted)
    return lost


def _contributions(model: XGBModel, fitted, features: list[str]) -> dict[str, float]:
    """Each feature's share of the mean absolute SHAP value, over all validation rows."""
    total = np.zeros(len(features))
    for fold_model, X, _ in fitted:
        matrix = DMatrix(X, enable_categorical=model.enable_categorical, missing=model.missing)
        values = fold_model.get_booster().predict(matrix, pred_contribs=True)
        total += np.abs(values[:, :-1]).sum(axis=0)  # the last column is the bias
    share = total / total.sum() if total.sum() else total
    return dict(zip(features, share.tolist(), strict=True))


def _shift(model, X, data, group_column, folds, settings: Settings, seed: int):
    """Can a model tell training rows from validation rows? Returns AUC per fold and, for each
    feature, how different its values are between them."""
    rng = np.random.default_rng(seed)
    groups = None if group_column is None else pd.factorize(data[group_column])[0]
    small = XGBClassifier(
        n_estimators=30,
        max_depth=3,
        enable_categorical=model.enable_categorical,
        missing=model.missing,
        n_jobs=model.n_jobs,
    )
    aucs, distance = [], np.zeros(X.shape[1])
    k = settings.shift_inner_folds
    for train, validation in folds:
        if groups is not None and len(np.unique(groups[validation])) < k:
            return None  # too few groups to split them into inner folds
        rows = np.concatenate([train, validation])
        origin = np.r_[np.zeros(len(train)), np.ones(len(validation))].astype(int)
        if len(rows) > settings.shift_max_rows:
            keep = np.sort(rng.choice(len(rows), settings.shift_max_rows, replace=False))
            rows, origin = rows[keep], origin[keep]
        if groups is None:
            inner = StratifiedKFold(k, shuffle=True, random_state=seed)
        else:
            # Rows of one group must stay together, or the model just memorises the groups.
            # Training and validation groups are dealt out separately so every inner fold has both.
            fold_of_group = {}
            for part in (np.unique(groups[train]), np.unique(groups[validation])):
                fold_of_group.update(
                    zip(rng.permutation(part), np.arange(len(part)) % k, strict=True)
                )
            fold = np.array([fold_of_group[g] for g in groups[rows]])
            inner = [(np.flatnonzero(fold != j), np.flatnonzero(fold == j)) for j in range(k)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            chance = cross_val_predict(
                clone(small),
                X.iloc[rows],
                origin,
                cv=inner,
                method="predict_proba",
            )[:, 1]
        aucs.append(roc_auc_score(origin, chance))
        before, after = X.iloc[rows[origin == 0]], X.iloc[rows[origin == 1]]
        distance += [_distance(before[name], after[name]) for name in X.columns]
    mean = distance / len(folds)
    return np.array(aucs), dict(zip(X.columns, mean.tolist(), strict=True))


def _distance(before: pd.Series, after: pd.Series) -> float:
    """Largest gap between the two value distributions (KS for numbers, total variation else)."""
    missing = abs(before.isna().mean() - after.isna().mean())
    before, after = before.dropna(), after.dropna()
    if len(before) == 0 or len(after) == 0:
        return float(missing)
    if pd.api.types.is_numeric_dtype(before) and not pd.api.types.is_bool_dtype(before):
        a, b = np.sort(before.to_numpy(float)), np.sort(after.to_numpy(float))
        points = np.concatenate([a, b])
        cdf_a = np.searchsorted(a, points, side="right") / len(a)
        cdf_b = np.searchsorted(b, points, side="right") / len(b)
        return float(max(np.abs(cdf_a - cdf_b).max(), missing))
    share_a = before.astype(object).value_counts(normalize=True)
    share_b = after.astype(object).value_counts(normalize=True)
    gap = share_a.sub(share_b, fill_value=0).abs().sum() / 2
    return float(max(gap, missing))


def overfitting(e: Evidence) -> list[Finding]:
    gap = e.train - e.validation
    if e.is_error:
        minimum = e.settings.gap_relative * abs(e.validation.mean())
    else:
        minimum = e.settings.gap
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
    if not e.is_large(e.settings.skill - skill, 0.0):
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
        minimum = e.settings.rounds_relative * abs(e.validation.mean())
    else:
        minimum = e.settings.rounds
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


def leakage(e: Evidence) -> list[Finding]:
    """Results that are too good usually mean a feature already knows the answer."""
    kind = "AUC" if e.classifier else "R²"
    alone_limit = e.settings.leak_feature_auc if e.classifier else e.settings.leak_feature_r2
    model_limit = e.settings.leak_model_auc if e.classifier else e.settings.leak_model_r2
    findings = [
        Finding(
            check="leakage",
            severity="problem",
            message=f"'{name}' predicts the target almost perfectly on its own "
            f"({kind} {score:.3f}).",
            evidence={"feature": name, "score": score},
            question=f"Is '{name}' already known at the moment you make a prediction?",
        )
        for name, score in e.alone.items()
        if score >= alone_limit
    ]
    if findings:
        return findings

    if e.strength >= model_limit:
        needed = sorted(e.needed, key=e.needed.get, reverse=True)
        names = [n for n in needed[:3] if e.needed[n] >= 0.05 * e.needed[needed[0]]]
        top = ", ".join(f"'{name}'" for name in names)
        return [
            Finding(
                check="leakage",
                severity="warning",
                message=f"The model is almost perfect in validation ({kind} {e.strength:.3f}), "
                f"which is rare on real data. It would lose the most without {top}.",
                evidence={"score": e.strength, "top_features": names},
                question=(
                    f"Is {top} known at the moment you make a prediction?"
                    if len(names) == 1
                    else f"Are {top} all known at the moment you make a prediction?"
                ),
            )
        ]
    ranked = sorted(e.contribution, key=e.contribution.get, reverse=True)
    first = ranked[0]
    skilful = (e.validation > e.baseline).all()  # a dominant feature of a useless model is noise
    if len(ranked) > 1 and skilful and e.contribution[first] >= e.settings.dominance_share:
        return [
            Finding(
                check="leakage",
                severity="warning",
                message=f"'{first}' alone makes up {e.contribution[first]:.0%} of what the model "
                "uses to predict.",
                evidence={"feature": first, "share": e.contribution[first]},
                question=f"Is '{first}' already known at the moment you make a prediction?",
            )
        ]
    return []


def conflicting_labels(e: Evidence) -> list[Finding]:
    rows = e.data[e.features].assign(_target=e.y)
    target = rows.groupby(e.features, dropna=False, observed=True, sort=False)["_target"]
    spread = target.transform("max") - target.transform("min")
    limit = 0 if e.classifier else e.settings.conflict_spread * float(np.std(e.y))
    share = float((spread > limit).mean())
    if share <= e.settings.conflict_share:
        return []
    differ = "different labels" if e.classifier else "very different targets"
    return [
        Finding(
            check="conflicting_labels",
            severity="warning",
            message=f"{share:.1%} of rows have identical features but {differ}, so no model can "
            "get them all right. A feature that tells them apart may be missing.",
            evidence={"share": share},
        )
    ]


def constant_columns(e: Evidence) -> list[Finding]:
    constant = [name for name in e.features if e.data[name].nunique(dropna=False) <= 1]
    if not constant:
        return []
    return [
        Finding(
            check="constant_columns",
            severity="info",
            message=f"These features have a single value and add nothing: {', '.join(constant)}.",
            evidence={"features": constant},
        )
    ]


def duplicate_rows(e: Evidence) -> list[Finding]:
    share = float(e.data.assign(_target=e.y).duplicated().mean())
    if share <= e.settings.duplicate_share:
        return []
    return [
        Finding(
            check="duplicate_rows",
            severity="warning",
            message=f"{share:.1%} of rows repeat another row exactly. Copies on both sides of a "
            "split make validation look better than it is.",
            evidence={"share": share},
        )
    ]


def id_like_columns(e: Evidence) -> list[Finding]:
    findings = []
    for name in e.features:
        column = e.data[name]
        if pd.api.types.is_float_dtype(column) and not (column.dropna() % 1 == 0).all():
            continue  # measurements are naturally all different
        share = column.nunique() / len(column)
        if share >= e.settings.id_unique_share:
            findings.append(
                Finding(
                    check="id_like_columns",
                    severity="warning",
                    message=f"'{name}' is different on almost every row ({share:.0%}), like an "
                    "identifier. The model can memorise it, and new rows bring new values.",
                    evidence={"feature": name, "unique_share": share},
                )
            )
    return findings


def imbalance(e: Evidence) -> list[Finding]:
    if not e.classifier:
        return []
    counts = np.bincount(e.y.astype(int))
    share = float(counts.min() / counts.sum())
    findings = []
    if share < e.settings.imbalance_share:
        findings.append(
            Finding(
                check="imbalance",
                severity="info",
                message=f"Only {share:.1%} of rows ({counts.min()} of {counts.sum()}) belong to "
                "the rarer class.",
                evidence={"share": share, "rows": int(counts.min())},
            )
        )
        if e.metric == "accuracy":
            findings.append(
                Finding(
                    check="imbalance",
                    severity="warning",
                    message=f"The metric is accuracy, but a guess that ignores the features "
                    f"already scores {e.baseline.mean():.3f}, so it hardly rewards finding the "
                    "rarer class.",
                    evidence={"baseline": float(e.baseline.mean())},
                )
            )
    if min(e.minority_rows) < e.settings.min_minority_rows:
        findings.append(
            Finding(
                check="imbalance",
                severity="warning",
                message=f"A validation fold holds only {min(e.minority_rows)} rows of the rarer "
                "class, so scores swing from fold to fold and small gains cannot be trusted.",
                evidence={"minority_rows": e.minority_rows},
            )
        )
    return findings


def shift(e: Evidence) -> list[Finding]:
    if e.shift is None:
        return []
    if not e.is_large(e.shift - 0.5, e.settings.shift_auc - 0.5):
        return []
    ranked = sorted(e.shifted, key=e.shifted.get, reverse=True)
    names = [n for n in ranked[:3] if e.shifted[n] >= 0.5 * e.shifted[ranked[0]]]
    top = ", ".join(f"'{name}'" for name in names)
    later = "later rows" if e.shift_by == "time" else "the held-out rows"
    return [
        Finding(
            check="shift",
            severity="warning",
            message=f"Validation rows look different from training rows: a model tells them apart "
            f"with AUC {e.shift.mean():.2f} (0.5 is chance). The values that differ most are "
            f"those of {top}. Scores on {later} may not match scores on the training period, and "
            "the same may happen once the model is in use.",
            evidence={"auc": float(e.shift.mean()), "features": names},
            question=f"Do you expect {top} to keep changing like this by {e.shift_by}?",
        )
    ]


def excluded_features(e: Evidence) -> list[Finding]:
    return [
        Finding(
            check="excluded_features",
            severity="problem",
            message=f"The model uses '{name}', which your constraints exclude.",
            evidence={"feature": name},
        )
        for name in e.excluded
        if name in e.features
    ]


CHECKS: list[Callable[[Evidence], list[Finding]]] = [
    overfitting,
    underfitting,
    boosting_rounds,
    leakage,
    conflicting_labels,
    constant_columns,
    duplicate_rows,
    id_like_columns,
    excluded_features,
    imbalance,
    shift,
]
