"""The public API: inputs, their validation, and how the data is split."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.metrics import get_scorer
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)
from xgboost import XGBClassifier, XGBRegressor

from boostlens.advisor import Request, SuggestionError, advise, build_request, build_summary
from boostlens.config import Settings
from boostlens.diagnostics import CHECKS, collect
from boostlens.experiments import apply_plan, auto_run, finish
from boostlens.features import Columns
from boostlens.llm import LLM, OpenAICompatible
from boostlens.report import Estimate, Experiment, Finding, Plan, Report, Result

Split = tuple[np.ndarray, np.ndarray]  # positions of (training rows, held-out rows)


@dataclass(frozen=True)
class Constraints:
    keep: Sequence[str] = ()  # features that must not be dropped
    exclude: Sequence[str] = ()  # features that must not be used
    max_model_bytes: int | None = None  # serialized size of the model, as `apply()` measures it

    def __post_init__(self):
        if self.max_model_bytes is not None and self.max_model_bytes <= 0:
            raise ValueError("max_model_bytes must be positive.")


@dataclass(frozen=True)
class Context:
    description: str | None = None
    time_column: str | None = None
    group_column: str | None = None
    feature_descriptions: dict[str, str] = field(default_factory=dict)
    priority: str | None = None
    constraints: Constraints = field(default_factory=Constraints)
    target: str | None = None  # what the target means, e.g. "1 if the machine failed"


class BoostLens:
    """Diagnose a fitted XGBoost model.

    `X_train` may hold the time and group columns even if the model does not use them.
    Without `X_test`/`y_test`, part of the training data is set aside as a locked test set.
    """

    def __init__(
        self,
        model: XGBClassifier | XGBRegressor,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        metric: str,
        *,
        X_test: pd.DataFrame | None = None,
        y_test: pd.Series | np.ndarray | None = None,
        context: Context | None = None,
        llm: str | LLM | None = None,
        settings: Settings | None = None,
        random_state: int = 0,
    ):
        self.llm = OpenAICompatible(model=llm) if isinstance(llm, str) else llm
        self._report: Report | None = None
        self._added: tuple = ()  # new features among the model's features (auto() rounds)
        self.context = context or Context()
        self.settings = settings or Settings()
        self.model = model
        self.metric = metric
        self.random_state = random_state
        self.classifier = _check_model(model)
        _check_metric(metric, self.classifier)
        y = _check_data(X_train, y_train, "train")
        self.features = [str(name) for name in model.feature_names_in_]
        _check_columns(X_train, self.features, self.context)
        if self.classifier and set(np.unique(y)) != set(model.classes_):
            raise ValueError("y_train must contain both of the classes the model was trained on.")
        if (X_test is None) != (y_test is None):
            raise ValueError("Pass both X_test and y_test, or neither.")

        time = _time_values(X_train, self.context.time_column)
        groups = _group_codes(X_train, self.context.group_column)
        self._findings = self._split_column_findings()
        self._assumptions = []
        if time is None and groups is None:
            self._assumptions.append("No time column given, so I used random folds.")
        elif time is None:
            self._assumptions.append(
                "No time column given, so I used folds that keep each "
                f"{self.context.group_column} together, in random order."
            )
        if groups is None:
            self._assumptions.append("No group column given, so I assumed rows are independent.")

        if X_test is None:
            dev, test = _split_test(y, time, groups, self.classifier, random_state, self.settings)
            self._X_test, self._y_test = X_train.iloc[test], y[test]
            unused = len(y) - len(dev) - len(test)
            self._assumptions.append(
                f"No test set given, so I locked away {len(test)} of {len(y)} rows as one. "
                "Your model was trained on them, so it is not scored on them."
            )
            if unused:
                self._assumptions.append(
                    f"Respecting time and groups leaves {unused} rows out of training and test."
                )
        else:
            self._y_test = _check_data(X_test, y_test, "test")
            self._X_test = X_test
            dev = np.arange(len(y))
            self._findings += self._test_set_findings(X_train, X_test)

        self._rows_given = len(y)
        self._X, self._y = X_train.iloc[dev], y[dev]
        self._folds = _make_folds(
            self._y,
            None if time is None else time[dev],
            None if groups is None else groups[dev],
            self.classifier,
            random_state,
            self.settings,
        )
        if time is not None and groups is not None:
            train_rows, held_out = np.mean([(len(a), len(b)) for a, b in self._folds], axis=0)
            self._assumptions.append(
                f"Each validation fold trains on about {train_rows:.0f} and validates on about "
                f"{held_out:.0f} of the {len(dev)} remaining rows."
            )

    def diagnose(self) -> Report:
        """Read-only. Never touches the test set."""
        evidence = collect(
            self.model,
            self._X,
            self.features,
            list(self.context.constraints.exclude),
            self._y,
            self._folds,
            self.metric,
            self.classifier,
            self.settings,
            self.context.time_column,
            self.context.group_column,
            self.random_state,
        )
        assumptions = [
            *self._assumptions,
            "I don't know whether the model was trained with sample_weight, so refits use none.",
        ]
        if not self.context.feature_descriptions:
            assumptions.append(
                "No feature descriptions given, so feature ideas can only rely on column names."
            )
        refit_rows = np.mean([len(train) for train, _ in self._folds])
        if refit_rows < self.settings.small_refit_share * self._rows_given:
            assumptions.append(
                f"Refits train on about {refit_rows:.0f} rows, fewer than the {self._rows_given} "
                "you passed, so the train/validation gap can look larger than your model's."
            )
        if evidence.shift is None:
            why = (
                "without a time or group column the folds are random, so they cannot differ"
                if evidence.shift_by is None
                else "a validation fold has too few groups to test"
            )
            assumptions.append(
                f"Shift between training and validation rows was not checked: {why}."
            )
        if evidence.fixed_rounds:
            assumptions.append(
                f"The model used early stopping, so refits train exactly {evidence.fixed_rounds} "
                "rounds."
            )
        if changed := self.settings.changed():
            listed = ", ".join(f"{name}={value}" for name, value in changed.items())
            assumptions.append(f"Settings changed from their defaults: {listed}.")
        self._report = Report(
            findings=[*self._findings, *(f for check in CHECKS for f in check(evidence))],
            assumptions=assumptions,
            checks_run=[check.__name__ for check in CHECKS],
            scores={
                "metric": self.metric,
                "train": float(evidence.train.mean()),
                "validation": float(evidence.validation.mean()),
                "validation_std": float(evidence.validation.std(ddof=1)),
                "baseline": float(evidence.baseline.mean()),
            },
        )
        return self._report

    def suggest(self, dry_run: bool = False) -> Plan | Request:
        """Ask the language model for ranked experiments, and keep those code accepts.

        Uses the last `diagnose()` report (runs it if there is none). Only a summary of it is sent,
        never rows or the test set. `dry_run=True` returns the exact request and sends nothing.
        Nothing is trained or changed.
        """
        return self._ask(dry_run=dry_run)

    def _ask(self, tried: list[dict] | None = None, dry_run: bool = False) -> Plan | Request:
        report = self._report or self.diagnose()
        summary = build_summary(
            report,
            self.features,
            self.context,
            type(self.model).__name__,
            self.model.get_params(),
            self.classifier,
            self._rows_given,
            columns := self._columns(),
        )
        if tried:
            summary["tried"] = tried
        if dry_run:
            return build_request(summary, self.classifier, columns.max_added)
        if self.llm is None:
            raise SuggestionError(
                "No LLM configured: pass llm='<model name>' or an object with complete().", [], {}
            )
        return advise(self.llm, summary, self.features, self.context, self.classifier, columns)

    def _columns(self, features=None, added=None) -> Columns:
        """What a new feature may be built from. By default: the lens's own features.

        In `auto()` a lens of the current setup holds new features as columns; they are listed as
        `added`, never as inputs for another new feature.
        """
        added = self._added if added is None else added
        if features is None:
            new = {spec.name for spec in added}
            features = [f for f in self.features if f not in new]
        return Columns.of(
            self._X, features, self.context.time_column, self.settings.max_features_added, added
        )

    def apply(
        self,
        experiments: Plan | Sequence[Experiment],
        *,
        invalid: Sequence[str] = (),
        max_seconds: float | None = None,
    ) -> Result:
        """Test experiments on the same folds as `diagnose()` and keep what beats the noise.

        Order: constraints, then the features you confirm in `invalid` (a finding of `diagnose()`
        you answered "no" to: leakage, id_like_columns or split_columns), then each experiment in
        order, each judged against the best so far. The locked test set is scored once at the end
        and decides nothing. Your model and data are never changed.
        """
        run = apply_plan(self, list(experiments), list(invalid), max_seconds)
        return finish(self, run)

    def auto(
        self,
        *,
        invalid: Sequence[str] = (),
        budget_trials: int = 50,
        max_rounds: int = 3,
        max_cost_usd: float | None = None,
        max_seconds: float | None = None,
        dry_run: bool = False,
    ) -> Result | Estimate:
        """Diagnose, suggest and apply in rounds, each on the best setup so far.

        Stops when a round keeps nothing, or at `max_rounds`, `budget_trials` (experiments trained),
        `max_seconds`, or before a call that could pass `max_cost_usd` (default
        `Settings.auto_max_cost_usd`; prices are read as USD). `invalid` is as in `apply()`: only
        you can confirm a leak, so unanswered questions are listed on the result.
        `dry_run=True` returns the worst-case estimate and sends nothing.
        """
        return auto_run(
            self,
            list(invalid),
            budget_trials,
            max_rounds,
            self.settings.auto_max_cost_usd if max_cost_usd is None else max_cost_usd,
            max_seconds,
            dry_run,
        )

    def _split_column_findings(self) -> list[Finding]:
        columns = [self.context.time_column, self.context.group_column]
        return [
            Finding(
                check="split_columns",
                severity="warning",
                message=f"The model uses '{column}' as a feature, but it also defines the split, "
                "so its values in validation rows were never seen in training.",
                evidence={"feature": column},
                question=f"Will '{column}' carry any meaning for the rows you predict on?",
            )
            for column in columns
            if column in self.features
        ]

    def _test_set_findings(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> list[Finding]:
        """Check a user-given test set against the split rules, using only those columns."""
        time_column, group_column = self.context.time_column, self.context.group_column
        missing = [c for c in [*self.features, time_column, group_column] if c and c not in X_test]
        if missing:
            raise ValueError(f"X_test is missing columns: {missing}")
        findings = []
        if group_column:
            shared = X_test[group_column].isin(X_train[group_column]).mean()
            if shared:
                findings.append(
                    Finding(
                        check="test_set",
                        severity="warning",
                        message=f"{shared:.0%} of test rows belong to a '{group_column}' that is "
                        "also in the training data.",
                        evidence={"shared_row_share": float(shared)},
                    )
                )
        if time_column:
            test_start = _time_values(X_test, time_column).min()
            if test_start < _time_values(X_train, time_column).max():
                findings.append(
                    Finding(
                        check="test_set",
                        severity="warning",
                        message=f"The test set starts before the training data ends "
                        f"(by '{time_column}').",
                    )
                )
        return findings


def _check_model(model) -> bool:
    """Return True for a binary classifier, False for a regressor."""
    if not isinstance(model, XGBClassifier | XGBRegressor):
        raise TypeError("model must be an XGBClassifier or XGBRegressor.")
    try:
        model.get_booster()
    except NotFittedError:
        raise ValueError("model must already be fitted.") from None
    if not hasattr(model, "feature_names_in_"):
        raise ValueError("model must be fitted on a pandas DataFrame, so features have names.")
    if isinstance(model, XGBClassifier):
        if model.n_classes_ != 2:
            raise ValueError("Only binary classification is supported so far.")
        return True
    return False


def _check_metric(metric: str, classifier: bool) -> None:
    get_scorer(metric)  # raises ValueError for an unknown name
    regression = metric in {"r2", "explained_variance", "d2_absolute_error_score"} or (
        metric.startswith("neg_") and metric.endswith(("_error", "_deviance"))
    )
    classification = metric in {
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "average_precision",
        "neg_log_loss",
        "neg_brier_score",
        "matthews_corrcoef",
    } or metric.startswith(("f1", "precision", "recall", "jaccard"))
    if not (classification if classifier else regression):
        task = "binary classification" if classifier else "regression"
        raise ValueError(f"metric '{metric}' is not supported for {task}.")


def _check_data(X: pd.DataFrame, y, name: str) -> np.ndarray:
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"X_{name} must be a pandas DataFrame.")
    if isinstance(y, pd.Series) and not y.index.equals(X.index):
        raise ValueError(f"X_{name} and y_{name} have different indexes.")
    values = np.asarray(y)
    if values.ndim != 1 or len(values) != len(X):
        raise ValueError(f"y_{name} must have one value per row of X_{name}.")
    if pd.isna(values).any():
        raise ValueError(f"y_{name} has missing values.")
    return values


def _check_columns(X: pd.DataFrame, features: list[str], context: Context) -> None:
    named = [
        *features,
        *context.feature_descriptions,
        *context.constraints.keep,
        *context.constraints.exclude,
        *(c for c in (context.time_column, context.group_column) if c),
    ]
    missing = sorted(set(named) - set(X.columns))
    if missing:
        raise ValueError(f"Columns not found in X_train: {missing}")
    both = sorted(set(context.constraints.keep) & set(context.constraints.exclude))
    if both:
        raise ValueError(f"Constraints both keep and exclude: {both}")


def _time_values(X: pd.DataFrame, column: str | None) -> np.ndarray | None:
    if column is None:
        return None
    series = X[column]
    if series.isna().any():
        raise ValueError(f"Time column '{column}' has missing values.")
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.astype("int64").to_numpy()
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.to_numpy()
    raise TypeError(f"Time column '{column}' must be datetime or numeric (see pd.to_datetime).")


def _group_codes(X: pd.DataFrame, column: str | None) -> np.ndarray | None:
    if column is None:
        return None
    if X[column].isna().any():
        raise ValueError(f"Group column '{column}' has missing values.")
    return pd.factorize(X[column])[0]


def _split_test(y, time, groups, classifier: bool, seed: int, settings: Settings) -> Split:
    """Set aside the test rows. Returns (development rows, test rows)."""
    rows = np.arange(len(y))
    if time is not None and groups is not None:
        share = settings.combined_test_share
        cutoff = _time_cutoff(time, share)
        shuffled = np.random.default_rng(seed).permutation(np.unique(groups))
        held_out = np.isin(groups, shuffled[: round(share * len(shuffled))])
        dev = rows[(time < cutoff) & ~held_out]
        test = rows[(time >= cutoff) & held_out]
    elif time is not None:
        cutoff = _time_cutoff(time, settings.test_share)
        dev, test = rows[time < cutoff], rows[time >= cutoff]
    elif groups is not None:
        # One fold of 1/test_share folds, so the share is approximate.
        dev, test = _group_folds(y, groups, classifier, seed, round(1 / settings.test_share))[0]
    else:
        dev, test = train_test_split(
            rows,
            test_size=settings.test_share,
            random_state=seed,
            stratify=y if classifier else None,
        )
    _check_splits([(dev, test)], y, classifier, settings)
    return dev, test


def _make_folds(y, time, groups, classifier: bool, seed: int, settings: Settings) -> list[Split]:
    rows = np.arange(len(y))
    n_folds = settings.n_folds
    if time is not None and groups is not None:
        # One time cut for every fold; each group is validated exactly once.
        cutoff = _time_cutoff(time, settings.combined_test_share)
        shuffled = np.random.default_rng(seed).permutation(np.unique(groups))
        if len(shuffled) < n_folds:
            raise ValueError(f"Need at least {n_folds} groups for validation, got {len(shuffled)}.")
        folds = []
        for part in np.array_split(shuffled, n_folds):
            held_out = np.isin(groups, part)
            folds.append(
                (rows[(time < cutoff) & ~held_out], rows[(time >= cutoff) & held_out]),
            )
    elif time is not None:
        # Expanding window: validate on each tenth of the later half, train on all rows before it.
        # Starting at half keeps folds close to the full size, so their scores stay comparable.
        ordered = np.sort(time)
        edges = [ordered[len(y) * (n_folds + k) // (2 * n_folds)] for k in range(n_folds)]
        ends = [*edges[1:], None]
        folds = [
            (rows[time < start], rows[(time >= start) & (True if end is None else time < end)])
            for start, end in zip(edges, ends, strict=True)
        ]
    elif groups is not None:
        folds = _group_folds(y, groups, classifier, seed, n_folds)
    else:
        splitter = StratifiedKFold if classifier else KFold
        folds = list(splitter(n_folds, shuffle=True, random_state=seed).split(rows, y))
    _check_splits(folds, y, classifier, settings)
    return folds


def _group_folds(y, groups, classifier: bool, seed: int, n_folds: int) -> list[Split]:
    n_groups = len(np.unique(groups))
    if n_groups < n_folds:
        raise ValueError(f"Need at least {n_folds} groups, got {n_groups}.")
    splitter = StratifiedGroupKFold if classifier else GroupKFold
    return list(splitter(n_folds, shuffle=True, random_state=seed).split(y, y, groups))


def _time_cutoff(time: np.ndarray, share: float):
    """The time at which the latest `share` of rows starts. Equal times stay on one side."""
    return np.sort(time)[int(len(time) * (1 - share))]


def _check_splits(splits: list[Split], y: np.ndarray, classifier: bool, settings: Settings) -> None:
    for train, held_out in splits:
        too_small = len(train) == 0 or len(held_out) < settings.min_validation_rows
        one_class = classifier and (len(np.unique(y[train])) < 2 or len(np.unique(y[held_out])) < 2)
        if too_small or one_class:
            raise ValueError(
                f"Cannot split the data: one split has {len(train)} training and {len(held_out)} "
                f"held-out rows{' with only one class' if one_class else ''}. This happens with "
                "too little data, too few groups, repeated timestamps or a very rare class."
            )
