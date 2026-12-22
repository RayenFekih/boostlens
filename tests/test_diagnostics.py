"""Every check: fires on data with the problem planted, stays quiet on a healthy model."""

import pandas as pd
import pytest
from conftest import FEATURES, make_machines
from xgboost import XGBClassifier, XGBRegressor

from boostlens import BoostLens, Constraints, Context, Settings

HEALTHY = {"n_estimators": 60, "max_depth": 2, "learning_rate": 0.1}
CONTEXTS = {
    "random": Context(),
    "group": Context(group_column="machine_id"),
    "time": Context(time_column="timestamp"),
    "both": Context(time_column="timestamp", group_column="machine_id"),
}


def diagnose(params, *, regression=False, context=None, seed=0, n=2000, fit_kwargs=None, **options):
    X, y = make_machines(n=n, seed=seed)
    if regression:
        y = X.temperature + X.vibration + make_machines(seed=seed + 100)[0].load
        model, metric = XGBRegressor(**params), "neg_root_mean_squared_error"
    else:
        model, metric = XGBClassifier(**params), "roc_auc"
    model.fit(X[FEATURES], y, **(fit_kwargs or {}))
    return BoostLens(model, X, y, metric, context=context, **options).diagnose()


def found(report):
    return {f.check for f in report.findings}


@pytest.mark.parametrize("context", CONTEXTS.values(), ids=CONTEXTS)
def test_healthy_classifier_is_left_alone(context):
    # Time and group together leave few rows per fold, so they need more data to stay quiet.
    n = 6000 if context.time_column and context.group_column else 2000
    assert found(diagnose(HEALTHY, context=context, n=n)) == set()


def test_healthy_regressor_is_left_alone():
    assert found(diagnose(HEALTHY, regression=True)) == set()


@pytest.mark.parametrize("regression", [False, True])
def test_overfitting_and_extra_rounds_are_found(regression):
    params = {"n_estimators": 300, "max_depth": 8, "learning_rate": 0.3}
    report = diagnose(params, regression=regression)
    assert {"overfitting", "boosting_rounds"} <= found(report)
    rounds = next(f for f in report.findings if f.check == "boosting_rounds")
    assert rounds.evidence["try_rounds"] < 300


@pytest.mark.parametrize("regression", [False, True])
def test_underfitting_is_found(regression):
    report = diagnose({"n_estimators": 20, "gamma": 1e6}, regression=regression)  # cannot split
    assert "underfitting" in found(report)
    assert "overfitting" not in found(report)


def test_too_few_rounds_are_found():
    params = {"n_estimators": 40, "max_depth": 2, "learning_rate": 0.02}
    report = diagnose(params, regression=True)
    rounds = next(f for f in report.findings if f.check == "boosting_rounds")
    assert "too few" in rounds.message


def test_early_stopping_is_replaced_and_stated():
    X, y = make_machines()
    params = {"n_estimators": 500, "early_stopping_rounds": 5, "max_depth": 2}
    report = diagnose(params, fit_kwargs={"eval_set": [(X[FEATURES], y)], "verbose": False})
    assert any("early stopping" in a for a in report.assumptions)


def test_settings_can_be_overridden_and_are_stated():
    report = diagnose(HEALTHY, settings=Settings(noise_multiplier=0, gap=0.0))
    assert "overfitting" in found(report)
    assert any("gap=0.0" in a for a in report.assumptions)


def test_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("BOOSTLENS_GAP", "0.3")
    monkeypatch.setenv("GAP", "0.9")  # no prefix, so ignored
    assert Settings().changed() == {"gap": 0.3}
    assert Settings(gap=0.1).gap == 0.1


@pytest.mark.parametrize("values", [{"n_folds": 1}, {"gapp": 0.1}])
def test_bad_settings_are_rejected(values):
    with pytest.raises(ValueError):
        Settings(**values)


def diagnose_data(change, *, regression=False, context=None, metric=None, n=2000):
    """Diagnose a healthy model on data that `change` has tampered with."""
    X, y = make_machines(n=n)
    if regression:
        y = X.temperature + X.vibration + make_machines(seed=100)[0].load
    X, y = change(X, y)
    features = [c for c in X.columns if c not in ("timestamp", "machine_id")]
    estimator = XGBRegressor if regression else XGBClassifier
    model = estimator(**HEALTHY).fit(X[features], y)
    metric = metric or ("neg_root_mean_squared_error" if regression else "roc_auc")
    return BoostLens(model, X, y, metric, context=context).diagnose()


@pytest.mark.parametrize("regression", [False, True])
def test_a_feature_that_knows_the_answer_is_questioned(regression):
    report = diagnose_data(lambda X, y: (X.assign(repair_code=y), y), regression=regression)
    assert any("'repair_code'" in question for question in report.questions)


def test_features_that_only_leak_together_are_questioned():
    def two_flags(X, y):
        first_half = X.index % 2 == 0
        return X.assign(flag_a=y * first_half, flag_b=y * ~first_half), y

    report = diagnose_data(two_flags)
    finding = next(f for f in report.findings if f.check == "leakage")
    assert "almost perfect" in finding.message
    assert {"flag_a", "flag_b"} <= set(finding.evidence["top_features"])


def test_a_dominant_feature_is_questioned():
    def dominant(X, y):
        noise = make_machines(seed=5)[0].load
        return X, (3 * X.temperature + noise > 1.5).astype(int)

    finding = next(f for f in diagnose_data(dominant).findings if f.check == "leakage")
    assert finding.evidence["feature"] == "temperature"


@pytest.mark.parametrize("regression", [False, True])
def test_conflicting_labels_are_found(regression):
    def rounded(X, y):
        return X.assign(**{name: X[name].round() for name in FEATURES}), y

    assert "conflicting_labels" in found(diagnose_data(rounded, regression=regression))


def test_constant_column_is_found():
    report = diagnose_data(lambda X, y: (X.assign(site=1), y))
    assert found(report) == {"constant_columns"}


def test_duplicate_rows_are_found():
    def repeated(X, y):
        rows = [*range(len(X)), *range(100)]
        return X.iloc[rows].reset_index(drop=True), y.iloc[rows].reset_index(drop=True)

    assert "duplicate_rows" in found(diagnose_data(repeated))


def test_id_like_column_is_found():
    report = diagnose_data(lambda X, y: (X.assign(serial=range(len(X))), y))
    assert "id_like_columns" in found(report)


def test_excluded_feature_in_use_is_found():
    context = Context(constraints=Constraints(exclude=["load"]))
    assert "excluded_features" in found(diagnose_data(lambda X, y: (X, y), context=context))


def test_categorical_features_and_missing_values_are_handled():
    def mixed(X, y):
        X = X.assign(shift=pd.Categorical(X.machine_id.str[-1]))
        X.loc[::7, "load"] = None
        return X, y

    X, y = mixed(*make_machines())
    features = [*FEATURES, "shift"]
    model = XGBClassifier(**HEALTHY, enable_categorical=True).fit(X[features], y)
    BoostLens(model, X, y, "roc_auc").diagnose()


def rare_failures(X, y):
    return X, (X.temperature + X.vibration + make_machines(seed=7)[0].load > 3.3).astype(int)


def messages(report, check):
    return [f.message for f in report.findings if f.check == check]


def test_a_rare_class_is_reported():
    report = diagnose_data(rare_failures, n=6000)
    assert any("rarer class" in m for m in messages(report, "imbalance"))


def test_accuracy_on_a_rare_class_is_warned_about():
    report = diagnose_data(rare_failures, n=6000, metric="accuracy")
    assert any("metric is accuracy" in m for m in messages(report, "imbalance"))
    assert not any(
        "metric is accuracy" in m
        for m in messages(diagnose_data(rare_failures, n=6000), "imbalance")
    )


def test_too_few_rare_rows_per_fold_are_reported():
    X, y = make_machines(n=300)
    model = XGBClassifier(**HEALTHY).fit(X[FEATURES], y)
    report = BoostLens(model, X, y, "roc_auc").diagnose()
    assert any("holds only" in m for m in messages(report, "imbalance"))


def drifting(X, y):
    drift = pd.Series(range(len(X)), index=X.index) / len(X)
    X = X.assign(temperature=X.temperature + 3 * drift)
    return X, y


def test_drift_over_time_is_found_and_named():
    report = diagnose_data(drifting, context=CONTEXTS["time"])
    finding = next(f for f in report.findings if f.check == "shift")
    assert finding.evidence["features"][0] == "temperature"
    assert report.questions


def test_shift_is_skipped_and_stated_without_time_or_groups():
    report = diagnose_data(drifting)
    assert "shift" not in found(report)
    assert any("Shift between" in a for a in report.assumptions)


def test_machines_that_differ_from_each_other_are_not_a_shift():
    """Groups land in training or validation at random, so they are not systematically different."""

    def odd_machines(X, y):
        odd = X.machine_id.str[1:].astype(int) % 2 == 1
        return X.assign(temperature=X.temperature + 3 * odd), y

    assert "shift" not in found(diagnose_data(odd_machines, context=CONTEXTS["group"]))


def test_shift_is_skipped_and_stated_with_too_few_groups():
    X, y = make_machines(machines=6)
    model = XGBClassifier(**HEALTHY).fit(X[FEATURES], y)
    report = BoostLens(model, X, y, "roc_auc", context=CONTEXTS["group"]).diagnose()
    assert "shift" not in found(report)
    assert any("too few groups" in a for a in report.assumptions)
