"""Every check: fires on data with the problem planted, stays quiet on a healthy model."""

import pytest
from conftest import FEATURES, make_machines
from xgboost import XGBClassifier, XGBRegressor

from boostlens import BoostLens, Context, Settings

HEALTHY = {"n_estimators": 60, "max_depth": 2, "learning_rate": 0.1}
CONTEXTS = {
    "random": Context(),
    "group": Context(group_column="machine_id"),
    "time": Context(time_column="timestamp"),
    "both": Context(time_column="timestamp", group_column="machine_id"),
}


def diagnose(params, *, regression=False, context=None, seed=0, fit_kwargs=None, **options):
    X, y = make_machines(seed=seed)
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
    assert found(diagnose(HEALTHY, context=context)) == set()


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
