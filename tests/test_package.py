import pytest
from conftest import FEATURES
from xgboost import XGBClassifier, XGBRegressor

from boostlens import BoostLens, Constraints, Context


def test_report_is_readable_and_structured(machines):
    report = BoostLens(*machines, "average_precision").diagnose()
    assert "Assumptions" in str(report)
    assert "Checks run\n  - none" in str(report)
    assert set(report.to_dict()) == {"findings", "assumptions", "checks_run", "questions"}


def test_regression_is_accepted(machines):
    _, X, _ = machines
    model = XGBRegressor(n_estimators=5).fit(X[FEATURES], X.load)
    BoostLens(model, X, X.load, "neg_root_mean_squared_error").diagnose()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"metric": "neg_mean_squared_error"}, "not supported for binary classification"),
        ({"model": XGBClassifier()}, "already be fitted"),
        ({"context": Context(time_column="when")}, "Columns not found"),
        ({"context": Context(time_column="machine_id")}, "must be datetime or numeric"),
        ({"context": Context(constraints=Constraints(["load"], ["load"]))}, "both keep and"),
    ],
)
def test_bad_input_is_explained(machines, changes, message):
    model, X, y = machines
    arguments = {"model": model, "X_train": X, "y_train": y, "metric": "roc_auc"} | changes
    with pytest.raises((TypeError, ValueError), match=message):
        BoostLens(**arguments)
