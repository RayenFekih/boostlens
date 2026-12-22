"""apply(): constraints and confirmed corrections first, then the one score rule."""

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from boostlens import BoostLens, Constraints, Context
from boostlens.experiments import apply_plan
from boostlens.report import Experiment, Plan


def make_data(n=1500, seed=0):
    """y depends on an interaction, so a depth-1 model underfits and a deeper one is better."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    y = pd.Series((X.a * X.b + 0.5 * X.c + 0.3 * rng.normal(size=n) > 0).astype(int))
    X["leak"] = y + rng.normal(scale=0.01, size=n)  # known only after the outcome
    X["row_id"] = rng.permutation(n)  # a unique integer per row
    X["constant"] = 1.0
    X["hour"] = np.arange(n)  # a numeric time column the model can use as a feature
    return X, y


def lens_for(columns, *, context=None, **params):
    X, y = make_data()
    params = {"n_estimators": 20, "max_depth": 1} | params
    model = XGBClassifier(**params).fit(X[columns], y)
    return BoostLens(model, X, y, "roc_auc", context=context)


BASE = ["a", "b", "c"]


def params(**changes):
    return Experiment(kind="set_params", reason="test", params=changes)


def drop(*names):
    return Experiment(kind="drop_features", reason="test", features=list(names))


def by_kind(run, kind):
    return [t for t in run.trials if t.kind == kind]


def test_helpful_change_is_kept_and_harmful_ones_are_not():
    lens = lens_for(BASE)
    run = apply_plan(lens, [params(max_depth=4, n_estimators=100), params(max_depth=1)])
    first, second = run.trials
    assert first.decision == "accepted" and first.gain > 0
    assert run.config.params == {"max_depth": 4, "n_estimators": 100}
    # back to depth 1 is a change, and it is worse than the kept one
    assert second.decision == "rejected" and "fell" in second.reason


def test_no_op_and_advice_are_skipped():
    lens = lens_for(BASE)
    advice = Experiment(kind="advice", reason="x", text="Move the threshold")
    run = apply_plan(lens, [params(max_depth=1), advice])
    assert [t.decision for t in run.trials] == ["skipped", "skipped"]
    assert "already has" in run.trials[0].reason
    assert "cannot be tested" in run.trials[1].reason


def test_a_tie_within_noise_is_not_an_improvement():
    lens = lens_for(BASE, max_depth=4, n_estimators=100)
    trial = apply_plan(lens, [params(n_estimators=101)]).trials[0]
    assert trial.decision == "rejected"
    assert trial.gain <= trial.noise  # a hair above or below zero, depending on the platform
    assert "noise" in trial.reason or "fell" in trial.reason


def test_a_gain_under_the_minimum_size_is_rejected():
    lens = lens_for(BASE, max_depth=4, n_estimators=100)
    trial = apply_plan(lens, [params(subsample=0.99)]).trials[0]
    assert trial.decision == "rejected"
    assert trial.gain < lens.settings.min_gain


def test_overfitting_fix_that_lowers_validation_is_rejected_with_the_gap():
    lens = lens_for(BASE, max_depth=4, n_estimators=100)
    run = apply_plan(lens, [params(max_depth=1)])
    trial = run.trials[0]
    assert trial.decision == "rejected"
    assert trial.after["gap"] < trial.before["gap"]
    assert "gap fell" in trial.reason and "validation" in trial.reason


def test_constant_column_drop_has_no_effect():
    lens = lens_for([*BASE, "constant"])
    run = apply_plan(lens, [drop("constant")])
    trial = run.trials[0]
    assert trial.decision == "rejected"
    assert "no effect" in trial.reason


def test_drop_of_a_flagged_feature_that_lowers_the_score_points_to_invalid():
    lens = lens_for([*BASE, "leak"])
    run = apply_plan(lens, [drop("leak")])
    trial = run.trials[0]
    assert trial.decision == "rejected"
    assert "invalid=[" in trial.reason


@pytest.mark.parametrize(
    ("columns", "name", "check", "context"),
    [
        ([*BASE, "leak"], "leak", "leakage", None),
        ([*BASE, "row_id"], "row_id", "id_like_columns", None),
        ([*BASE, "hour"], "hour", "split_columns", Context(time_column="hour")),
    ],
)
def test_each_correction_is_recorded_with_its_finding(columns, name, check, context):
    lens = lens_for(columns, context=context)
    run = apply_plan(lens, [], invalid=[name])
    (trial,) = by_kind(run, "correction")
    assert trial.decision == "accepted"
    assert trial.finding == check
    assert trial.features == [name] and trial.removed == [name]
    assert "you confirmed" in trial.reason
    if check != "id_like_columns":  # that finding asks no question
        assert name in trial.question


def test_correction_that_lowers_the_score_resets_the_baseline():
    lens = lens_for([*BASE, "leak"], max_depth=1)
    run = apply_plan(lens, [params(max_depth=4, n_estimators=100)], invalid=["leak"])
    before = run.baselines["original"]["validation"]
    after = run.baselines["after_corrections"]["validation"]
    assert after < before - 0.1  # the honest score is much lower
    (experiment,) = by_kind(run, "experiment")
    assert experiment.before["validation"] == pytest.approx(after)  # judged against the new one
    assert experiment.decision == "accepted"
    assert "leak" in run.config.removed


def test_plan_drop_of_a_confirmed_feature_is_skipped():
    lens = lens_for([*BASE, "leak"])
    run = apply_plan(lens, [drop("leak")], invalid=["leak"])
    assert run.trials[-1].decision == "skipped" and "already removed" in run.trials[-1].reason


def test_invalid_errors():
    lens = lens_for([*BASE, "leak"], context=Context(constraints=Constraints(keep=["leak"])))
    with pytest.raises(ValueError, match="constraints.keep"):
        apply_plan(lens, [], invalid=["leak"])
    with pytest.raises(ValueError, match="exclude"):
        apply_plan(lens_for(BASE), [], invalid=["a"])
    lens = lens_for(BASE, context=Context(time_column="hour"))
    with pytest.raises(ValueError, match="defines the split"):
        apply_plan(lens, [], invalid=["hour"])


def test_exclude_removes_a_used_feature_and_records_the_trade():
    context = Context(constraints=Constraints(exclude=["c"]))
    lens = lens_for(BASE, context=context)
    run = apply_plan(lens, [])
    (trial,) = by_kind(run, "constraint")
    assert trial.decision == "accepted" and trial.features == ["c"]
    assert "3 to 2 features" in trial.trade and "score" in trial.trade
    assert "after_constraints" in run.baselines


def test_model_size_limit_rejects_big_candidates_and_accepts_the_first_fix_inside():
    big = lens_for(BASE, max_depth=4, n_estimators=200)
    size = apply_plan(big, []).baselines["original"]["size"]
    context = Context(constraints=Constraints(max_model_bytes=int(size / 2)))
    lens = lens_for(BASE, max_depth=4, n_estimators=200, context=context)
    run = apply_plan(lens, [params(n_estimators=300), params(n_estimators=10)])
    over, fixed = run.trials
    assert over.decision == "rejected" and "max_model_bytes" in over.reason
    assert fixed.decision == "accepted" and "smaller" in fixed.trade
    assert "not judged by score" in fixed.reason


def test_proposals_are_validated_again():
    context = Context(constraints=Constraints(keep=["a"]))
    lens = lens_for(BASE, context=context)
    run = apply_plan(lens, [drop("a"), params(max_depth=99)])
    assert [t.decision for t in run.trials] == ["rejected", "rejected"]


def test_time_limit_skips_the_rest():
    lens = lens_for(BASE)
    run = apply_plan(lens, [params(max_depth=4), params(max_depth=5)], max_seconds=-1)
    assert all(t.decision == "skipped" and "time limit" in t.reason for t in run.trials)


def test_apply_never_changes_the_model_or_data():
    lens = lens_for([*BASE, "leak"])
    rows, columns = lens._X.copy(), list(lens.features)
    rounds = lens.model.get_params()["n_estimators"]
    apply_plan(lens, [params(max_depth=4)], invalid=["leak"])
    assert lens.model.get_params()["n_estimators"] == rounds
    assert lens.model.get_params()["max_depth"] == 1
    assert lens.features == columns
    pd.testing.assert_frame_equal(lens._X, rows)


def test_apply_returns_a_result_with_one_test_set_check():
    lens = lens_for([*BASE, "leak"])
    plan = Plan(experiments=[params(max_depth=4, n_estimators=100), params(n_estimators=101)])
    result = lens.apply(plan, invalid=["leak"])
    assert result.params == {"max_depth": 4, "n_estimators": 100}
    assert result.removed == ["leak"] and result.features == BASE
    assert set(result.test) == {"original", "final"}
    # the original setup still uses the leaking column, so it looks perfect on the test set too
    assert result.test["original"] > 0.99 and 0.9 < result.test["final"] < 0.99
    assert [t.decision for t in result.trials] == ["accepted", "accepted", "rejected"]
    assert result.model.get_params()["max_depth"] == 4
    assert lens.model.get_params()["max_depth"] == 1  # the user's model is untouched
    text = str(result)
    assert "Locked test set" in text and "you confirmed" in text
    assert "model" not in result.to_dict()


def test_test_set_is_never_used_to_decide():
    lens = lens_for(BASE)
    before = lens._X_test.copy()
    result = lens.apply([params(max_depth=4, n_estimators=100)])
    pd.testing.assert_frame_equal(lens._X_test, before)
    assert all(len(t.fold_scores) == len(lens._folds) for t in result.accepted)


def test_to_python_rebuilds_the_winner():
    lens = lens_for([*BASE, "leak"])
    result = lens.apply([params(max_depth=4, n_estimators=100)], invalid=["leak"])
    code = result.to_python()
    assert "FEATURES = ['a', 'b', 'c']" in code and "max_depth=4" in code
    scope = {"X_train": lens._X, "y_train": lens._y}
    exec(code, scope)  # noqa: S102 - our own output
    rebuilt = scope["model"]
    expected = result.model.predict_proba(lens._X_test[result.features])
    assert np.allclose(rebuilt.predict_proba(lens._X_test[result.features]), expected)


def test_nothing_accepted_leaves_the_setup_as_it_was():
    lens = lens_for(BASE, max_depth=4, n_estimators=100)
    result = lens.apply([params(max_depth=1)])
    assert result.params == {} and result.removed == [] and result.accepted == []
    assert result.test["original"] == result.test["final"]
