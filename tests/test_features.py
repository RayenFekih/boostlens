"""New features: declared as data, validated by code, judged like any other change."""

import json

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from boostlens import BoostLens, Constraints, Context
from boostlens.advisor import validate
from boostlens.experiments import apply_plan
from boostlens.features import Columns, FeatureSpec, add_columns, check_feature
from boostlens.report import Experiment

RAW = ["a", "b", "c", "d"]


def make_ratio_data(n=1500, seed=0):
    """y is 1 when a / b is near 1: a narrow diagonal band that shallow trees cannot follow."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.uniform(0.5, 2, size=(n, 4)), columns=RAW)
    ratio = X.a / X.b
    y = pd.Series(((ratio > 1 / 1.2) & (ratio < 1.2)).astype(int))
    X["kind"] = pd.Categorical(rng.choice(["x", "y"], size=n))
    X["when"] = pd.date_range("2026-01-01", periods=n, freq="h")  # about 62 days
    X["leak"] = y + rng.normal(scale=0.01, size=n)
    return X, y


def lens_for(columns=RAW, context=None):
    X, y = make_ratio_data()
    model = XGBClassifier(n_estimators=20, max_depth=2, enable_categorical=True)
    model.fit(X[columns], y)
    return BoostLens(model, X, y, "roc_auc", context=context)


def add(op, *inputs, part=None, reason="test"):
    item = {"kind": "add_feature", "reason": reason, "op": op, "inputs": list(inputs)}
    return item | ({"part": part} if part else {})


def spec(op, *inputs, part=None):
    return FeatureSpec(op, tuple(inputs), part)


def experiment(op, *inputs, part=None):
    return Experiment("add_feature", "test", feature=spec(op, *inputs, part=part))


def columns(X=None, features=RAW, time="when", added=(), max_added=5):
    X = make_ratio_data(n=50)[0] if X is None else X
    return Columns.of(X, features, time, max_added, added)


# --- building -------------------------------------------------------------------------------


def test_each_operation_builds_the_expected_values():
    X = pd.DataFrame({"a": [6.0, 1.0], "b": [3.0, 0.0]})
    built = add_columns(
        X, [spec("ratio", "a", "b"), spec("difference", "a", "b"), spec("product", "a", "b")]
    )
    assert built["a_per_b"].iloc[0] == 2 and np.isnan(built["a_per_b"].iloc[1])  # 1 / 0
    assert list(built["a_minus_b"]) == [3, 1]
    assert list(built["a_times_b"]) == [18, 0]
    assert list(add_columns(X, [spec("sum", "a", "b")])["a_plus_b"]) == [9, 1]
    assert list(X.columns) == ["a", "b"]  # the input is not changed


def test_date_parts():
    X = pd.DataFrame({"when": pd.to_datetime(["2026-03-02 07:00", "2026-12-31 23:00"])})
    parts = {p: spec("datepart", "when", part=p) for p in ["hour", "dayofweek", "weekofyear"]}
    parts["month"] = spec("datepart", "when", part="month")
    built = add_columns(X, parts.values())
    assert list(built["when_hour"]) == [7, 23]
    assert list(built["when_dayofweek"]) == [0, 3]  # Monday, Thursday
    assert list(built["when_weekofyear"]) == [10, 53]
    assert list(built["when_month"]) == [3, 12]


def test_exported_code_matches_the_computation():
    X = pd.DataFrame(
        {
            "a": [6.0, 1.0],
            "b": [3.0, 0.0],
            "when": pd.to_datetime(["2026-03-02 07:00", "2026-12-31 23:00"]),
        }
    )
    specs = [
        spec("ratio", "a", "b"),
        spec("difference", "a", "b"),
        spec("product", "a", "b"),
        spec("sum", "a", "b"),
        *(spec("datepart", "when", part=p) for p in ["hour", "dayofweek", "weekofyear", "month"]),
    ]
    for one in specs:
        scope = {"df": X.copy(), "pd": pd}
        exec(one.code(), scope)  # our own output
        pd.testing.assert_series_equal(scope["df"][one.name], one.build(X), check_names=False)


# --- validation -----------------------------------------------------------------------------


def test_a_part_needs_one_full_cycle_of_data():
    cols = columns()
    assert cols.dateparts == ["hour"]  # 50 hours: more than a day, less than a week
    cols = columns(make_ratio_data()[0])  # 1500 hours, about 62 days
    assert cols.dateparts == ["hour", "dayofweek"]
    with pytest.raises(ValueError, match="less than one full cycle of month"):
        check_feature(add("datepart", "when", part="month"), cols)
    assert check_feature(add("datepart", "when", part="hour"), cols).name == "when_hour"


@pytest.mark.parametrize(
    ("item", "message"),
    [
        (add("log", "a"), "unknown operation"),
        (add("ratio", "a", "kind"), "'kind' is not numeric"),
        (add("ratio", "a", "a"), "two different"),
        (add("ratio", "a", "zzz"), "not a current feature"),
        (add("ratio", "a", "leak"), "not a current feature"),  # in the data, not in the model
        (add("datepart", "when", part="year"), "unknown date part"),
        (add("datepart", "a", part="hour"), "only the time column"),
    ],
)
def test_refusals(item, message):
    with pytest.raises(ValueError, match=message):
        check_feature(item, columns(features=[*RAW, "kind"]))


def test_datepart_needs_a_datetime_time_column():
    X = make_ratio_data(n=50)[0].assign(when=range(50))
    with pytest.raises(ValueError, match="holding datetimes"):
        check_feature(add("datepart", "when", part="hour"), columns(X))


def test_duplicates_collisions_and_the_limit():
    cols = columns(added=[spec("product", "a", "b")])
    with pytest.raises(ValueError, match="already added"):
        check_feature(add("product", "b", "a"), cols)  # same feature, inputs swapped
    assert check_feature(add("ratio", "b", "a"), cols).name == "b_per_a"  # ratio is not symmetric
    X = make_ratio_data(n=50)[0].assign(a_per_b=1.0)
    with pytest.raises(ValueError, match="already exists"):
        check_feature(add("ratio", "a", "b"), columns(X))
    with pytest.raises(ValueError, match="at most 1"):
        check_feature(add("sum", "c", "d"), columns(added=[spec("sum", "a", "b")], max_added=1))


def test_advisor_validates_new_features_and_counts_them_within_a_plan():
    items = [add("product", "a", "b"), add("product", "b", "a"), add("sum", "c", "d")]
    accepted, rejected = validate(items, RAW, Context(), True, columns())
    assert [e.feature.name for e in accepted] == ["a_times_b", "c_plus_d"]
    assert [r.reason for r in rejected] == ["'a_times_b' is already added"]
    accepted, rejected = validate(items[:1], RAW, Context(), True)  # no column information
    assert not accepted and "cannot be checked" in rejected[0].reason


# --- what is sent ---------------------------------------------------------------------------


def test_summary_tells_types_parts_and_target_without_values():
    context = Context(
        description="d", target="1 if a / b is large", time_column="when", feature_descriptions={}
    )
    lens = lens_for([*RAW, "kind"], context)
    summary = json.loads(lens.suggest(dry_run=True).user)
    assert summary["feature_types"] == {"numeric": RAW, "categorical": ["kind"]}
    assert summary["dateparts_allowed"] == ["hour", "dayofweek"]
    assert summary["context"]["target"] == "1 if a / b is large"
    assert "No feature descriptions given" in " ".join(summary["assumptions"])
    assert str(lens._X["a"].iloc[0])[:6] not in json.dumps(summary)
    described = Context(feature_descriptions={"a": "speed"})
    summary = json.loads(lens_for(RAW, described).suggest(dry_run=True).user)
    assert "dateparts_allowed" not in summary  # no time column
    assert "No feature descriptions" not in " ".join(summary["assumptions"])


def test_prompt_explains_the_operations():
    system = lens_for().suggest(dry_run=True).system
    assert '"op": "ratio|difference|product|sum"' in system
    assert "mechanical power" in system and "At most 5 new features" in system


# --- judged like any other change -----------------------------------------------------------


def test_a_useful_feature_is_kept_and_a_useless_one_is_not():
    lens = lens_for()
    run = apply_plan(lens, [experiment("ratio", "a", "b"), experiment("product", "c", "d")])
    useful, useless = run.trials
    assert useful.decision == "accepted" and useful.added == ["a_per_b"]
    assert useless.decision == "rejected" and useless.added == ["a_per_b"]
    assert run.config.added == [spec("ratio", "a", "b")]
    assert useful.after["features"] == 5


def test_dropping_a_new_feature_removes_it():
    lens = lens_for()
    drop = Experiment("drop_features", "test", features=["a_per_b"])
    again = experiment("ratio", "a", "b")
    run = apply_plan(lens, [experiment("ratio", "a", "b"), again, drop])
    assert run.trials[1].decision == "skipped" and "already added" in run.trials[1].reason
    assert run.trials[2].decision == "rejected"  # dropping it again costs score
    assert "a_per_b" not in run.trials[2].after and run.config.added == [spec("ratio", "a", "b")]


def test_excluded_or_invalid_columns_never_feed_a_new_feature():
    lens = lens_for(context=Context(constraints=Constraints(exclude=["a"])))
    trial = apply_plan(lens, [experiment("ratio", "a", "b")]).trials[-1]
    assert trial.decision == "rejected" and "not a current feature" in trial.reason
    lens = lens_for([*RAW, "leak"])
    trial = apply_plan(lens, [experiment("ratio", "leak", "b")], invalid=["leak"]).trials[-1]
    assert trial.decision == "rejected" and "not a current feature" in trial.reason


def test_export_and_transform_rebuild_the_winner():
    lens = lens_for()
    result = lens.apply([experiment("ratio", "a", "b")])
    assert result.features == [*RAW, "a_per_b"] and result.added == [spec("ratio", "a", "b")]
    assert result.test["final"] > result.test["original"]
    code = result.to_python()
    assert "def add_features(df):" in code and "X_train = add_features(X_train)" in code
    scope = {"X_train": lens._X, "y_train": lens._y}
    exec(code, scope)  # our own output
    new_rows = make_ratio_data(n=200, seed=7)[0]  # rows the model has never seen
    expected = result.model.predict_proba(result.transform(new_rows))
    rebuilt = scope["model"].predict_proba(scope["add_features"](new_rows)[scope["FEATURES"]])
    assert np.allclose(rebuilt, expected)
