import numpy as np
import pytest
from conftest import FEATURES, make_machines

from boostlens import BoostLens, Context

CASES = {
    "random": Context(),
    "group": Context(group_column="machine_id"),
    "time": Context(time_column="timestamp"),
    "both": Context(time_column="timestamp", group_column="machine_id"),
}


def all_splits(lens):
    """Every (train rows, held-out rows) pair, the locked test set included."""
    for train, val in lens._folds:
        yield lens._X.iloc[train], lens._X.iloc[val]
    yield lens._X, lens._X_test


@pytest.mark.parametrize("context", CASES.values(), ids=CASES)
def test_splits_follow_the_context(machines, context):
    lens = BoostLens(*machines, "roc_auc", context=context)
    assert len(lens._folds) == 5
    for train, held_out in all_splits(lens):
        assert not set(train.index) & set(held_out.index)
        if context.group_column:
            assert not set(train.machine_id) & set(held_out.machine_id)
        if context.time_column:
            assert train.timestamp.max() < held_out.timestamp.min()


def test_time_folds_train_on_at_least_half_of_the_rows(machines):
    lens = BoostLens(*machines, "roc_auc", context=CASES["time"])
    assert [len(train) for train, _ in lens._folds] == [800, 960, 1120, 1280, 1440]


def test_random_test_set_is_a_fifth_of_the_rows(machines):
    lens = BoostLens(*machines, "roc_auc")
    assert (len(lens._X), len(lens._X_test)) == (1600, 400)
    assert any("random folds" in a for a in lens.diagnose().assumptions)


def test_group_folds_are_not_reported_as_random(machines):
    assumptions = BoostLens(*machines, "roc_auc", context=CASES["group"]).diagnose().assumptions
    assert not any("random folds" in a for a in assumptions)
    assert any("keep each machine_id together" in a for a in assumptions)


def test_time_and_group_report_the_unused_rows(machines):
    lens = BoostLens(*machines, "roc_auc", context=CASES["both"])
    unused = 2000 - len(lens._X) - len(lens._X_test)
    assert unused > 0
    assert any(f"leaves {unused} rows" in a for a in lens.diagnose().assumptions)


def test_time_split_keeps_equal_timestamps_together(machines):
    model, X, y = machines
    X = X.assign(timestamp=np.arange(len(X)) // 50)
    lens = BoostLens(model, X, y, "roc_auc", context=CASES["time"])
    for train, held_out in all_splits(lens):
        assert train.timestamp.max() < held_out.timestamp.min()


def test_too_few_groups_is_explained(machines):
    model, _, _ = machines
    X, y = make_machines(machines=3)
    with pytest.raises(ValueError, match="at least 5 groups"):
        BoostLens(model, X, y, "roc_auc", context=CASES["group"])


def test_given_test_set_is_kept_and_checked(machines):
    model, X, y = machines
    lens = BoostLens(model, X, y, "roc_auc", X_test=X, y_test=y, context=CASES["both"])
    assert len(lens._X) == len(X)
    messages = [f.message for f in lens.diagnose().findings]
    assert any("also in the training data" in m for m in messages)
    assert any("starts before" in m for m in messages)


def test_split_column_used_as_feature_is_questioned(machines):
    from xgboost import XGBClassifier

    _, X, y = machines
    X = X.assign(timestamp=np.arange(len(X)))
    model = XGBClassifier(n_estimators=5).fit(X[[*FEATURES, "timestamp"]], y)
    report = BoostLens(model, X, y, "roc_auc", context=CASES["time"]).diagnose()
    assert report.questions
