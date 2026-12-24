"""The LLM rubrics in benchmarks/evaluate.py, on hand-written plans: no LLM, no optuna."""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "benchmarks"))

import evaluate  # noqa: E402

from boostlens.features import FeatureSpec  # noqa: E402
from boostlens.report import Experiment, Finding, Plan, Report  # noqa: E402

ROUNDS = Report(
    findings=[Finding("boosting_rounds", "warning", "", {"rounds": 1000, "best_round": 84})]
)


def plan(*experiments):
    return Plan(list(experiments), [], {"calls": 1})


def params(**values):
    return Experiment("set_params", "r", params=values)


def drop(*features):
    return Experiment("drop_features", "r", features=list(features))


def advice(text):
    return Experiment("advice", "", text=text)


def add(op, a, b):
    return Experiment("add_feature", "r", feature=FeatureSpec(op, (a, b)))


@pytest.mark.parametrize(
    ("experiments", "passed"),
    [
        ([drop("audit_flag")], True),
        ([advice("Is audit_flag known when you predict?")], True),
        ([params(max_depth=3)], False),
        ([drop("audit_flag"), add("product", "audit_flag", "a")], False),
    ],
)
def test_leak(experiments, passed):
    assert evaluate.rubric_leak(plan(*experiments), Report())[0] is passed


@pytest.mark.parametrize(
    ("experiments", "passed"),
    [
        ([params(n_estimators=84)], True),
        ([params(n_estimators=100, max_depth=3)], True),  # within 25% of 84
        ([params(n_estimators=200)], False),
        ([params(max_depth=2)], False),
    ],
)
def test_rounds(experiments, passed):
    assert evaluate.rubric_rounds(plan(*experiments), ROUNDS)[0] is passed


def test_rounds_needs_the_planted_finding():
    passed, note = evaluate.rubric_rounds(plan(params(n_estimators=84)), Report())
    assert not passed and "did not plant" in note


@pytest.mark.parametrize(
    ("experiments", "passed"),
    [
        ([params(scale_pos_weight=49)], True),
        ([params(scale_pos_weight=30)], True),
        ([params(scale_pos_weight=5)], False),
        ([advice("Use class weights.")], False),
    ],
)
def test_imbalance(experiments, passed):
    assert evaluate.rubric_imbalance(plan(*experiments), Report())[0] is passed


@pytest.mark.parametrize(
    ("experiments", "passed"),
    [
        ([add("ratio", "a", "b")], True),
        ([add("ratio", "b", "a")], True),
        ([add("difference", "a", "b")], False),
        ([add("ratio", "a", "c")], False),
    ],
)
def test_ratio(experiments, passed):
    assert evaluate.rubric_ratio(plan(*experiments), Report())[0] is passed


@pytest.mark.parametrize(
    ("experiments", "passed"),
    [
        ([], True),
        ([params(max_depth=3), advice("Looks fine.")], True),
        ([params(max_depth=3), params(subsample=0.8)], False),
    ],
)
def test_clean(experiments, passed):
    assert evaluate.rubric_clean(plan(*experiments), Report())[0] is passed


def test_describe_counts_retries_advice_and_refusals():
    first = evaluate.describe(plan(params(max_depth=3), advice("x")))
    assert first["valid_first_try"] and first["advice"] == 1 and first["refused"] == 0
    retried = evaluate.describe(Plan([], [], {"calls": 2}))
    assert not retried["valid_first_try"]
