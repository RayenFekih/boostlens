"""auto(): rounds of diagnose, suggest and apply on the best setup so far, within limits."""

import json

import numpy as np
import pytest
from test_features import lens_for, make_ratio_data
from xgboost import XGBClassifier

from boostlens import BoostLens, Completion, Context, Estimate, SuggestionError
from boostlens.experiments import begin, child_lens

RAW = ["a", "b", "c", "d"]


class ScriptedLLM:
    """Answers in order, at a set price, and records every request."""

    def __init__(self, *answers, price=1.0):
        self.answers = list(answers)
        self.asked = []
        self.price_input = self.price_output = price
        self.max_tokens = 100

    def complete(self, system, user):
        self.asked.append(json.loads(user.split("\n\nYour previous answer")[0]))
        return Completion(self.answers.pop(0), prompt_tokens=1000, completion_tokens=50)


class NoCalls:
    price_input = price_output = 1.0
    max_tokens = 100

    def complete(self, system, user):
        raise AssertionError("no call may be made")


def reply(*suggestions):
    return json.dumps({"suggestions": list(suggestions)})


RATIO = {
    "kind": "add_feature",
    "reason": "the target is about a / b",
    "op": "ratio",
    "inputs": ["a", "b"],
}
DEEPER = {"kind": "set_params", "reason": "more depth", "params": {"max_depth": 4}}


def ratio_lens(llm, columns=RAW, context=None):
    lens = lens_for(columns, context)
    lens.llm = llm
    return lens


def test_rounds_stop_when_a_round_keeps_nothing():
    llm = ScriptedLLM(reply(RATIO), reply())
    result = ratio_lens(llm).auto()
    assert result.stopped == "round 2 kept no change"
    assert [r["accepted"] for r in result.rounds] == [1, 0]
    assert result.features == [*RAW, "a_per_b"] and result.trials[0].round == 1
    assert result.cost_usd == pytest.approx(2 * (1000 + 50) / 1e6)
    first, second = llm.asked
    assert "tried" not in first
    assert second["tried"] == [
        {
            "change": "Add a_per_b",
            "decision": "accepted",
            "gain": result.trials[0].gain.__round__(4),
        }
    ]
    assert second["feature_types"]["new"] == ["a_per_b"]  # the second round sees the new setup
    assert second["scores"]["validation"] > first["scores"]["validation"]
    assert result.open_questions == []  # a_per_b looks too good, but its inputs were not flagged
    assert "Rounds" in str(result) and "Stopped: round 2 kept no change" in str(result)


def test_cost_cap_stops_before_the_call():
    llm = NoCalls()
    llm.price_input = llm.price_output = 1e6  # a dollar a token
    result = ratio_lens(llm).auto(max_cost_usd=10)
    assert "more than the 10.0000 left of max_cost_usd" in result.stopped
    assert result.rounds == [] and result.cost_usd == 0


def test_trial_budget_is_counted_per_trained_experiment():
    llm = ScriptedLLM(reply(RATIO, DEEPER))
    result = ratio_lens(llm).auto(budget_trials=1)
    assert [t.decision for t in result.trials] == ["accepted", "skipped"]
    assert result.trials[1].reason == "trial budget of 1 used"
    assert result.stopped == "trial budget of 1 used" and len(llm.asked) == 1


def test_max_rounds_and_time_limit():
    result = ratio_lens(ScriptedLLM(reply(RATIO))).auto(max_rounds=1)
    assert result.stopped == "max_rounds (1) reached"
    result = ratio_lens(NoCalls()).auto(max_seconds=-1)
    assert result.stopped.startswith("time limit") and result.rounds == []


def test_invalid_is_applied_once_and_open_questions_are_listed():
    lens = ratio_lens(ScriptedLLM(reply()), [*RAW, "leak"])
    result = lens.auto()
    assert any("'leak'" in q for q in result.open_questions)
    assert "Unanswered, so the score may be inflated" in str(result)
    lens = ratio_lens(ScriptedLLM(reply(RATIO), reply()), [*RAW, "leak"])
    result = lens.auto(invalid=["leak"])
    corrections = [t for t in result.trials if t.kind == "correction"]
    assert len(corrections) == 1 and corrections[0].features == ["leak"]
    assert not any("'leak'" in q for q in result.open_questions)
    assert "leak" not in json.dumps(lens.llm.asked[0]["features"])  # gone before the first call


def test_dry_run_sends_nothing():
    estimate = ratio_lens(NoCalls()).auto(dry_run=True, max_rounds=2, budget_trials=10)
    assert isinstance(estimate, Estimate)
    assert estimate.calls == 4 and estimate.output_tokens == 100 and estimate.refits == 50
    assert estimate.cost_usd == pytest.approx(4 * (estimate.input_tokens + 100) / 1e6)
    assert "Nothing was sent" in str(estimate)
    assert ratio_lens(None).auto(dry_run=True).cost_usd is None  # no prices: unknown


def test_no_llm_fails_before_any_work():
    lens = ratio_lens(None)
    with pytest.raises(SuggestionError, match="No LLM configured"):
        lens.auto()
    assert lens._report is None  # not even diagnosed


def test_an_unusable_answer_ends_the_run_with_what_was_kept():
    result = ratio_lens(ScriptedLLM(reply(RATIO), "no json", "still none")).auto()
    assert result.stopped.startswith("no usable answer from the LLM in round 2")
    assert result.features == [*RAW, "a_per_b"]
    assert result.cost_usd == pytest.approx((1050 + 2 * 1050) / 1e6)  # the failed calls count


def test_the_child_lens_keeps_rows_folds_and_test_set(machines):
    model, X, y = machines
    context = Context(time_column="timestamp", group_column="machine_id")
    model = XGBClassifier(n_estimators=20, max_depth=3).fit(X[["temperature", "vibration"]], y)
    lens = BoostLens(model, X, y, "average_precision", context=context)
    run = begin(lens)
    child = child_lens(lens, run)
    assert len(child._folds) == len(lens._folds)
    for (a, b), (c, d) in zip(child._folds, lens._folds, strict=True):
        assert np.array_equal(a, c) and np.array_equal(b, d)
    assert child._X_test.index.equals(lens._X_test.index)
    assert lens.model.get_params()["max_depth"] == 3  # the user's model is untouched


def test_ratio_data_is_what_the_tests_assume():
    X, y = make_ratio_data()
    assert 0.2 < y.mean() < 0.35
