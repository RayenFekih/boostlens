import json

import pytest

from boostlens import BoostLens, Context
from boostlens.advisor import (
    MAX_SUGGESTIONS,
    SuggestionError,
    advise,
    build_request,
    build_summary,
    parse_answer,
    validate,
)
from boostlens.lens import Constraints
from boostlens.llm import Completion

FEATURES = ["a", "b", "c", "d"]
CONTEXT = Context(
    time_column="when",
    group_column="who",
    constraints=Constraints(keep=["a"]),
)


class FakeLLM:
    """Returns the given answers in order and records what it was asked."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked = []

    def complete(self, system, user):
        self.asked.append((system, user))
        return Completion(self.answers.pop(0), prompt_tokens=100, completion_tokens=20)


def reply(*suggestions):
    return json.dumps({"suggestions": list(suggestions)})


def check(item, classifier=True, features=FEATURES, context=CONTEXT):
    accepted, rejected = validate([item], features, context, classifier)
    return accepted, [r.reason for r in rejected]


def test_valid_suggestions_keep_the_models_order():
    items = [
        {"kind": "advice", "text": "Ask whether 'c' is known at prediction time."},
        {"kind": "set_params", "reason": "overfits", "params": {"max_depth": 3, "gamma": 1.5}},
        {"kind": "drop_features", "reason": "constant", "features": ["b"]},
    ]
    accepted, rejected = validate(items, FEATURES, CONTEXT, True)
    assert [e.kind for e in accepted] == ["advice", "set_params", "drop_features"]
    assert accepted[1].params == {"max_depth": 3, "gamma": 1.5}
    assert accepted[2].features == ["b"] and not rejected


def test_unknown_kind_and_non_objects_are_refused():
    assert check({"kind": "run_code", "code": "x"})[1] == ["unknown kind 'run_code'"]
    assert check("drop everything")[1] == ["a suggestion must be a JSON object"]


@pytest.mark.parametrize(
    "params, message",
    [
        ({"max_depth": 50}, "max_depth=50"),
        ({"max_depth": 3.5}, "max_depth=3.5"),
        ({"learning_rate": 0}, "learning_rate=0"),
        ({"subsample": True}, "subsample=True"),
        ({"subsample": "0.8"}, "subsample='0.8'"),
        ({"early_stopping_rounds": 10}, "'early_stopping_rounds' is not allowed"),
        ({"max_depth": 3, "booster": "gblinear"}, "'booster' is not allowed"),
        ({}, "non-empty params"),
    ],
)
def test_bad_parameters_are_refused(params, message):
    accepted, reasons = check({"kind": "set_params", "reason": "x", "params": params})
    assert not accepted and message in reasons[0]


def test_integer_valued_floats_are_accepted_for_integer_parameters():
    accepted, _ = check({"kind": "set_params", "params": {"n_estimators": 300.0}})
    assert accepted[0].params == {"n_estimators": 300}


def test_scale_pos_weight_is_for_classifiers_only():
    item = {"kind": "set_params", "params": {"scale_pos_weight": 10}}
    assert check(item, classifier=True)[0]
    assert "not allowed" in check(item, classifier=False)[1][0]


@pytest.mark.parametrize(
    "item, message",
    [
        ({"kind": "drop_features", "features": ["zzz"]}, "unknown feature(s): zzz"),
        ({"kind": "drop_features", "features": ["a"]}, "must not be dropped"),  # in keep
        ({"kind": "drop_features", "features": ["b", "c", "d"]}, "fewer than half"),
        ({"kind": "drop_features", "features": []}, "non-empty list"),
        ({"kind": "drop_features", "features": "b"}, "non-empty list"),
    ],
)
def test_bad_feature_drops_are_refused(item, message):
    accepted, reasons = check(item)
    assert not accepted and message in reasons[0]


def test_time_and_group_columns_are_never_dropped():
    features = ["when", "who", "x", "y"]
    for name in ["when", "who"]:
        assert (
            "must not be dropped"
            in check({"kind": "drop_features", "features": [name]}, features=features)[1][0]
        )


def test_half_of_the_features_may_go():
    assert check({"kind": "drop_features", "features": ["b", "c"]})[0]


@pytest.mark.parametrize(
    "text",
    [
        "Normalize the features before training.",
        "Use StandardScaler on all columns.",
        "Apply min-max scaling to the data.",
        "Scale the features to unit variance.",
    ],
)
def test_scaling_advice_is_refused(text):
    assert "tree boosters" in check({"kind": "advice", "text": text})[1][0]


def test_scale_pos_weight_in_text_is_not_mistaken_for_scaling():
    item = {"kind": "set_params", "reason": "Raise scale_pos_weight.", "params": {"gamma": 1}}
    assert check(item)[0]


def test_duplicates_and_the_cap_are_recorded():
    one = {"kind": "set_params", "reason": "a", "params": {"max_depth": 3}}
    again = {"kind": "set_params", "reason": "different words", "params": {"max_depth": 3}}
    accepted, rejected = validate([one, again], FEATURES, CONTEXT, True)
    assert len(accepted) == 1 and "duplicate" in rejected[0].reason
    many = [{"kind": "advice", "text": f"idea {i}"} for i in range(MAX_SUGGESTIONS + 2)]
    accepted, rejected = validate(many, FEATURES, CONTEXT, True)
    assert len(accepted) == MAX_SUGGESTIONS and len(rejected) == 2


def test_json_is_found_inside_prose():
    assert parse_answer('Sure!\n```json\n{"suggestions": []}\n```') == []
    for bad in ["no json", "{broken", '{"other": 1}', '{"suggestions": "x"}']:
        with pytest.raises(ValueError):
            parse_answer(bad)


def test_advise_returns_a_plan_with_usage():
    llm = FakeLLM(reply({"kind": "advice", "text": "ok"}, {"kind": "nope"}))
    plan = advise(llm, {"features": FEATURES}, FEATURES, CONTEXT, True)
    assert len(plan) == 1 and len(plan.rejected) == 1
    assert plan.usage["calls"] == 1 and plan.usage["prompt_tokens"] == 100
    assert "Refused by code" in str(plan) and "1. ok" in str(plan)


def test_bad_json_is_repaired_once():
    llm = FakeLLM("I cannot do that", reply({"kind": "advice", "text": "fine"}))
    plan = advise(llm, {}, FEATURES, CONTEXT, True)
    assert len(plan) == 1 and plan.usage["calls"] == 2
    assert "no JSON object" in llm.asked[1][1] and "no JSON object" not in llm.asked[0][1]


def test_two_failures_raise_with_raw_answers_and_usage():
    llm = FakeLLM("nope", "still {not json")
    with pytest.raises(SuggestionError) as raised:
        advise(llm, {}, FEATURES, CONTEXT, True)
    assert raised.value.answers == ["nope", "still {not json"]
    assert raised.value.usage["prompt_tokens"] == 200


def test_prompt_lists_only_allowed_parameters():
    classifier = build_request({}, True).system
    regressor = build_request({}, False).system
    assert "scale_pos_weight" in classifier and "scale_pos_weight" not in regressor
    assert "early_stopping" not in classifier


def test_request_prints_without_sending():
    request = build_request({"features": FEATURES}, True)
    assert "nothing sent" in str(request) and request.input_tokens > 100
    assert request.cost(1.0, 2.0, 1000) > 0


def test_summary_holds_no_data_values(machines):
    model, X, y = machines
    context = Context(
        description="Machine failures", time_column="timestamp", group_column="machine_id"
    )
    lens = BoostLens(model, X, y, "average_precision", context=context)
    report = lens.diagnose()
    summary = build_summary(
        report, lens.features, context, "XGBClassifier", model.get_params(), True, len(y)
    )
    text = json.dumps(summary, default=str)
    assert set(summary) == {
        "task",
        "rows",
        "features",
        "context",
        "model_class",
        "model_params",
        "scores",
        "findings",
        "assumptions",
    }
    assert summary["model_params"]["max_depth"] == 3
    assert "learning_rate" not in summary["model_params"]  # unset, so nothing to report
    for value in X["machine_id"].unique():
        assert f'"{value}"' not in text
    for value in X["temperature"].head(20):
        assert f"{value:.4f}" not in text
    assert str(X["timestamp"].iloc[0]) not in text


def test_suggest_through_the_lens(machines):
    model, X, y = machines
    llm = FakeLLM(reply({"kind": "set_params", "reason": "overfits", "params": {"max_depth": 2}}))
    lens = BoostLens(model, X, y, "average_precision", llm=llm)
    report = lens.diagnose()
    plan = lens.suggest()
    assert plan[0].params == {"max_depth": 2}
    assert json.loads(llm.asked[0][1])["scores"] == report.scores  # reused, not recomputed


def test_dry_run_sends_nothing_and_needs_no_llm(machines):
    model, X, y = machines
    llm = FakeLLM()
    request = BoostLens(model, X, y, "average_precision", llm=llm).suggest(dry_run=True)
    assert "nothing sent" in str(request) and not llm.asked
    assert BoostLens(model, X, y, "average_precision").suggest(dry_run=True).input_tokens > 100


def test_suggest_without_an_llm_raises_a_clear_error(machines):
    model, X, y = machines
    with pytest.raises(SuggestionError, match="No LLM configured"):
        BoostLens(model, X, y, "average_precision").suggest()


def test_prompt_explains_the_library_and_asks_to_build_on_findings():
    prompt = build_request({}, True).system
    for needle in [
        "boostlens",
        "build on the findings",
        "assumptions",
        "XGBoost default",
        "baseline",
    ]:
        assert needle in prompt
    # the token cost of this context stays modest
    assert build_request({}, True).input_tokens < 1500
