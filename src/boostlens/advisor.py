"""Ask a language model for experiments, and let code decide which proposals are acceptable.

The model sees a short summary (names, numbers, finding texts), never rows. Every proposal is
validated here: a parameter must be on the allowlist and in range, a dropped feature must exist and
be allowed to go. What the model says is advice; what code accepts is the plan.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from boostlens.llm import LLM, Completion
from boostlens.report import Experiment, Plan, Rejected, Report

if TYPE_CHECKING:
    from boostlens.lens import Context

MAX_SUGGESTIONS = 6
MAX_TEXT = 600  # characters kept from a reason or advice text

# name: (low, high, integer?). Inclusive. Early stopping and scaling are deliberately absent.
PARAMS: dict[str, tuple[float, float, bool]] = {
    "n_estimators": (10, 2000, True),
    "max_depth": (1, 12, True),
    "learning_rate": (0.005, 0.5, False),
    "min_child_weight": (0, 100, False),
    "gamma": (0, 20, False),
    "subsample": (0.3, 1, False),
    "colsample_bytree": (0.3, 1, False),
    "reg_alpha": (0, 100, False),
    "reg_lambda": (0, 100, False),
    "scale_pos_weight": (0.1, 1000, False),  # classifiers only
}
CLASSIFIER_ONLY = {"scale_pos_weight"}

_SCALING = re.compile(
    r"normali[sz]|standardi[sz]|min-?max|standardscaler|feature scaling"
    r"|scal(?:e|ing) (?:of )?(?:the |your )?(?:features|data|inputs|columns)",
    re.IGNORECASE,
)


class SuggestionError(RuntimeError):
    """No usable answer. `answers` holds the raw replies and `usage` the tokens spent."""

    def __init__(self, message: str, answers: list[str], usage: dict):
        super().__init__(message)
        self.answers = answers
        self.usage = usage


def _system_prompt(classifier: bool) -> str:
    allowed = "\n".join(
        f"  - {name}: {'integer' if integer else 'number'} from {low:g} to {high:g}"
        for name, (low, high, integer) in PARAMS.items()
        if classifier or name not in CLASSIFIER_ONLY
    )
    return f"""You advise on improving an XGBoost model. You receive a JSON summary of automatic \
diagnostics: feature names, scores, findings and settings. You never see data rows.

Reply with one JSON object and nothing else:
{{"suggestions": [ ... ]}}
List at most {MAX_SUGGESTIONS} suggestions, best first. Each is one of:
  {{"kind": "set_params", "reason": "...", "params": {{"<name>": <number>}}}}
  {{"kind": "drop_features", "reason": "...", "features": ["<feature name>"]}}
  {{"kind": "advice", "text": "..."}}

Rules:
- set_params may only use these parameters and ranges:
{allowed}
- drop_features may only name features listed in the summary, never one in constraints.keep, \
and must leave at least half of the features.
- Use advice for anything else, such as a question to answer or a feature idea. Never suggest \
scaling or normalizing features: tree boosters do not need it.
- Tie every suggestion to a finding or a score in the summary. Keep each reason under two \
sentences.
- Respect context.priority and context.constraints. If there is no problem to fix, return an \
empty list."""


def build_summary(
    report: Report,
    features: list[str],
    context: Context,
    model_params: dict,
    classifier: bool,
    n_rows: int,
) -> dict:
    """The only thing sent to the model. See docs/suggestions.md for every field."""
    ctx = {
        "description": context.description,
        "time_column": context.time_column,
        "group_column": context.group_column,
        "feature_descriptions": dict(context.feature_descriptions),
        "priority": context.priority,
        "constraints": {
            "keep": list(context.constraints.keep),
            "exclude": list(context.constraints.exclude),
        },
    }
    return {
        "task": "binary classification" if classifier else "regression",
        "rows": n_rows,
        "features": features,
        "context": {k: v for k, v in ctx.items() if v},
        "model_params": {k: v for k, v in model_params.items() if k in PARAMS and v is not None},
        "scores": report.scores,
        "findings": [
            {
                "check": f.check,
                "severity": f.severity,
                "message": f.message,
                "evidence": f.evidence,
                "question": f.question,
            }
            for f in report.findings
        ],
        "assumptions": report.assumptions,
    }


@dataclass(frozen=True)
class Request:
    """The exact text that would be sent, with a rough size. Printing it sends nothing."""

    system: str
    user: str

    @property
    def input_tokens(self) -> int:
        """Rough: 4 characters per token. Providers count differently, some add overhead."""
        return math.ceil((len(self.system) + len(self.user)) / 4)

    def cost(self, price_input: float, price_output: float, output_tokens: int) -> float:
        """Estimated cost, with prices per million tokens in any currency."""
        return (self.input_tokens * price_input + output_tokens * price_output) / 1e6

    def __str__(self) -> str:
        return (
            f"--- system ---\n{self.system}\n--- user ---\n{self.user}\n"
            f"--- about {self.input_tokens} input tokens (rough), nothing sent ---"
        )


def build_request(summary: dict, classifier: bool) -> Request:
    return Request(_system_prompt(classifier), json.dumps(summary, indent=1, default=str))


def parse_answer(text: str) -> list:
    """The suggestions list from an answer, or ValueError saying what was wrong."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("the answer contained no JSON object")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        raise ValueError(f"the JSON could not be parsed ({error.msg})") from None
    if not isinstance(data, dict) or not isinstance(data.get("suggestions"), list):
        raise ValueError('the JSON object has no "suggestions" list')
    return data["suggestions"]


def _number(value, integer: bool):
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    if integer:
        return int(value) if float(value).is_integer() else None
    return float(value)


def _check(item, features: list[str], context: Context, classifier: bool) -> Experiment:
    """Turn one proposal into an Experiment, or raise ValueError with the rule it broke."""
    if not isinstance(item, dict):
        raise ValueError("a suggestion must be a JSON object")
    kind = item.get("kind")
    reason = str(item.get("reason") or "").strip()[:MAX_TEXT]
    if kind == "set_params":
        params = item.get("params")
        if not isinstance(params, dict) or not params:
            raise ValueError("set_params needs a non-empty params object")
        clean = {}
        for name, value in params.items():
            if name not in PARAMS or (name in CLASSIFIER_ONLY and not classifier):
                raise ValueError(f"parameter '{name}' is not allowed")
            low, high, integer = PARAMS[name]
            number = _number(value, integer)
            if number is None or not low <= number <= high:
                kind_of = "an integer" if integer else "a number"
                raise ValueError(f"{name}={value!r} must be {kind_of} from {low:g} to {high:g}")
            clean[name] = number
        _no_scaling(reason)
        return Experiment("set_params", reason, params=clean)
    if kind == "drop_features":
        names = item.get("features")
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ValueError("drop_features needs a non-empty list of feature names")
        names = list(dict.fromkeys(names))
        if unknown := [n for n in names if n not in features]:
            raise ValueError(f"unknown feature(s): {', '.join(unknown)}")
        protected = {*context.constraints.keep, context.time_column, context.group_column}
        if blocked := [n for n in names if n in protected]:
            raise ValueError(f"feature(s) {', '.join(blocked)} must not be dropped")
        if len(features) - len(names) < math.ceil(len(features) / 2):
            raise ValueError("dropping these would leave fewer than half of the features")
        _no_scaling(reason)
        return Experiment("drop_features", reason, features=names)
    if kind == "advice":
        text = str(item.get("text") or "").strip()[:MAX_TEXT]
        if not text:
            raise ValueError("advice needs text")
        _no_scaling(text)
        return Experiment("advice", reason, text=text)
    raise ValueError(f"unknown kind {kind!r}")


def _no_scaling(text: str) -> None:
    if _SCALING.search(text):
        raise ValueError("scaling or normalizing features does nothing for tree boosters")


def validate(
    proposals: list, features: list[str], context: Context, classifier: bool
) -> tuple[list[Experiment], list[Rejected]]:
    """Keep the acceptable proposals in the model's order; record why the others were refused."""
    accepted, rejected, seen = [], [], set()
    for item in proposals:
        shown = item if isinstance(item, dict) else {"value": repr(item)[:100]}
        try:
            experiment = _check(item, features, context, classifier)
        except ValueError as error:
            rejected.append(Rejected(shown, str(error)))
            continue
        key = (
            experiment.kind,
            json.dumps(experiment.params, sort_keys=True),
            tuple(sorted(experiment.features)),
            experiment.text.lower(),
        )
        if key in seen:
            rejected.append(Rejected(shown, "duplicate of an earlier suggestion"))
        elif len(accepted) >= MAX_SUGGESTIONS:
            rejected.append(Rejected(shown, f"more than {MAX_SUGGESTIONS} suggestions"))
        else:
            seen.add(key)
            accepted.append(experiment)
    return accepted, rejected


def advise(
    llm: LLM, summary: dict, features: list[str], context: Context, classifier: bool
) -> Plan:
    """Ask once; if the answer is not usable JSON, ask once more; then give up."""
    request = build_request(summary, classifier)
    answers: list[str] = []
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    problem = ""
    for _ in range(2):
        user = request.user
        if problem:
            user += (
                f"\n\nYour previous answer could not be used: {problem}. "
                "Reply again with only the JSON object."
            )
        done: Completion = llm.complete(request.system, user)
        answers.append(done.text)
        usage["calls"] += 1
        usage["prompt_tokens"] += done.prompt_tokens
        usage["completion_tokens"] += done.completion_tokens
        usage["reasoning_tokens"] += done.reasoning_tokens
        try:
            proposals = parse_answer(done.text)
        except ValueError as error:
            problem = str(error)
            continue
        experiments, rejected = validate(proposals, features, context, classifier)
        return Plan(experiments, rejected, usage)
    raise SuggestionError(f"No usable answer after 2 tries: {problem}.", answers, usage)
