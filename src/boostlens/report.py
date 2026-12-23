"""What `diagnose()` returns: findings, questions and the assumptions behind them."""

from dataclasses import asdict, dataclass, field
from typing import Literal

import pandas as pd

from boostlens.features import FeatureSpec, add_columns


@dataclass(frozen=True)
class Finding:
    check: str
    severity: Literal["problem", "warning", "info"]
    message: str
    evidence: dict = field(default_factory=dict)
    question: str | None = None  # something only the user can answer


@dataclass(frozen=True)
class Report:
    findings: list[Finding] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    checks_run: list[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)  # higher is better, so errors are negative

    @property
    def questions(self) -> list[str]:
        return [f.question for f in self.findings if f.question]

    def to_dict(self) -> dict:
        return asdict(self) | {"questions": self.questions}

    def __str__(self) -> str:
        findings = [f"[{f.severity}] {f.check}: {f.message}" for f in self.findings]
        scores = []
        if s := self.scores:
            sign = -1 if s["metric"].startswith("neg_") else 1
            scores = [
                f"{s['metric'].removeprefix('neg_')}: validation {sign * s['validation']:.3g} "
                f"(+/- {s['validation_std']:.2g} across folds), training {sign * s['train']:.3g}, "
                f"ignoring the features {sign * s['baseline']:.3g}"
            ]
        sections = {
            "Scores": scores,
            "Findings": findings or (["No problems found by these checks."] if scores else []),
            "Questions for you": self.questions,
            "Assumptions": self.assumptions,
            "Checks run": [", ".join(self.checks_run) or "none"],
        }
        lines = []
        for title, items in sections.items():
            if items:
                lines += [title, *(f"  - {item}" for item in items)]
        return "\n".join(lines)


@dataclass(frozen=True)
class Experiment:
    """One validated suggestion. Nothing is trained or changed until `apply()` tests it."""

    kind: Literal["set_params", "drop_features", "add_feature", "advice"]
    reason: str
    params: dict = field(default_factory=dict)  # set_params
    features: list[str] = field(default_factory=list)  # drop_features
    text: str = ""  # advice
    feature: FeatureSpec | None = None  # add_feature

    @property
    def what(self) -> str:
        """The change itself, without its reason."""
        if self.kind == "set_params":
            return "Set " + ", ".join(f"{k}={v}" for k, v in self.params.items())
        if self.kind == "drop_features":
            return "Drop " + ", ".join(self.features)
        if self.kind == "add_feature":
            return f"Add {self.feature}"
        return self.text

    def __str__(self) -> str:
        reason = f" -- {self.reason}" if self.reason and self.kind != "advice" else ""
        return self.what + reason


@dataclass(frozen=True)
class Rejected:
    """A proposal that code refused, with the rule it broke."""

    proposal: dict
    reason: str


@dataclass(frozen=True)
class Plan:
    """What `suggest()` returns: ranked experiments, refused proposals and tokens used."""

    experiments: list[Experiment] = field(default_factory=list)
    rejected: list[Rejected] = field(default_factory=list)
    usage: dict = field(default_factory=dict)  # prompt_tokens, completion_tokens, calls, ...

    def __getitem__(self, index):
        return self.experiments[index]

    def __len__(self) -> int:
        return len(self.experiments)

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        lines = [f"{i}. {e}" for i, e in enumerate(self.experiments, 1)]
        lines = lines or ["No suggestions."]
        if self.rejected:
            lines += ["Refused by code:", *(f"  - {r.reason}" for r in self.rejected)]
        return "\n".join(lines)


@dataclass(frozen=True)
class Trial:
    """One step of `apply()`: what was tried, what was measured, and what was decided.

    `kind` says how it was judged: a "constraint" or a "correction" is applied first and not
    judged by score; an "experiment" is accepted only if it beats the noise.
    """

    kind: Literal["constraint", "correction", "experiment"]
    decision: Literal["accepted", "rejected", "skipped"]
    reason: str
    experiment: Experiment | None = None
    features: list[str] = field(default_factory=list)  # removed by a constraint or correction
    finding: str | None = None  # the finding a correction answers
    question: str | None = None  # the question that finding asked
    params: dict = field(default_factory=dict)  # parameter changes in force after this step
    removed: list[str] = field(default_factory=list)  # features removed after this step
    added: list[str] = field(default_factory=list)  # new features in the setup after this step
    before: dict = field(default_factory=dict)  # measures of the best configuration before
    after: dict = field(default_factory=dict)  # measures of this candidate
    fold_scores: list[float] = field(default_factory=list)  # candidate, validation, per fold
    gain: float | None = None  # mean per-fold gain over the best so far (higher is better)
    noise: float | None = None  # noise_multiplier times the spread of the per-fold gains
    trade: str | None = None  # what was given up, when accepted at a lower score
    seconds: float = 0.0
    round: int = 0  # the auto() round that proposed it; 0 for apply() and preconditions

    def __str__(self) -> str:
        what = str(self.experiment) if self.experiment else ", ".join(self.features)
        return f"[{self.decision}] {self.kind}: {what} -- {self.reason}" + (
            f" ({self.trade})" if self.trade else ""
        )


def _score(metric: str, value: float) -> str:
    return f"{-value:.4g}" if metric.startswith("neg_") else f"{value:.4g}"


@dataclass
class Result:
    """What `apply()` returns: every step with its numbers, the winner, and one test-set check.

    `model` is the winner refit on all development rows. Your own model is never changed.
    """

    metric: str
    trials: list[Trial] = field(default_factory=list)
    baselines: dict = field(default_factory=dict)  # measures before and after each precondition
    params: dict = field(default_factory=dict)  # parameter changes kept, on top of your model
    removed: list[str] = field(default_factory=list)  # features removed
    features: list[str] = field(default_factory=list)  # features the winner uses, new ones last
    added: list[FeatureSpec] = field(default_factory=list)  # new features, built from your columns
    test: dict = field(default_factory=dict)  # locked test scores: "original" and "final"
    assumptions: list[str] = field(default_factory=list)
    model_class: str = ""
    model_params: dict = field(default_factory=dict)  # every parameter of the winner, as literals
    model: object = field(default=None, repr=False, compare=False)
    # auto() only
    rounds: list[dict] = field(default_factory=list)  # tokens, cost and counts per round
    stopped: str | None = None  # why the loop ended
    cost_usd: float | None = None  # LLM cost of the whole run; None when prices are not set
    open_questions: list[str] = field(default_factory=list)  # unanswered, about features in use

    @property
    def accepted(self) -> list[Trial]:
        return [t for t in self.trials if t.decision == "accepted"]

    def to_dict(self) -> dict:
        data = {k: v for k, v in asdict(self).items() if k != "model"}
        return data

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """The columns `model` expects, new features included, for rows shaped like X_train."""
        return add_columns(X, self.added)[self.features]

    def to_python(self) -> str:
        """The winning pipeline as plain Python: new features, model class, parameters, features."""
        args = ",\n".join(f"    {k}={v!r}" for k, v in self.model_params.items())
        lines = []
        if self.added:
            lines += ["import pandas as pd", ""]
        lines += [f"from xgboost import {self.model_class}", ""]
        if self.added:
            lines += [
                "",
                "def add_features(df):",
                "    df = df.copy()",
                *(f"    {spec.code()}" for spec in self.added),
                "    return df",
                "",
                "",
            ]
        lines += [
            f"FEATURES = {self.features!r}",
            "",
            f"model = {self.model_class}(\n{args},\n)" if args else f"model = {self.model_class}()",
        ]
        if self.added:
            lines.append("X_train = add_features(X_train)")
        lines.append("model.fit(X_train[FEATURES], y_train)")
        return "\n".join(lines) + "\n"

    def __str__(self) -> str:
        metric = self.metric
        names = {
            "original": "Your model, refit on the folds",
            "after_constraints": "After constraints",
            "after_corrections": "After corrections you confirmed",
        }
        scores = [
            f"{label}: validation {_score(metric, self.baselines[key]['validation'])}"
            for key, label in names.items()
            if key in self.baselines
        ]
        if self.trials:
            final = self.trials[-1]
            last = final.after if final.decision == "accepted" else final.before
            if self.accepted:
                scores.append(f"Final: validation {_score(metric, last['validation'])}")
        steps = [f"{i}. {t}" for i, t in enumerate(self.trials, 1)] or ["Nothing to test."]
        sections = {"Validation": scores, "Steps": steps}
        if self.rounds or self.stopped:
            cost = "unknown cost" if self.cost_usd is None else f"{self.cost_usd:.4f} USD"
            sections["Rounds"] = [
                f"{r['round']}: {r['prompt_tokens']} tokens in, {r['completion_tokens']} out; "
                f"{r['proposed']} proposed, {r['refused']} refused by code, {r['accepted']} kept"
                for r in self.rounds
            ] + [f"Stopped: {self.stopped}. In total {cost}."]
        if self.open_questions:
            sections["Unanswered, so the score may be inflated"] = self.open_questions
        if self.test:
            sections["Locked test set"] = [
                f"{label}: {_score(metric, self.test[key])}"
                for key, label in (("original", "your original setup, refit"), ("final", "final"))
            ]
        sections["Assumptions"] = self.assumptions
        lines = []
        for title, items in sections.items():
            if items:
                lines += [title, *(f"  - {item}" for item in items)]
        return "\n".join(lines)


@dataclass(frozen=True)
class Estimate:
    """What `auto(dry_run=True)` returns: the worst case, before anything is sent."""

    rounds: int
    input_tokens: int  # rough, for the first call; later calls add the tried changes
    output_tokens: int  # the most one answer may use
    calls: int  # worst case: an unusable answer is asked again once
    cost_usd: float | None  # None when prices are not set
    max_cost_usd: float
    refits: int  # at most: trial budget times folds

    def __str__(self) -> str:
        cost = (
            "unknown (no prices set)"
            if self.cost_usd is None
            else f"at most {self.cost_usd:.4f} USD (prices read as USD per million tokens)"
        )
        return (
            f"Up to {self.rounds} rounds, {self.calls} LLM calls of about {self.input_tokens} "
            f"tokens in and at most {self.output_tokens} out each. Cost: {cost}; the run stops "
            f"before a call that could pass max_cost_usd={self.max_cost_usd:g}. Up to "
            f"{self.refits} local refits. Nothing was sent."
        )
