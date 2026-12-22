"""What `diagnose()` returns: findings, questions and the assumptions behind them."""

from dataclasses import asdict, dataclass, field
from typing import Literal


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
    """One validated suggestion. Nothing is trained or changed until stage 3."""

    kind: Literal["set_params", "drop_features", "advice"]
    reason: str
    params: dict = field(default_factory=dict)  # set_params
    features: list[str] = field(default_factory=list)  # drop_features
    text: str = ""  # advice

    def __str__(self) -> str:
        if self.kind == "set_params":
            what = "Set " + ", ".join(f"{k}={v}" for k, v in self.params.items())
        elif self.kind == "drop_features":
            what = "Drop " + ", ".join(self.features)
        else:
            what = self.text
        return f"{what}" + (f" -- {self.reason}" if self.reason and self.kind != "advice" else "")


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
