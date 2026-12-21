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
