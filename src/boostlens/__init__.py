"""Diagnose why an XGBoost model underperforms, test fixes, and show proof."""

from boostlens.advisor import SuggestionError
from boostlens.config import Settings
from boostlens.lens import BoostLens, Constraints, Context
from boostlens.llm import LLM, Completion, LLMError, OpenAICompatible
from boostlens.report import Estimate, Experiment, Finding, Plan, Rejected, Report, Result, Trial

__all__ = [
    "LLM",
    "BoostLens",
    "Completion",
    "Constraints",
    "Context",
    "Estimate",
    "Experiment",
    "Finding",
    "LLMError",
    "OpenAICompatible",
    "Plan",
    "Rejected",
    "Report",
    "Result",
    "Settings",
    "SuggestionError",
    "Trial",
]
