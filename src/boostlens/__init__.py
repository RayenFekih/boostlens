"""Diagnose why an XGBoost model underperforms, test fixes, and show proof."""

from boostlens.config import Settings
from boostlens.lens import BoostLens, Constraints, Context
from boostlens.report import Finding, Report

__all__ = ["BoostLens", "Constraints", "Context", "Finding", "Report", "Settings"]
