"""Diagnose why an XGBoost model underperforms, test fixes, and show proof."""

from boostlens.diagnostics import Thresholds
from boostlens.lens import BoostLens, Constraints, Context
from boostlens.report import Finding, Report

__all__ = ["BoostLens", "Constraints", "Context", "Finding", "Report", "Thresholds"]
