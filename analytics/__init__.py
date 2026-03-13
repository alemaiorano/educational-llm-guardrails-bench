"""
Analytics module for educational LLM guardrails evaluation.

This module provides:
- benchmark_guardrails: Core benchmarking logic
- statistical_utils: Statistical analysis functions
- severity_classification: Attack severity classification
- simulate: Multi-layer defense simulation
"""

from analytics.statistical_utils import (
    ConfusionCounts,
    confusion_counts,
    mcnemar_exact,
    point_metrics,
    stratified_bootstrap_metrics,
    wilson_interval,
)

__all__ = [
    "ConfusionCounts",
    "confusion_counts",
    "point_metrics",
    "stratified_bootstrap_metrics",
    "wilson_interval",
    "mcnemar_exact",
]
