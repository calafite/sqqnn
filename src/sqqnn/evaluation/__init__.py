# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""evaluation helpers: binary metrics over scikit-learn."""

from sqqnn.evaluation.metrics import (
    DEFAULT_LABELS,
    BinaryReport,
    binary_report,
    binary_scorers,
)

__all__ = ["DEFAULT_LABELS", "BinaryReport", "binary_report", "binary_scorers"]
