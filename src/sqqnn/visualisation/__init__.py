# author: Walter Linhares
# created: 2026-08-06
# modified: 2026-12-11
"""plots and terminal styling for the experiments.

plotting needs the optional plots extra. importing this package does not
import matplotlib, so the rest of sqqnn works without it.
"""

from sqqnn.visualisation.plots import (
    plot_convergence,
    plot_decision_boundary,
    plot_scores,
)
from sqqnn.visualisation.styling import (
    Style,
    format_metric,
    format_setting,
    format_title,
    paint,
)

__all__ = [
    "Style",
    "format_metric",
    "format_setting",
    "format_title",
    "paint",
    "plot_convergence",
    "plot_decision_boundary",
    "plot_scores",
]
