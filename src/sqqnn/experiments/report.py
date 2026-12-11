# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""text reports of grid evaluations.

the functions build lines of text and print nothing. the command line prints
them, which keeps the formatting testable.
"""

from dataclasses import dataclass, field
from pathlib import Path

from sqqnn.experiments.search import SearchResult, short_name
from sqqnn.visualisation.styling import format_metric, format_setting, format_title

__all__ = ["ExperimentReport", "render_search"]

PRIMARY_LABEL = "Primary Score"


@dataclass(frozen=True)
class ExperimentReport:
    """what an experiment produced: report lines and the plots it saved."""

    lines: list[str]
    plots: list[Path] = field(default_factory=list)


def _label(result: SearchResult, index: int) -> str:
    """name a candidate by the parameters that vary across the grid.

    when no parameter varies, every parameter is shown.
    """
    names = [short_name(key) for key in result.params[index]]
    columns = {name: result.values_of(name) for name in names}
    varying = [name for name in names if len(set(map(str, columns[name]))) > 1]
    shown = varying if varying else names
    pairs = ", ".join(f"{name}={columns[name][index]}" for name in shown)
    return f"Run [{pairs}]"


def _score_text(mean: float, deviation: float, *, folds: int | None) -> str | float:
    """show a mean alone for a single split, or with its deviation over folds."""
    if folds is None:
        return mean
    return f"{mean:.4f} ± {deviation:.4f}"


def _candidate_lines(result: SearchResult, sign: float, folds: int | None) -> list[str]:
    """one line per candidate with the score of the primary metric."""
    lines: list[str] = []
    for index in range(len(result.params)):
        mean = sign * float(result.means[result.primary][index])
        deviation = float(result.stds[result.primary][index])
        shown = _score_text(mean, deviation, folds=folds)
        lines.append(format_metric(_label(result, index), shown))
    return lines


def _best_lines(result: SearchResult, sign: float, folds: int | None) -> list[str]:
    """the best parameters, then the primary score of the best candidate."""
    best = result.best_index
    lines: list[str] = []
    for name, value in result.best_params.items():
        label = short_name(name).replace("_", " ").title()
        lines.append(format_setting(f"Best {label}", value))
    score = _score_text(
        sign * float(result.means[result.primary][best]),
        float(result.stds[result.primary][best]),
        folds=folds,
    )
    suffix = f" ({folds}-Fold CV)" if folds is not None else ""
    lines.append(format_metric(f"{PRIMARY_LABEL}{suffix}", score))
    return lines


def _secondary_lines(result: SearchResult, folds: int) -> list[str]:
    """the mean and deviation of every other metric for the best candidate."""
    best = result.best_index
    lines: list[str] = []
    for name in result.means:
        if name == result.primary:
            continue
        text = _score_text(
            float(result.means[name][best]), float(result.stds[name][best]), folds=folds
        )
        lines.append(format_metric(name.replace("_", " ").title(), text))
    return lines


def render_search(
    title: str,
    result: SearchResult,
    *,
    folds: int | None = None,
    minimise: bool = False,
) -> list[str]:
    """render a grid evaluation as report lines.

    each candidate gets one line, then the best parameters and the scores of
    the best candidate. with folds, scores are shown as mean plus or minus the
    standard deviation, and every secondary metric is listed too.

    params: title, the result, the number of folds or none for one split, and
    whether the primary score is a loss stored with a negative sign.
    returns: the lines, ending with an empty line.
    """
    sign = -1.0 if minimise else 1.0
    lines = [format_title(title)]
    lines.extend(_candidate_lines(result, sign, folds))
    lines.extend(_best_lines(result, sign, folds))
    if folds is not None:
        lines.extend(_secondary_lines(result, folds))
    return [*lines, ""]
