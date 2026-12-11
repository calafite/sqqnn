# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the text report of a grid evaluation."""

import re

import numpy as np

from sqqnn.experiments.report import ExperimentReport, render_search
from sqqnn.experiments.search import SearchResult


def plain(lines: list[str]) -> list[str]:
    """strip colour codes from report lines."""
    return [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in lines]


def make_result() -> SearchResult:
    """two candidates that differ in degree, with two metrics."""
    return SearchResult(
        params=[
            {"degree": 1, "scale": False},
            {"degree": 2, "scale": False},
        ],
        means={"accuracy": np.array([0.8, 0.9]), "f1_score": np.array([0.7, 0.85])},
        stds={"accuracy": np.array([0.01, 0.02]), "f1_score": np.array([0.03, 0.04])},
        primary="accuracy",
    )


def test_single_split_report() -> None:
    """candidates are labelled by the parameter that varies, then the best is shown."""
    lines = plain(render_search("demo", make_result()))
    assert "[DEMO]" in lines[0]
    assert "Run [degree=1]: 0.8000" in lines[1]
    assert "Run [degree=2]: 0.9000" in lines[2]
    assert any("Best Degree: 2" in line for line in lines)
    assert any("Primary Score: 0.9000" in line for line in lines)
    assert lines[-1] == ""


def test_cross_validation_report_has_deviations_and_secondary_metrics() -> None:
    """folds add the plus or minus part and list the other metrics."""
    lines = plain(render_search("demo", make_result(), folds=10))
    assert any("Run [degree=2]: 0.9000 ± 0.0200" in line for line in lines)
    assert any("Primary Score (10-Fold CV): 0.9000 ± 0.0200" in line for line in lines)
    assert any("F1 Score: 0.8500 ± 0.0400" in line for line in lines)


def test_minimise_flips_the_sign_of_stored_scores() -> None:
    """losses stored as negative scores are shown as positive numbers."""
    result = SearchResult(
        params=[{"degree": 1}, {"degree": 2}],
        means={"mse": np.array([-0.5, -0.1])},
        stds={"mse": np.zeros(2)},
        primary="mse",
    )
    lines = plain(render_search("loss", result, minimise=True))
    assert any("Run [degree=2]: 0.1000" in line for line in lines)
    assert any("Primary Score: 0.1000" in line for line in lines)


def test_unvarying_parameters_are_all_shown() -> None:
    """with a single candidate every parameter appears in its label."""
    result = SearchResult(
        params=[{"degree": 1, "epochs": 5}],
        means={"accuracy": np.array([1.0])},
        stds={"accuracy": np.zeros(1)},
        primary="accuracy",
    )
    lines = plain(render_search("one", result))
    assert "Run [degree=1, epochs=5]" in lines[1]


def test_nested_parameter_names_are_shortened() -> None:
    """the learner prefix of meta-estimators is not shown."""
    result = SearchResult(
        params=[{"estimator__degree": 1}, {"estimator__degree": 2}],
        means={"accuracy": np.array([0.5, 0.6])},
        stds={"accuracy": np.zeros(2)},
        primary="accuracy",
    )
    lines = plain(render_search("nested", result))
    assert any("Best Degree: 2" in line for line in lines)


def test_report_container_defaults() -> None:
    """a report without plots has an empty list of them."""
    assert ExperimentReport(["a"]).plots == []
