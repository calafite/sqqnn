# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""classification experiments: spirals, moons, wbcd and digits.

spirals, moons and digits score on a fixed test part. wbcd keeps the owner
protocol: stratified 10-fold cross validation with shuffling and seed 42,
reporting the mean and the standard deviation over the folds. digits has ten
classes, so it uses the one-versus-rest reduction around the binary classifier.
"""

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.model_selection import StratifiedKFold

from sqqnn.evaluation import binary_scorers
from sqqnn.experiments.datasets import (
    Holdout,
    digits_holdout,
    moons_holdout,
    spirals_holdout,
    wbcd_data,
)
from sqqnn.experiments.options import RANDOM_SEED, ExperimentOptions
from sqqnn.experiments.report import ExperimentReport, render_search
from sqqnn.experiments.search import SearchResult, evaluate_grid, holdout_split
from sqqnn.multiclass import one_vs_rest
from sqqnn.neuron import SqqnnClassifier
from sqqnn.visualisation.plots import plot_decision_boundary, plot_scores

__all__ = ["run_digits", "run_moons", "run_spirals", "run_wbcd"]

ACCURACY = "accuracy"
CV_FOLDS = 10


def _evaluate_holdout(
    estimator: BaseEstimator, grid: dict[str, list[Any]], holdout: Holdout
) -> SearchResult:
    """score a grid by accuracy on the test part of a holdout split."""
    features = np.vstack([holdout.train.features, holdout.test.features])
    labels = np.concatenate([holdout.train.labels, holdout.test.labels])
    splits = holdout_split(len(holdout.train.features), len(holdout.test.features))
    return evaluate_grid(
        estimator, grid, (features, labels), splits, {ACCURACY: ACCURACY}, ACCURACY
    )


def _plot_degrees(
    result: SearchResult, title: str, options: ExperimentOptions
) -> list[Path]:
    """plot the primary score of each candidate against its degree."""
    if not options.plots:
        return []
    path = plot_scores(
        result.values_of("degree"),
        [float(score) for score in result.means[result.primary]],
        title,
        "degree",
        folder=options.folder,
        show=options.show,
    )
    return [path]


def _plot_boundary(
    holdout: Holdout,
    best_params: dict[str, Any],
    title: str,
    options: ExperimentOptions,
) -> list[Path]:
    """refit the best candidate on the training part and plot its regions."""
    if not options.plots:
        return []
    model = SqqnnClassifier(**best_params)
    model.fit(holdout.train.features, holdout.train.labels)
    path = plot_decision_boundary(
        model,
        holdout.test.features,
        holdout.test.labels,
        title,
        folder=options.folder,
        show=options.show,
    )
    return [path]


def run_spirals(options: ExperimentOptions) -> ExperimentReport:
    """compare the standard and fourier bases on two noisy spirals."""
    holdout = spirals_holdout()
    grid: dict[str, list[Any]] = {
        "degree": [4],
        "basis": ["standard", "fourier"],
        "scale": [True],
    }
    result = _evaluate_holdout(SqqnnClassifier(), grid, holdout)
    lines = render_search("TWO SPIRALS | BASIS MAPPING", result)
    basis = str(result.best_params["basis"]).title()
    plots = _plot_boundary(
        holdout, result.best_params, f"Spirals: {basis} Basis Boundary", options
    )
    return ExperimentReport(lines, plots)


def run_moons(options: ExperimentOptions) -> ExperimentReport:
    """study the effect of the degree on two noisy half circles."""
    holdout = moons_holdout()
    grid: dict[str, list[Any]] = {"degree": [1, 2, 3, 4], "scale": [False]}
    result = _evaluate_holdout(SqqnnClassifier(), grid, holdout)
    lines = render_search("TWO MOONS | CLASSIFICATION", result)
    plots = _plot_degrees(result, "Moons Dataset: Impact of Basis Degree", options)
    plots += _plot_boundary(
        holdout, result.best_params, "Two Moons Decision Boundary", options
    )
    return ExperimentReport(lines, plots)


def run_wbcd(options: ExperimentOptions) -> ExperimentReport:
    """cross validate the degree on the breast cancer data.

    protocol: stratified 10-fold, shuffled, seed 42. every candidate sees the
    same folds. all binary metrics are reported as mean and standard deviation.
    """
    data = wbcd_data()
    grid: dict[str, list[Any]] = {"degree": [1, 2, 3, 4], "scale": [False]}
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    result = evaluate_grid(
        SqqnnClassifier(),
        grid,
        (data.features, data.labels),
        folds,
        binary_scorers(),
        ACCURACY,
    )
    lines = render_search("WBCD | CLASSIFICATION (10-FOLD CV)", result, folds=CV_FOLDS)
    plots = _plot_degrees(result, "WBCD: Impact of Basis Degree", options)
    return ExperimentReport(lines, plots)


def run_digits(options: ExperimentOptions) -> ExperimentReport:
    """classify the ten digits with one-versus-rest, comparing degrees one to three."""
    grid: dict[str, list[Any]] = {
        "estimator__degree": [1, 2, 3],
        "estimator__scale": [True],
    }
    result = _evaluate_holdout(one_vs_rest(SqqnnClassifier()), grid, digits_holdout())
    lines = render_search("DIGITS | MULTI-CLASS CLASSIFICATION", result)
    plots = _plot_degrees(result, "Digits: Impact of Basis Degree", options)
    return ExperimentReport(lines, plots)
