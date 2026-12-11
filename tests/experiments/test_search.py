# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the grid evaluation helpers."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.datasets import make_blobs
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold

from sqqnn.experiments.search import (
    SearchResult,
    evaluate_grid,
    holdout_split,
    short_name,
)
from sqqnn.neuron import SqqnnClassifier


def make_result(scores: list[float]) -> SearchResult:
    """build a result with one parameter and the given primary scores."""
    return SearchResult(
        params=[{"estimator__degree": index + 1} for index in range(len(scores))],
        means={"accuracy": np.array(scores)},
        stds={"accuracy": np.zeros(len(scores))},
        primary="accuracy",
    )


def test_best_candidate_is_the_highest_and_first_on_ties() -> None:
    """the first of the equal maxima wins."""
    result = make_result([0.5, 0.9, 0.9, 0.1])
    assert result.best_index == 1
    assert result.best_params == {"estimator__degree": 2}


def test_values_of_uses_short_names() -> None:
    """parameters are found by their name without the nesting prefix."""
    result = make_result([0.1, 0.2, 0.3])
    assert result.values_of("degree") == [1, 2, 3]
    assert short_name("estimator__scale") == "scale"
    assert short_name("scale") == "scale"


def test_holdout_split_layout() -> None:
    """train rows come first and test rows follow."""
    (train, test), *rest = holdout_split(3, 2)
    assert rest == []
    assert_array_equal(train, [0, 1, 2])
    assert_array_equal(test, [3, 4])


@pytest.mark.parametrize(("train", "test"), [(0, 1), (1, 0), (-1, 2)])
def test_holdout_split_rejects_empty_parts(train: int, test: int) -> None:
    """an empty part raises a value error."""
    with pytest.raises(ValueError, match="at least one"):
        holdout_split(train, test)


def test_evaluate_grid_scores_every_candidate() -> None:
    """every combination of the grid gets a mean and a deviation per metric."""
    features, labels = make_blobs(n_samples=60, centers=2, random_state=0)
    result = evaluate_grid(
        SqqnnClassifier(),
        {"degree": [1, 2], "scale": [True, False]},
        (features, labels),
        StratifiedKFold(3, shuffle=True, random_state=0),
        {"accuracy": "accuracy"},
        "accuracy",
    )
    assert len(result.params) == 4
    assert result.means["accuracy"].shape == (4,)
    assert np.all(result.stds["accuracy"] >= 0.0)
    assert result.best_params in result.params


def test_evaluate_grid_on_a_holdout_split() -> None:
    """a single train and test split gives one score per candidate."""
    features, labels = make_blobs(n_samples=40, centers=2, random_state=0)
    result = evaluate_grid(
        SqqnnClassifier(),
        {"degree": [1]},
        (features, labels),
        holdout_split(30, 10),
        {"accuracy": "accuracy"},
        "accuracy",
    )
    assert result.stds["accuracy"][0] == 0.0
    assert result.means["accuracy"][0] >= 0.9


def test_unknown_primary_metric_is_rejected() -> None:
    """the primary name must be one of the scorers."""
    with pytest.raises(ValueError, match="primary metric"):
        evaluate_grid(
            SqqnnClassifier(),
            {"degree": [1]},
            (np.zeros((4, 1)), np.array([0, 1, 0, 1])),
            2,
            {"accuracy": "accuracy"},
            "f1",
        )


def test_candidate_errors_are_not_swallowed() -> None:
    """a failing candidate raises instead of getting a score."""
    features, labels = make_blobs(n_samples=20, centers=2, random_state=0)
    with pytest.raises(ValueError, match="strategy"):
        evaluate_grid(
            DummyClassifier(strategy="bogus"),
            {},
            (features, labels),
            2,
            {"accuracy": "accuracy"},
            "accuracy",
        )
