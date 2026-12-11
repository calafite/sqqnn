# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the shared reduction helpers."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

from sqqnn.multiclass._validation import (
    PROBABILITY_FLOOR,
    check_binary_learner,
    check_labels,
    clip_probabilities,
    default_estimator,
    positive_probability,
    raw_score,
)
from sqqnn.neuron import SqqnnClassifier


def test_default_estimator_is_the_sqqnn_classifier() -> None:
    """a missing learner means the classifier with default settings."""
    learner = default_estimator(None)
    assert isinstance(learner, SqqnnClassifier)
    assert learner.get_params() == SqqnnClassifier().get_params()


def test_given_estimator_is_returned_unchanged() -> None:
    """a given learner is passed through without a copy."""
    learner = LogisticRegression()
    assert default_estimator(learner) is learner


@pytest.mark.parametrize("bad", [object(), "svm", 3])
def test_non_estimators_are_rejected(bad: object) -> None:
    """objects that are not scikit-learn estimators raise a type error."""
    with pytest.raises(TypeError, match="scikit-learn classifier"):
        check_binary_learner(bad)


def test_estimator_without_confidence_is_rejected() -> None:
    """a learner with neither probabilities nor scores raises a type error."""
    with pytest.raises(TypeError, match="predict_proba or decision_function"):
        check_binary_learner(KMeans())


def test_check_labels_encodes_any_dtype() -> None:
    """labels of any sortable dtype map onto indices of the sorted classes."""
    classes, indices = check_labels(np.array(["b", "a", "c", "a"]))
    assert_array_equal(classes, ["a", "b", "c"])
    assert_array_equal(indices, [1, 0, 2, 0])
    assert indices.dtype == np.intp
    assert_array_equal(classes[indices], ["b", "a", "c", "a"])


def test_check_labels_accepts_a_column_vector_and_lists() -> None:
    """a single column and a plain list are treated as one dimensional labels."""
    _, from_list = check_labels([2, 1, 2])
    assert_array_equal(from_list, [1, 0, 1])


def test_check_labels_rejects_single_class_and_matrices() -> None:
    """one class and several label columns both raise a value error."""
    with pytest.raises(ValueError, match="at least 2 classes"):
        check_labels(np.array([5, 5, 5]))
    with pytest.raises(ValueError, match="1d array"):
        check_labels(np.zeros((3, 2)))


def test_clip_probabilities_bounds() -> None:
    """values are kept inside the open unit interval."""
    clipped = clip_probabilities(np.array([-1.0, 0.0, 0.5, 1.0, 2.0]))
    assert_allclose(
        clipped,
        [
            PROBABILITY_FLOOR,
            PROBABILITY_FLOOR,
            0.5,
            1 - PROBABILITY_FLOOR,
            1 - PROBABILITY_FLOOR,
        ],
    )
    assert np.all(np.log(clipped) < 0.0)
    assert np.all(np.isfinite(np.log(1.0 - clipped)))


def test_scores_and_probabilities_follow_the_contract() -> None:
    """the sqqnn learner gives raw scores and the matching probabilities."""
    features, labels = make_blobs(n_samples=40, centers=2, random_state=1)
    model = SqqnnClassifier().fit(features, labels)
    scores = raw_score(model, features)
    probability = positive_probability(model, features)
    assert_allclose(scores, model.decision_function(features))
    assert_allclose(2.0 * probability - 1.0, model.expectation(features), atol=1e-12)


def test_scores_fall_back_to_probabilities() -> None:
    """a learner without a decision function falls back to the class probability."""
    features, labels = make_blobs(n_samples=40, centers=2, random_state=1)
    model = GaussianNB().fit(features, labels)
    assert not hasattr(model, "decision_function")
    assert_allclose(raw_score(model, features), model.predict_proba(features)[:, 1])
