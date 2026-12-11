# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the behavior that every pairwise reduction shares."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from pairwise_support import REDUCTIONS, blobs, iris
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.svm import LinearSVC

from sqqnn.multiclass._pairwise import PairwiseClassifier
from sqqnn.neuron import SqqnnClassifier


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_learner_is_cloned_and_left_unfitted(
    reduction: type[PairwiseClassifier],
) -> None:
    """the given learner stays unfitted and every pair gets its own copy."""
    features, labels = blobs(4)
    learner = SqqnnClassifier()
    model = reduction(learner).fit(features, labels)
    assert not hasattr(learner, "classes_")
    assert len(model.estimators_) == 6
    assert len({id(each) for each in model.estimators_}) == 6


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_default_learner_is_the_sqqnn_classifier(
    reduction: type[PairwiseClassifier],
) -> None:
    """no learner means the sqqnn classifier with default settings."""
    features, labels = blobs(3)
    model = reduction().fit(features, labels)
    assert all(isinstance(each, SqqnnClassifier) for each in model.estimators_)


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_meta_estimator_follows_the_parameter_protocol(
    reduction: type[PairwiseClassifier],
) -> None:
    """parameters are stored verbatim, so the reduction can be cloned."""
    model = reduction(SqqnnClassifier(degree=3))
    assert clone(model).get_params()["estimator__degree"] == 3
    assert model.get_params()["estimator"].degree == 3


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_single_class_is_rejected_before_fitting(
    reduction: type[PairwiseClassifier],
) -> None:
    """one class raises a clear value error."""
    with pytest.raises(ValueError, match="at least 2 classes"):
        reduction().fit(np.ones((4, 2)), np.array([1, 1, 1, 1]))


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_non_classifier_is_rejected(reduction: type[PairwiseClassifier]) -> None:
    """an object that is not a classifier raises a type error."""
    features, labels = blobs(3)
    with pytest.raises(TypeError, match="scikit-learn classifier"):
        reduction(object()).fit(features, labels)


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_learner_without_probabilities_is_rejected(
    reduction: type[PairwiseClassifier],
) -> None:
    """a learner with only a decision function cannot feed a pairwise decoder."""
    features, labels = blobs(3)
    with pytest.raises(TypeError, match="needs predict_proba"):
        reduction(LinearSVC()).fit(features, labels)


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_prediction_before_fit_is_rejected(reduction: type[PairwiseClassifier]) -> None:
    """predicting without fitting raises the scikit-learn error."""
    with pytest.raises(NotFittedError):
        reduction().predict(np.zeros((2, 2)))


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_wrong_feature_count_is_rejected(reduction: type[PairwiseClassifier]) -> None:
    """predicting with another number of features raises a value error."""
    features, labels = blobs(3)
    model = reduction().fit(features, labels)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((2, 5)))


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_label_dtypes_round_trip(reduction: type[PairwiseClassifier]) -> None:
    """string labels come back as the same strings, in sorted class order."""
    features, labels = blobs(3, seed=2)
    names = np.array(["red", "green", "blue"])[labels]
    model = reduction().fit(features, names)
    assert list(model.classes_) == ["blue", "green", "red"]
    predictions = model.predict(features)
    assert set(predictions) <= {"red", "green", "blue"}
    assert (predictions == names).mean() > 0.9


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_fit_is_deterministic(reduction: type[PairwiseClassifier]) -> None:
    """two fits on the same data predict the same labels."""
    features, labels = iris()
    first = reduction().fit(features, labels).predict(features)
    second = reduction().fit(features, labels).predict(features)
    assert_array_equal(first, second)
