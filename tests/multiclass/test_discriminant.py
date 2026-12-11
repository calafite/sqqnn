# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the flexible discriminant reduction, including the masking case."""

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from blob_data import blobs, collinear_blobs
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.datasets import load_digits, load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB

from conftest import estimator_checks
from sqqnn._typing import FloatArray, LabelArray
from sqqnn.multiclass import one_vs_rest
from sqqnn.multiclass.discriminant import FlexibleDiscriminant, indicator_scores
from sqqnn.neuron import SqqnnClassifier

MIDDLE_CLASS = 1


def middle_recall(model: Any, features: FloatArray, labels: LabelArray) -> float:
    """recall of the middle class of the collinear blobs for a fitted model."""
    predictions = model.predict(features)
    recalls = recall_score(labels, predictions, labels=[MIDDLE_CLASS], average=None)
    return float(recalls[0])


def test_flexible_discriminant_fixes_masking_on_collinear_blobs() -> None:
    """the middle class is found by the discriminant and missed by one-versus-rest.

    three classes on a line: the middle one never has the largest indicator
    score, so one-versus-rest almost never predicts it. the discriminant sees
    the middle class as its own region of score space.
    """
    features, labels = collinear_blobs()
    train, test, train_labels, test_labels = train_test_split(
        features, labels, test_size=0.4, stratify=labels, random_state=0
    )
    rest = one_vs_rest().fit(train, train_labels)
    discriminant = FlexibleDiscriminant().fit(train, train_labels)
    assert middle_recall(rest, test, test_labels) < 0.3
    assert middle_recall(discriminant, test, test_labels) > 0.9
    assert discriminant.score(test, test_labels) > 0.95


def test_iris_is_much_better_than_one_versus_rest() -> None:
    """on iris with a linear model the discriminant beats one-versus-rest clearly."""
    features, labels = load_iris(return_X_y=True)
    discriminant = cross_val_score(FlexibleDiscriminant(), features, labels, cv=5)
    rest = cross_val_score(one_vs_rest(), features, labels, cv=5)
    assert discriminant.mean() > 0.95
    assert discriminant.mean() > rest.mean() + 0.1


def test_digits_are_not_worse_than_one_versus_rest() -> None:
    """with ten classes the discriminant keeps at least the baseline accuracy."""
    features, labels = load_digits(return_X_y=True)
    discriminant = cross_val_score(FlexibleDiscriminant(), features, labels, cv=3)
    rest = cross_val_score(one_vs_rest(), features, labels, cv=3)
    assert discriminant.mean() >= rest.mean()


def test_scores_of_least_squares_indicators_sum_to_a_constant() -> None:
    """this makes the score columns of the closed form model exactly dependent."""
    features, labels = load_iris(return_X_y=True)
    scores = one_vs_rest().fit(features, labels).decision_function(features)
    assert_allclose(scores.sum(axis=1), scores.sum(axis=1)[0], rtol=1e-9)


def test_predictions_equal_a_discriminant_on_all_scores() -> None:
    """the reduction is the library discriminant on the one-versus-rest scores."""
    features, labels = load_iris(return_X_y=True)
    scores = one_vs_rest().fit(features, labels).decision_function(features)
    expected = LinearDiscriminantAnalysis().fit(scores, labels)
    model = FlexibleDiscriminant().fit(features, labels)
    assert_array_equal(model.predict(features), expected.predict(scores))
    assert_allclose(model.predict_proba(features), expected.predict_proba(scores))


def test_fit_emits_no_warning_for_dependent_scores() -> None:
    """exactly dependent score columns are handled without any warning."""
    features, labels = load_iris(return_X_y=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        FlexibleDiscriminant().fit(features, labels)


def test_every_score_column_is_kept() -> None:
    """learners with independent scores keep all their information.

    logistic regression scores are not dependent, and dropping one column
    would lower the fit on the training data, so none is dropped.
    """
    features, labels = load_iris(return_X_y=True)
    model = FlexibleDiscriminant(LogisticRegression(max_iter=1000))
    model.fit(features, labels)
    assert model.discriminant_.n_features_in_ == 3
    assert model.score(features, labels) >= 0.98


def test_indicator_scores_have_one_column_per_binary_model() -> None:
    """three classes give three score columns and two classes give one."""
    features, labels = load_iris(return_X_y=True)
    three = one_vs_rest().fit(features, labels)
    scores = indicator_scores(three, features)
    assert_allclose(scores, three.decision_function(features))
    pair = one_vs_rest().fit(features[:100], labels[:100])
    assert indicator_scores(pair, features[:100]).shape == (100, 1)


def test_indicator_scores_fall_back_to_log_odds() -> None:
    """a learner without a decision function gives the log odds of its probability."""
    features, labels = load_iris(return_X_y=True)
    fitted = one_vs_rest(GaussianNB()).fit(features, labels)
    scores = indicator_scores(fitted, features)
    probability = np.clip(
        fitted.estimators_[1].predict_proba(features)[:, 1], 1e-7, 1.0 - 1e-7
    )
    assert scores.shape == (150, 3)
    assert np.isfinite(scores).all()
    assert_allclose(scores[:, 1], np.log(probability / (1.0 - probability)))


def test_learner_with_probabilities_only_is_supported() -> None:
    """a learner that has no decision function still works as the first stage."""
    features, labels = load_iris(return_X_y=True)
    model = FlexibleDiscriminant(GaussianNB()).fit(features, labels)
    assert not hasattr(GaussianNB(), "decision_function")
    assert model.score(features, labels) > 0.9
    assert_allclose(model.predict_proba(features).sum(axis=1), 1.0)


def test_two_classes_are_supported() -> None:
    """with two classes the discriminant works on the single binary score."""
    features, labels = blobs(n_classes=2, seed=5)
    model = FlexibleDiscriminant().fit(features, labels)
    binary = SqqnnClassifier().fit(features, labels)
    assert model.decision_function(features).shape == (len(features),)
    assert_array_equal(model.predict(features), binary.predict(features))
    assert_allclose(model.predict_proba(features).sum(axis=1), 1.0)


def test_probabilities_and_decision_function_shapes() -> None:
    """posterior probabilities sum to one and scores follow the classes."""
    features, labels = load_iris(return_X_y=True)
    model = FlexibleDiscriminant().fit(features, labels)
    probabilities = model.predict_proba(features)
    assert probabilities.shape == (150, 3)
    assert_allclose(probabilities.sum(axis=1), 1.0)
    scores = model.decision_function(features)
    assert_array_equal(np.argmax(scores, axis=1), model.predict(features))


def test_fitted_attributes() -> None:
    """the fit stores the classes, the score models and the discriminant."""
    features, labels = load_iris(return_X_y=True)
    model = FlexibleDiscriminant().fit(features, labels)
    assert_array_equal(model.classes_, [0, 1, 2])
    assert len(model.scores_model_.estimators_) == 3
    assert model.discriminant_.n_features_in_ == 3
    assert model.n_features_in_ == 4


def test_works_with_logistic_regression() -> None:
    """any classifier with a decision function can produce the scores."""
    features, labels = load_iris(return_X_y=True)
    model = FlexibleDiscriminant(LogisticRegression(max_iter=500))
    assert model.fit(features, labels).score(features, labels) > 0.95


def test_works_with_a_richer_sqqnn_basis() -> None:
    """the default learner can be given a higher degree."""
    features, labels = load_iris(return_X_y=True)
    model = FlexibleDiscriminant(SqqnnClassifier(degree=2))
    assert model.fit(features, labels).score(features, labels) > 0.97


def test_string_labels_round_trip() -> None:
    """predictions come back in the original label type."""
    features, labels = blobs(n_classes=3)
    names = np.array(["red", "green", "blue"])[labels]
    model = FlexibleDiscriminant().fit(features, names)
    assert set(model.classes_) == {"red", "green", "blue"}
    assert model.classes_.dtype == names.dtype
    assert (model.predict(features) == names).mean() > 0.95


def test_single_class_is_rejected() -> None:
    """one class raises a clear value error before any fitting."""
    with pytest.raises(ValueError, match="at least 2 classes"):
        FlexibleDiscriminant().fit(np.ones((4, 2)), np.array([1, 1, 1, 1]))


def test_invalid_learner_is_rejected() -> None:
    """an object that is not a classifier raises a type error."""
    features, labels = blobs()
    with pytest.raises(TypeError, match="scikit-learn classifier"):
        FlexibleDiscriminant(object()).fit(features, labels)


def test_given_learner_is_not_fitted_in_place() -> None:
    """the learner parameter stays unfitted."""
    features, labels = blobs(n_classes=3)
    learner = SqqnnClassifier()
    FlexibleDiscriminant(learner).fit(features, labels)
    assert not hasattr(learner, "classes_")


@pytest.mark.parametrize("method", ["predict", "predict_proba", "decision_function"])
def test_unfitted_model_raises(method: str) -> None:
    """using the model before fit raises the scikit-learn not fitted error."""
    with pytest.raises(NotFittedError):
        getattr(FlexibleDiscriminant(), method)(np.zeros((2, 2)))


def test_meta_estimator_can_be_cloned() -> None:
    """the reduction follows the scikit-learn parameter protocol."""
    copy = clone(FlexibleDiscriminant(SqqnnClassifier(degree=3)))
    assert copy.get_params()["estimator__degree"] == 3


@settings(deadline=None, max_examples=10)
@given(
    n_classes=st.integers(min_value=2, max_value=6),
    seed=st.integers(min_value=0, max_value=100),
)
def test_property_probabilities_sum_to_one(n_classes: int, seed: int) -> None:
    """the posterior probabilities are a distribution on any blob data."""
    features, labels = blobs(n_classes=n_classes, seed=seed)
    model = FlexibleDiscriminant().fit(features, labels)
    probabilities = model.predict_proba(features)
    assert_allclose(probabilities.sum(axis=1), 1.0)
    assert (probabilities >= 0.0).all()


@estimator_checks(
    [
        FlexibleDiscriminant(),
        FlexibleDiscriminant(SqqnnClassifier(degree=2, basis="chebyshev")),
        FlexibleDiscriminant(LogisticRegression()),
    ]
)
def test_sklearn_api_contract(
    estimator: FlexibleDiscriminant, check: Callable[[FlexibleDiscriminant], None]
) -> None:
    """the reduction passes the full scikit-learn estimator checks."""
    check(estimator)
