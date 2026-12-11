# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the one-versus-rest reduction, including the legacy comparison."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.datasets import load_digits, load_iris, make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from conftest import GoldenLoader
from sqqnn._typing import FloatArray, LabelArray
from sqqnn.multiclass import OneVsRest, one_vs_rest
from sqqnn.neuron import SqqnnClassifier

ILL_CONDITIONED = frozenset({("digits", 2, 0, 1), ("digits", 3, 0, 1)})
TIE_MARGIN = 1e-6
TIE_MARGIN_LOOSE = 0.1


def legacy_data(name: str) -> tuple[FloatArray, LabelArray]:
    """the datasets used when the golden fixtures were recorded."""
    if name == "iris":
        iris_features, iris_labels = load_iris(return_X_y=True)
        return np.asarray(iris_features), np.asarray(iris_labels)
    features, labels = load_digits(return_X_y=True)
    return np.asarray(features[:400]), np.asarray(labels[:400])


@pytest.mark.parametrize("name", ["iris", "digits"])
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("l2_flag", [0, 1])
@pytest.mark.parametrize("scale_flag", [0, 1])
def test_matches_legacy_multiclass_pipeline(
    golden: GoldenLoader, name: str, degree: int, l2_flag: int, scale_flag: int
) -> None:
    """the tanh of the per class raw scores equals the legacy class outputs.

    two scaled digits fits without a penalty have rank deficient design
    matrices, where the pseudo inverse cuts off tiny singular values and the
    one rounding difference of the scaler moves weights of the cut columns, so
    their tolerance is looser. all other cases agree to 1e-6.
    """
    features, labels = legacy_data(name)
    model = one_vs_rest(
        SqqnnClassifier(
            degree=degree, l2_penalty=1e-3 * l2_flag, scale=bool(scale_flag)
        )
    ).fit(features, labels)
    expected = golden("classification")[f"{name}_d{degree}_l{l2_flag}_s{scale_flag}"]
    actual = np.tanh(model.decision_function(features))
    loose = (name, degree, l2_flag, scale_flag) in ILL_CONDITIONED
    tolerance = 0.1 if loose else 1e-6
    assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
    sorted_values = np.sort(expected, axis=1)
    margin = sorted_values[:, -1] - sorted_values[:, -2]
    required = TIE_MARGIN_LOOSE if loose else TIE_MARGIN
    unique_max = margin > required
    assert_array_equal(
        model.predict(features)[unique_max], np.argmax(expected, axis=1)[unique_max]
    )


def test_predict_is_argmax_of_raw_scores() -> None:
    """labels follow the largest raw score, not the saturating tanh output."""
    features, labels = legacy_data("iris")
    model = one_vs_rest(SqqnnClassifier(degree=2)).fit(features, labels)
    scores = model.decision_function(features)
    assert_array_equal(
        model.predict(features), model.classes_[np.argmax(scores, axis=1)]
    )


def test_factory_default_and_types() -> None:
    """the default learner is the sqqnn classifier in a scikit-learn meta-estimator."""
    model = one_vs_rest()
    assert isinstance(model, OneVsRestClassifier)
    assert isinstance(model, OneVsRest)
    assert isinstance(model.estimator, SqqnnClassifier)


def test_estimator_is_cloned_not_fitted_in_place() -> None:
    """the given learner stays unfitted and each class gets its own copy."""
    features, labels = legacy_data("iris")
    learner = SqqnnClassifier()
    model = one_vs_rest(learner).fit(features, labels)
    assert not hasattr(learner, "classes_")
    assert len(model.estimators_) == 3
    assert len({id(each) for each in model.estimators_}) == 3


def test_meta_estimator_can_be_cloned() -> None:
    """the reduction follows the scikit-learn parameter protocol."""
    model = one_vs_rest(SqqnnClassifier(degree=3))
    copy = clone(model)
    assert copy.get_params()["estimator__degree"] == 3


def test_string_labels_round_trip() -> None:
    """predictions come back in the original label type."""
    features, labels = make_blobs(
        n_samples=90, centers=3, cluster_std=0.5, random_state=2
    )
    names = np.array(["red", "green", "blue"])[labels]
    model = one_vs_rest().fit(features, names)
    assert set(model.classes_) == {"red", "green", "blue"}
    predictions = model.predict(features)
    assert set(predictions) <= {"red", "green", "blue"}
    assert (predictions == names).mean() > 0.9


def test_binary_problem_is_accepted() -> None:
    """two classes reduce to a single binary model and still predict."""
    features, labels = make_blobs(n_samples=40, centers=2, random_state=3)
    model = one_vs_rest().fit(features, labels)
    assert model.predict_proba(features).shape == (40, 2)
    assert (model.predict(features) == labels).mean() > 0.95


def test_works_with_other_binary_learners() -> None:
    """any classifier with probabilities can be reduced, such as logistic regression."""
    features, labels = legacy_data("iris")
    model = one_vs_rest(LogisticRegression(max_iter=500)).fit(features, labels)
    assert (model.predict(features) == labels).mean() > 0.9


def test_probabilities_are_normalised() -> None:
    """the reduction normalises the per class probabilities to sum to one."""
    features, labels = legacy_data("iris")
    probabilities = one_vs_rest().fit(features, labels).predict_proba(features)
    assert_allclose(probabilities.sum(axis=1), 1.0)


def test_single_class_is_rejected_before_fitting() -> None:
    """one class raises a clear value error instead of a constant predictor."""
    with pytest.raises(ValueError, match="at least 2 classes"):
        one_vs_rest().fit(np.ones((4, 2)), np.array([1, 1, 1, 1]))


def test_invalid_estimator_is_rejected() -> None:
    """a learner that is not a classifier raises a type error."""
    with pytest.raises(TypeError, match="scikit-learn classifier"):
        one_vs_rest(object())


@settings(deadline=None, max_examples=15)
@given(order=st.permutations(["ant", "bee", "cat"]))
def test_property_renaming_classes_renames_predictions(order: list[str]) -> None:
    """a one to one renaming of the labels renames the predictions the same way."""
    features, labels = make_blobs(
        n_samples=60, centers=3, cluster_std=0.4, random_state=4
    )
    mapping = dict(zip(["ant", "bee", "cat"], order, strict=True))
    base = np.array(["ant", "bee", "cat"])[labels]
    renamed = np.array([mapping[value] for value in base])
    expected = np.array(
        [
            mapping[value]
            for value in one_vs_rest().fit(features, base).predict(features)
        ]
    )
    assert_array_equal(one_vs_rest().fit(features, renamed).predict(features), expected)
