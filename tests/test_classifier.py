# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the binary sqqnn classifier and its reduction contract."""

from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.datasets import load_breast_cancer, make_blobs
from sklearn.exceptions import NotFittedError

from conftest import GoldenLoader, estimator_checks
from numerics import assert_legacy_agreement, conditioning
from sqqnn._typing import FloatArray, LabelArray
from sqqnn.neuron import SqqnnClassifier


def blobs() -> tuple[FloatArray, LabelArray]:
    """two well separated blobs with labels zero and one."""
    features, labels = make_blobs(
        n_samples=60, centers=[(-2, -2), (2, 2)], cluster_std=0.6, random_state=0
    )
    return features, labels


def wbcd_signed() -> tuple[FloatArray, FloatArray]:
    """the breast cancer data with the legacy labels minus one and plus one."""
    features, labels = load_breast_cancer(return_X_y=True)
    return features, np.where(labels == 0, -1.0, 1.0)


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("l2_penalty", [0.0, 1e-3])
@pytest.mark.parametrize("scale", [False, True])
def test_matches_legacy_binary_pipeline(
    golden: GoldenLoader, degree: int, l2_penalty: float, scale: bool
) -> None:
    """the tanh of the raw score equals the legacy pipeline decision values.

    the tolerance follows from the condition number of the design matrix, see
    the numerics helper. unscaled designs of degree two and three are so ill
    conditioned that no blas build reproduces another one bit for bit, so the
    check also compares the residual norm and the predicted labels, which do
    not depend on the platform.
    """
    features, labels = wbcd_signed()
    model = SqqnnClassifier(degree=degree, l2_penalty=l2_penalty, scale=scale)
    model.fit(features, labels)
    key = f"wbcd_d{degree}_l{int(l2_penalty > 0)}_s{int(scale)}"
    design = model.pipeline_[:-1].transform(features)
    assert_legacy_agreement(
        model.expectation(features),
        golden("classification")[key],
        labels,
        model.predict(features),
        conditioning(design, l2_penalty),
    )


def test_score_contract_relations() -> None:
    """expectation, probabilities and labels all derive from the raw score."""
    features, labels = blobs()
    model = SqqnnClassifier(degree=2).fit(features, labels)
    scores = model.decision_function(features)
    expectation = model.expectation(features)
    probabilities = model.predict_proba(features)
    assert scores.shape == (60,)
    assert_allclose(expectation, np.tanh(scores))
    assert_allclose(probabilities[:, 1], (1.0 + expectation) / 2.0, atol=1e-12)
    assert_allclose(2.0 * probabilities[:, 1] - 1.0, expectation, atol=1e-12)
    assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
    assert_array_equal(
        model.predict(features), model.classes_[(scores > 0).astype(int)]
    )


def test_positive_class_is_the_second_sorted_label() -> None:
    """the larger label gets positive scores, the smaller one negative scores."""
    features, labels = blobs()
    model = SqqnnClassifier().fit(features, labels)
    assert_array_equal(model.classes_, [0, 1])
    scores = model.decision_function(features)
    assert np.all(scores[labels == 1] > 0)
    assert np.all(scores[labels == 0] < 0)


def test_raw_score_does_not_saturate() -> None:
    """raw scores stay distinct where the tanh output rounds to one."""
    features = np.linspace(0.0, 1.0, 9).reshape(-1, 1) * 400.0
    labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
    model = SqqnnClassifier(scale=False).fit(features, labels)
    scores = model.decision_function(features)
    assert np.unique(model.expectation(features)).size < np.unique(scores).size


def test_probability_is_accurate_for_large_scores() -> None:
    """the complement probability stays positive when tanh would give exactly one."""
    features = np.linspace(0.0, 1.0, 9).reshape(-1, 1) * 400.0
    labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
    probabilities = (
        SqqnnClassifier(scale=False).fit(features, labels).predict_proba(features)
    )
    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)
    assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize("pair", [("no", "yes"), (-1, 1), (3, 7), (False, True)])
def test_label_types_round_trip(pair: tuple[object, object]) -> None:
    """string, signed, arbitrary integer and boolean labels are returned as given."""
    features, labels = blobs()
    names = np.array(pair, dtype=object if isinstance(pair[0], str) else None)
    target = names[labels]
    model = SqqnnClassifier().fit(features, target)
    assert_array_equal(model.predict(features), target)


@settings(deadline=None, max_examples=30)
@given(flip=st.booleans())
def test_property_swapping_labels_swaps_the_decision(flip: bool) -> None:
    """exchanging which class has the larger label negates the raw score."""
    features, labels = blobs()
    target = 1 - labels if flip else labels
    base = SqqnnClassifier(degree=2).fit(features, labels).decision_function(features)
    other = SqqnnClassifier(degree=2).fit(features, target).decision_function(features)
    expected = -base if flip else base
    assert_allclose(other, expected, atol=1e-8)


def test_three_classes_point_to_the_reductions() -> None:
    """more than two classes raise an error that names the reductions."""
    features = np.arange(12.0).reshape(6, 2)
    with pytest.raises(ValueError, match=r"Only binary.*sqqnn\.multiclass"):
        SqqnnClassifier().fit(features, np.array([0, 1, 2, 0, 1, 2]))


def test_single_class_is_rejected() -> None:
    """a single class raises a value error."""
    with pytest.raises(ValueError, match="1 class"):
        SqqnnClassifier().fit(np.ones((3, 2)), np.array([4, 4, 4]))


def test_continuous_targets_are_rejected() -> None:
    """regression targets are not valid class labels."""
    with pytest.raises(ValueError, match="Unknown label type"):
        SqqnnClassifier().fit(np.ones((3, 1)), np.array([0.1, 0.5, 0.9]))


def test_methods_need_a_fit_and_the_fitted_width() -> None:
    """every prediction method raises before fit and on a wrong column count."""
    model = SqqnnClassifier()
    features = np.ones((2, 2))
    for method in (
        model.decision_function,
        model.expectation,
        model.predict_proba,
        model.predict,
    ):
        with pytest.raises(NotFittedError):
            method(features)
    with pytest.raises(NotFittedError):
        _ = model.coef_
    fitted, labels = blobs()
    model.fit(fitted, labels)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.ones((2, 3)))


def test_invalid_parameters_are_rejected_at_fit() -> None:
    """invalid parameters raise on fit, never at construction."""
    features, labels = blobs()
    with pytest.raises(ValueError, match="at least 1"):
        SqqnnClassifier(degree=0).fit(features, labels)
    with pytest.raises(ValueError, match="unknown basis"):
        SqqnnClassifier(basis="legendre").fit(features, labels)
    with pytest.raises(ValueError, match="l2_penalty"):
        SqqnnClassifier(l2_penalty=-1.0).fit(features, labels)


def test_coef_has_one_weight_per_design_column() -> None:
    """the weight vector length is the width of the basis expansion."""
    features, labels = blobs()
    model = SqqnnClassifier(degree=3, basis="fourier").fit(features, labels)
    assert model.coef_.shape == (1 + 2 * 2 * 3,)


@estimator_checks(
    [
        SqqnnClassifier(),
        SqqnnClassifier(degree=2, basis="chebyshev", scale=False),
        SqqnnClassifier(degree=2, basis="fourier", l2_penalty=1e-3),
    ]
)
def test_sklearn_api_contract(
    estimator: SqqnnClassifier, check: Callable[[SqqnnClassifier], None]
) -> None:
    """the classifier passes the full scikit-learn estimator checks."""
    check(estimator)
