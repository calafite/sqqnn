# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the simplex coding reduction and its geometry."""

from collections.abc import Callable
from typing import Self

import numpy as np
import pytest
from blob_data import blobs, triangle_blobs
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.datasets import load_digits, load_iris
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from conftest import estimator_checks
from sqqnn._typing import FloatArray
from sqqnn.multiclass import one_vs_rest
from sqqnn.multiclass.simplex import SimplexCode, simplex_regressor, simplex_vertices
from sqqnn.neuron import SqqnnClassifier


class ConstantRegressor(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """regressor that predicts a fixed number of zero columns.

    it is used to probe how the reduction handles ties and bad output widths.
    """

    def __init__(self, width: int = 1) -> None:
        self.width = width

    def fit(self, X: FloatArray, y: FloatArray) -> Self:
        """remember the number of features and do nothing else."""
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X: FloatArray) -> FloatArray:
        """predict zeros with the configured width."""
        return np.zeros((len(X), self.width))


class RecordingRegressor(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """regressor that keeps the targets it was fitted on and predicts them back."""

    def fit(self, X: FloatArray, y: FloatArray) -> Self:
        """store the targets."""
        self.targets_ = np.asarray(y)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X: FloatArray) -> FloatArray:
        """predict zeros with the width of the stored targets."""
        return np.zeros((len(X), self.targets_.shape[1]))


@pytest.mark.parametrize("n_classes", [2, 3, 4, 7, 10, 30])
def test_vertices_have_exact_geometry(n_classes: int) -> None:
    """vertices have unit length, equal angles and a centroid at the origin."""
    vertices = simplex_vertices(n_classes)
    assert vertices.shape == (n_classes, n_classes - 1)
    gram = vertices @ vertices.T
    expected = np.full((n_classes, n_classes), -1.0 / (n_classes - 1))
    np.fill_diagonal(expected, 1.0)
    assert_allclose(gram, expected, atol=1e-12)
    assert_allclose(vertices.sum(axis=0), 0.0, atol=1e-12)


@settings(deadline=None, max_examples=60)
@given(n_classes=st.integers(min_value=2, max_value=30))
def test_property_simplex_geometry(n_classes: int) -> None:
    """for any class count the vertices are a centred regular simplex in range."""
    vertices = simplex_vertices(n_classes)
    norms = np.linalg.norm(vertices, axis=1)
    gram = vertices @ vertices.T
    off_diagonal = gram[~np.eye(n_classes, dtype=bool)]
    assert_allclose(norms, 1.0, atol=1e-12)
    assert_allclose(off_diagonal, -1.0 / (n_classes - 1), atol=1e-12)
    assert_allclose(vertices.mean(axis=0), 0.0, atol=1e-12)
    assert np.abs(vertices).max() <= 1.0


@pytest.mark.parametrize("n_classes", [-3, 0, 1])
def test_vertices_need_two_classes(n_classes: int) -> None:
    """fewer than two classes have no simplex and raise a value error."""
    with pytest.raises(ValueError, match="at least 2 classes"):
        simplex_vertices(n_classes)


def test_two_classes_give_opposite_points() -> None:
    """the simplex of two classes is the pair of points minus one and one."""
    assert_allclose(np.sort(simplex_vertices(2), axis=0), [[-1.0], [1.0]])


def test_default_regressor_is_the_closed_form_pipeline() -> None:
    """the default regressor scales, expands and ends in the closed form neuron."""
    pipeline = simplex_regressor(degree=2, basis="chebyshev", scale=False)
    assert isinstance(pipeline, Pipeline)
    assert [name for name, _ in pipeline.steps] == ["basis", "neuron"]
    assert pipeline.named_steps["basis"].degree == 2
    assert [name for name, _ in simplex_regressor().steps] == [
        "scale",
        "basis",
        "neuron",
    ]


def test_separable_blobs_are_classified_perfectly() -> None:
    """well separated classes are recovered exactly."""
    features, labels = triangle_blobs()
    model = SimplexCode().fit(features, labels)
    assert_array_equal(model.predict(features), labels)


def test_two_classes_match_the_binary_classifier() -> None:
    """with two classes the reduction predicts what the binary classifier does."""
    features, labels = blobs(n_classes=2, seed=5)
    reduced = SimplexCode().fit(features, labels).predict(features)
    binary = SqqnnClassifier().fit(features, labels).predict(features)
    assert_array_equal(reduced, binary)


def test_decision_function_shapes_and_sign() -> None:
    """two classes give one score that is positive for the second class."""
    features, labels = blobs(n_classes=2, seed=6)
    model = SimplexCode().fit(features, labels)
    scores = model.decision_function(features)
    assert scores.shape == (len(features),)
    assert_array_equal(model.predict(features), model.classes_[(scores > 0) * 1])
    multi_features, multi_labels = blobs(n_classes=5)
    multi = SimplexCode().fit(multi_features, multi_labels)
    assert multi.decision_function(multi_features).shape == (len(multi_labels), 5)


def test_predict_is_the_largest_vertex_score() -> None:
    """labels follow the arg max of the inner products with the vertices."""
    features, labels = blobs(n_classes=4, seed=2)
    model = SimplexCode().fit(features, labels)
    winners = np.argmax(model.decision_function(features), axis=1)
    assert_array_equal(model.predict(features), model.classes_[winners])


def test_fitted_attributes() -> None:
    """the fit stores classes, vertices and a fitted copy of the regressor."""
    features, labels = blobs(n_classes=3)
    template = simplex_regressor()
    model = SimplexCode(template).fit(features, labels)
    assert_array_equal(model.classes_, [0, 1, 2])
    assert_allclose(model.vertices_, simplex_vertices(3))
    assert model.regressor_ is not template
    assert not hasattr(template.named_steps["neuron"], "coef_")
    assert model.n_features_in_ == 2


def test_targets_are_shrunk_by_the_margin() -> None:
    """the regressor is trained on the vertices of the classes scaled by the margin."""
    features, labels = blobs(n_classes=3)
    model = SimplexCode(RecordingRegressor(), margin=0.25).fit(features, labels)
    expected = 0.25 * simplex_vertices(3)[labels]
    assert_allclose(model.regressor_.targets_, expected, atol=1e-15)


def test_margin_one_is_accepted_but_worse_than_a_shrunk_margin() -> None:
    """targets on the border fit, but the inverse tanh there hurts the result.

    this is why the default margin is below one.
    """
    features, labels = triangle_blobs()
    border = SimplexCode(margin=1.0).fit(features, labels)
    shrunk = SimplexCode().fit(features, labels)
    assert set(border.predict(features)) <= set(labels)
    assert shrunk.score(features, labels) > border.score(features, labels)


@pytest.mark.parametrize("margin", [0.0, -0.5, 1.5, float("nan")])
def test_invalid_margin_is_rejected(margin: float) -> None:
    """a margin outside the half open unit interval raises a value error."""
    features, labels = blobs()
    with pytest.raises(ValueError, match="margin"):
        SimplexCode(margin=margin).fit(features, labels)


@pytest.mark.parametrize(
    "regressor", [Ridge(), KNeighborsRegressor(n_neighbors=3)], ids=["ridge", "knn"]
)
def test_works_with_other_multi_output_regressors(regressor: BaseEstimator) -> None:
    """any scikit-learn regressor with several outputs can be used."""
    features, labels = load_iris(return_X_y=True)
    model = SimplexCode(regressor).fit(features, labels)
    assert (model.predict(features) == labels).mean() > 0.8


def test_non_regressor_object_is_rejected() -> None:
    """an object that is not a regressor raises a type error."""
    features, labels = blobs()
    with pytest.raises(TypeError, match="scikit-learn regressor"):
        SimplexCode(object()).fit(features, labels)


def test_wrong_output_width_is_reported() -> None:
    """a regressor with the wrong number of outputs raises a value error."""
    features, labels = blobs(n_classes=4)
    model = SimplexCode(ConstantRegressor(width=2)).fit(features, labels)
    with pytest.raises(ValueError, match="predicts 2 outputs, expected 3"):
        model.predict(features)


def test_ties_go_to_the_lowest_class_index() -> None:
    """when every score is equal the first class wins."""
    features, labels = blobs(n_classes=3)
    model = SimplexCode(ConstantRegressor(width=2)).fit(features, labels)
    assert_array_equal(model.predict(features), np.zeros(len(features), dtype=int))


def test_string_labels_round_trip() -> None:
    """predictions come back in the original label type."""
    features, labels = blobs(n_classes=3)
    names = np.array(["red", "green", "blue"])[labels]
    model = SimplexCode().fit(features, names)
    assert set(model.classes_) == {"red", "green", "blue"}
    assert model.classes_.dtype == names.dtype
    assert_array_equal(model.predict(features), names)


def test_single_class_is_rejected() -> None:
    """one class raises a clear value error before any fitting."""
    with pytest.raises(ValueError, match="at least 2 classes"):
        SimplexCode().fit(np.ones((4, 2)), np.array([1, 1, 1, 1]))


def test_unfitted_model_raises() -> None:
    """predicting before fit raises the scikit-learn not fitted error."""
    with pytest.raises(NotFittedError):
        SimplexCode().predict(np.zeros((2, 2)))


def test_feature_count_mismatch_is_rejected() -> None:
    """samples with another number of features raise a value error."""
    features, labels = blobs()
    model = SimplexCode().fit(features, labels)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((3, 5)))


def test_meta_estimator_can_be_cloned() -> None:
    """the reduction follows the scikit-learn parameter protocol."""
    model = SimplexCode(Ridge(alpha=2.0), margin=0.3)
    copy = clone(model)
    assert copy.get_params()["regressor__alpha"] == 2.0
    assert copy.margin == 0.3


def test_iris_and_digits_beat_chance_clearly() -> None:
    """the cheap reduction is on par with one-versus-rest on real data."""
    digits, digit_labels = load_digits(return_X_y=True)
    simplex = cross_val_score(SimplexCode(), digits, digit_labels, cv=3).mean()
    rest = cross_val_score(one_vs_rest(), digits, digit_labels, cv=3).mean()
    assert simplex > 0.9
    assert abs(simplex - rest) < 0.05


def test_degree_two_lifts_iris_accuracy() -> None:
    """a richer basis for the default regressor removes the linear limit."""
    features, labels = load_iris(return_X_y=True)
    linear = SimplexCode().fit(features, labels).score(features, labels)
    quadratic = SimplexCode(simplex_regressor(degree=2)).fit(features, labels)
    assert quadratic.score(features, labels) > linear
    assert quadratic.score(features, labels) > 0.95


def test_classifier_given_as_regressor_fails_loudly() -> None:
    """a classifier cannot fit the continuous vertex targets and must say so."""
    features, labels = blobs()
    with pytest.raises(ValueError, match="1d array"):
        SimplexCode(LogisticRegression()).fit(features, labels)


@settings(deadline=None, max_examples=15)
@given(order=st.permutations(["ant", "bee", "cat", "dog"]))
def test_property_renaming_classes_renames_predictions(order: list[str]) -> None:
    """a renaming of the labels renames the predictions of a linear regressor.

    a regular simplex is symmetric, so permuting the classes only rotates the
    targets, and linear least squares is unchanged by a rotation. the tanh
    neuron is not, because it acts on each output separately.
    """
    features, labels = blobs(n_classes=4, seed=3)
    names = ["ant", "bee", "cat", "dog"]
    mapping = dict(zip(names, order, strict=True))
    base = np.array(names)[labels]
    renamed = np.array([mapping[value] for value in base])
    expected = np.array(
        [
            mapping[value]
            for value in SimplexCode(Ridge()).fit(features, base).predict(features)
        ]
    )
    assert_array_equal(
        SimplexCode(Ridge()).fit(features, renamed).predict(features), expected
    )


@estimator_checks(
    [
        SimplexCode(),
        SimplexCode(simplex_regressor(degree=2, basis="fourier"), margin=0.8),
        SimplexCode(Ridge()),
    ]
)
def test_sklearn_api_contract(
    estimator: SimplexCode, check: Callable[[SimplexCode], None]
) -> None:
    """the reduction passes the full scikit-learn estimator checks."""
    check(estimator)
