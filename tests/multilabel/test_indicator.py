# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the shared multilabel checks and the constant predictor."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sqqnn.multilabel._constant import ConstantClassifier, ConstantFallback
from sqqnn.multilabel._validation import (
    check_count,
    check_indicator,
    multilabel_tags,
    resolve_learner,
)
from sqqnn.neuron import SqqnnClassifier


@pytest.mark.parametrize(
    "dtype", [np.int8, np.int64, np.uint8, np.float32, np.float64, np.bool_]
)
def test_indicator_accepts_numeric_and_boolean_matrices(dtype: type) -> None:
    """every numeric or boolean matrix of zeros and ones becomes int64."""
    source: np.ndarray = np.array([[0, 1], [1, 1], [0, 0]]).astype(dtype)
    result = check_indicator(source)
    assert result.dtype == np.int64
    assert_array_equal(result, [[0, 1], [1, 1], [0, 0]])


def test_indicator_returns_a_new_array() -> None:
    """the result never shares memory with the input."""
    source = np.array([[0, 1], [1, 0]], dtype=np.int64)
    result = check_indicator(source)
    result[0, 0] = 1
    assert source[0, 0] == 0


def test_indicator_accepts_lists_and_sparse_matrices() -> None:
    """nested lists and scipy sparse matrices are converted to dense."""
    expected = [[0, 1], [1, 0]]
    assert_array_equal(check_indicator(expected), expected)
    assert_array_equal(check_indicator(csr_matrix(np.array(expected))), expected)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (np.array([0, 1, 1]), "got an array with 1 dimensions"),
        (np.zeros((2, 2, 2)), "got an array with 3 dimensions"),
        (np.zeros((0, 3)), "must not be empty"),
        (np.zeros((3, 0)), "must not be empty"),
        (np.array([["a", "b"], ["b", "a"]]), "numeric or boolean"),
        (np.array([[0, 2], [1, 0]]), "only the values 0 and 1"),
        (np.array([[0, -1], [1, 0]]), "only the values 0 and 1"),
        (np.array([[0.0, 0.5], [1.0, 0.0]]), "only the values 0 and 1"),
        (np.array([[0.0, np.nan], [1.0, 0.0]]), "only the values 0 and 1"),
        (np.array([[0.0, np.inf], [1.0, 0.0]]), "only the values 0 and 1"),
    ],
)
def test_indicator_rejects_anything_else_with_a_clear_message(
    bad: np.ndarray, message: str
) -> None:
    """invalid matrices raise a value error that says what is wrong."""
    with pytest.raises(ValueError, match=message):
        check_indicator(bad)


def test_count_accepts_integers_and_rejects_the_rest() -> None:
    """counts must be integers at or above the minimum."""
    assert check_count(3, "n_chains", 1) == 3
    assert check_count(np.int64(2), "n_chains", 1) == 2
    with pytest.raises(ValueError, match="n_chains must be at least 1, got 0"):
        check_count(0, "n_chains", 1)
    for bad in (2.0, "2", None, True):
        with pytest.raises(TypeError, match="n_chains must be an integer"):
            check_count(bad, "n_chains", 1)


def test_learner_defaults_to_sqqnn_and_requires_probabilities() -> None:
    """none gives the sqqnn classifier, and a learner needs predict_proba."""
    assert isinstance(resolve_learner(None), SqqnnClassifier)
    logistic = LogisticRegression()
    assert resolve_learner(logistic) is logistic
    with pytest.raises(TypeError, match="needs predict_proba"):
        resolve_learner(LinearSVC())
    with pytest.raises(TypeError, match="must be a scikit-learn classifier"):
        resolve_learner(object())


def test_multilabel_tags_mark_multi_output_targets() -> None:
    """the tags describe several binary targets and no multiclass target."""
    tags = multilabel_tags(SqqnnClassifier().__sklearn_tags__())
    assert tags.classifier_tags.multi_label is True
    assert tags.classifier_tags.multi_class is False
    assert tags.target_tags.multi_output is True
    assert tags.target_tags.single_output is False


@pytest.mark.parametrize("value", [0, 1])
def test_constant_classifier_repeats_its_value(value: int) -> None:
    """predictions and probabilities repeat the fitted value."""
    features = np.arange(12.0).reshape(6, 2)
    model = ConstantClassifier().fit(features, np.full(6, value))
    assert_array_equal(model.predict(features[:4]), np.full(4, value))
    probabilities = model.predict_proba(features[:4])
    assert probabilities.shape == (4, 2)
    assert_array_equal(probabilities[:, 1], np.full(4, float(value)))
    assert_array_equal(probabilities.sum(axis=1), np.ones(4))
    assert_array_equal(model.classes_, [0, 1])


@pytest.mark.parametrize("labels", [np.array([0, 1, 0]), np.array([2, 2, 2])])
def test_constant_classifier_rejects_other_labels(labels: np.ndarray) -> None:
    """mixed values and values other than zero and one fail."""
    features = np.zeros((len(labels), 2))
    with pytest.raises(ValueError, match="a constant label must hold exactly one"):
        ConstantClassifier().fit(features, labels)


def test_constant_classifier_rejects_no_samples() -> None:
    """an empty training set fails in the input validation."""
    with pytest.raises(ValueError, match="0 sample"):
        ConstantClassifier().fit(np.zeros((0, 2)), np.array([], dtype=int))


def test_constant_classifier_must_be_fitted_and_keeps_the_feature_count() -> None:
    """predicting before fit or with other features raises."""
    with pytest.raises(NotFittedError):
        ConstantClassifier().predict(np.zeros((2, 2)))
    model = ConstantClassifier().fit(np.zeros((3, 2)), np.ones(3))
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((2, 5)))


def test_fallback_uses_a_constant_for_one_value_and_the_learner_otherwise() -> None:
    """a label with one value never reaches the learner, which would fail."""
    rng = np.random.default_rng(0)
    features = rng.normal(size=(30, 2))
    mixed = (features[:, 0] > 0).astype(int)
    learner: BaseEstimator = LogisticRegression()
    wrapped = ConstantFallback(learner)
    assert isinstance(wrapped.fit(features, mixed).model_, LogisticRegression)
    assert isinstance(wrapped.fit(features, np.ones(30)).model_, ConstantClassifier)
    with pytest.raises(ValueError, match="class"):
        LogisticRegression().fit(features, np.ones(30))


def test_fallback_clones_the_learner_and_exposes_both_predictions() -> None:
    """the given learner stays unfitted and probabilities have two columns."""
    rng = np.random.default_rng(1)
    features = rng.normal(size=(30, 2))
    labels = (features[:, 0] > 0).astype(int)
    learner = LogisticRegression()
    model = ConstantFallback(learner).fit(features, labels)
    assert not hasattr(learner, "coef_")
    assert model.predict_proba(features).shape == (30, 2)
    assert_array_equal(model.predict(features), model.model_.predict(features))
    assert_array_equal(model.classes_, [0, 1])
    with pytest.raises(NotFittedError):
        ConstantFallback(learner).predict(features)
