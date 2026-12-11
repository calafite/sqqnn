# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the hybrid reduction that ranks with one versus rest."""

from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_array_equal
from pairwise_support import (
    CentroidLearner,
    ConstantLearner,
    CountingLogistic,
    blobs,
    digits,
    iris,
    ring,
)
from sklearn.linear_model import LogisticRegression

from conftest import estimator_checks
from sqqnn._typing import FloatArray
from sqqnn.multiclass import one_vs_rest
from sqqnn.multiclass.hybrid import HybridOvaOvo, top_candidates
from sqqnn.multiclass.pairwise import OneVsOne
from sqqnn.neuron import SqqnnClassifier


def test_separable_blobs_are_classified_perfectly() -> None:
    """well separated classes leave no error with a narrow candidate list."""
    features, labels = ring(6)
    model = HybridOvaOvo(top_k=2).fit(features, labels)
    assert (model.predict(features) == labels).all()


@pytest.mark.parametrize("top_k", [4, 5, 9])
def test_all_candidates_equals_one_vs_one_expectation_sum(top_k: int) -> None:
    """when the list covers every class the ranking decides nothing."""
    features, labels = blobs(4, seed=3)
    hybrid = HybridOvaOvo(top_k=top_k).fit(features, labels)
    plain = OneVsOne().fit(features, labels)
    assert hybrid.ranker_ is None
    assert_array_equal(hybrid.predict(features), plain.predict(features))


def test_all_candidates_equals_one_vs_one_on_overlapping_classes() -> None:
    """the equality also holds where the classes overlap and errors occur."""
    features, labels = iris()
    hybrid = HybridOvaOvo(top_k=3).fit(features, labels)
    plain = OneVsOne().fit(features, labels)
    assert_array_equal(hybrid.predict(features), plain.predict(features))


def test_two_classes_never_need_a_ranking() -> None:
    """a binary problem reduces to its single pair model."""
    features, labels = blobs(2)
    model = HybridOvaOvo().fit(features, labels)
    assert model.ranker_ is None
    assert len(model.estimators_) == 1
    assert (model.predict(features) == labels).all()


def test_ranker_is_a_one_vs_rest_model_over_every_class() -> None:
    """the ranking trains one model per class when it is needed."""
    features, labels = blobs(5)
    model = HybridOvaOvo(top_k=2).fit(features, labels)
    assert model.ranker_ is not None
    assert len(model.ranker_.estimators_) == 5
    assert len(model.estimators_) == 10


def test_candidates_hold_the_best_ranked_classes() -> None:
    """each sample passes top_k classes, the ones with the largest raw scores."""
    features, labels = digits()
    model = HybridOvaOvo(top_k=3).fit(features, labels)
    marked = model.candidates(features)
    assert_array_equal(marked.sum(axis=1), np.full(len(features), 3))
    scores = one_vs_rest().fit(features, labels).decision_function(features)
    best = np.argsort(-scores, axis=1)[:, :3]
    for row in range(len(features)):
        assert_array_equal(np.flatnonzero(marked[row]), np.sort(best[row]))


def test_prediction_is_always_one_of_the_candidates() -> None:
    """a class outside the ranked list can never be predicted."""
    features, labels = iris()
    model = HybridOvaOvo(top_k=2).fit(features, labels)
    marked = model.candidates(features)
    predicted = np.searchsorted(model.classes_, model.predict(features))
    assert marked[np.arange(len(features)), predicted].all()


def test_candidates_without_a_ranker_are_every_class() -> None:
    """with a list as long as the class set every class is a candidate."""
    features, labels = blobs(3)
    marked = HybridOvaOvo(top_k=3).fit(features, labels).candidates(features)
    assert marked.all()
    assert marked.shape == (len(features), 3)


def test_only_candidate_pairs_are_evaluated() -> None:
    """a prediction runs k times k minus one over two pair models per sample."""
    n_classes, top_k = 6, 3
    features, labels = blobs(n_classes)
    model = HybridOvaOvo(CountingLogistic(), top_k=top_k).fit(features, labels)
    for each in model.estimators_:
        each.rows_scored_ = 0
    model.predict(features)
    scored = sum(each.rows_scored_ for each in model.estimators_)
    assert scored == len(features) * top_k * (top_k - 1) // 2


def test_candidates_are_ranked_by_the_raw_score_not_the_probability() -> None:
    """the probability of this learner ties everywhere, so only the score ranks."""
    features, labels = blobs(5)
    model = HybridOvaOvo(CentroidLearner(), top_k=2).fit(features, labels)
    means = np.array([features[labels == each].mean(axis=0) for each in range(5)])
    distances = np.linalg.norm(features[:, None, :] - means[None, :, :], axis=2)
    nearest = np.argsort(distances, axis=1)[:, :2]
    marked = model.candidates(features)
    for row in range(len(features)):
        assert_array_equal(np.flatnonzero(marked[row]), np.sort(nearest[row]))


def test_a_class_outside_the_candidates_never_wins_a_tie() -> None:
    """with undecided pairs the lowest candidate wins, not the lowest class."""
    features, labels = blobs(5)
    model = HybridOvaOvo(CentroidLearner(), top_k=2).fit(features, labels)
    lowest = model.candidates(features).argmax(axis=1)
    assert (lowest > 0).any()
    predicted = np.searchsorted(model.classes_, model.predict(features))
    assert_array_equal(predicted, lowest)


def test_hybrid_fixes_masking_on_iris() -> None:
    """two candidates are enough to beat plain one versus rest on iris."""
    features, labels = iris()
    rest = one_vs_rest(SqqnnClassifier(degree=1)).fit(features, labels)
    rest_accuracy = float((rest.predict(features) == labels).mean())
    model = HybridOvaOvo(SqqnnClassifier(degree=1), top_k=2).fit(features, labels)
    assert float((model.predict(features) == labels).mean()) > rest_accuracy + 0.10


def test_works_with_logistic_regression() -> None:
    """any classifier with probabilities can be reduced."""
    features, labels = iris()
    model = HybridOvaOvo(LogisticRegression(max_iter=500), top_k=2).fit(
        features, labels
    )
    assert (model.predict(features) == labels).mean() > 0.95


def test_ties_go_to_the_lowest_class() -> None:
    """a learner that is undecided about everything predicts the first class."""
    features, labels = blobs(5)
    model = HybridOvaOvo(ConstantLearner(), top_k=2).fit(features, labels)
    assert_array_equal(model.predict(features), np.zeros(len(features)))


@pytest.mark.parametrize("top_k", [0, 1, -3])
def test_too_few_candidates_is_rejected(top_k: int) -> None:
    """fewer than two candidates is plain one versus rest and is refused."""
    features, labels = blobs(3)
    with pytest.raises(ValueError, match="at least 2"):
        HybridOvaOvo(top_k=top_k).fit(features, labels)


@pytest.mark.parametrize("top_k", [2.0, "2", None, True])
def test_non_integer_candidates_is_rejected(top_k: object) -> None:
    """the number of candidates must be an integer."""
    features, labels = blobs(3)
    with pytest.raises(TypeError, match="top_k must be an integer"):
        HybridOvaOvo(top_k=top_k).fit(features, labels)  # type: ignore[arg-type]


def test_numpy_integer_is_accepted_as_candidates() -> None:
    """integers from numpy are integers."""
    features, labels = blobs(4)
    model = HybridOvaOvo(top_k=np.int64(2)).fit(features, labels)  # type: ignore[arg-type]
    assert model.candidates(features).sum(axis=1).tolist() == [2] * len(features)


def test_top_candidates_breaks_ties_towards_the_lowest_class() -> None:
    """equal scores keep the lower class index in the list."""
    scores = np.array([[1.0, 1.0, 1.0, 0.0]])
    assert top_candidates(scores, 2).tolist() == [[True, True, False, False]]


def test_top_candidates_clips_to_the_number_of_classes() -> None:
    """a list longer than the class set marks every class."""
    assert top_candidates(np.zeros((2, 3)), 9).all()


@settings(deadline=None, max_examples=60)
@given(
    scores=st.lists(
        st.lists(st.floats(-5, 5), min_size=4, max_size=4), min_size=1, max_size=10
    ),
    top_k=st.integers(1, 4),
)
def test_property_top_candidates_keep_exactly_the_largest(
    scores: list[list[float]], top_k: int
) -> None:
    """every row marks top_k classes and none outside scores above one inside."""
    table: FloatArray = np.array(scores)
    marked = top_candidates(table, top_k)
    assert_array_equal(marked.sum(axis=1), np.full(len(table), top_k))
    for row, mask in zip(table, marked, strict=True):
        if (~mask).any():
            assert row[mask].min() >= row[~mask].max()


def sklearn_expected_failures(estimator: object) -> dict[str, str]:
    """checks that cannot hold for this reduction, with the reason.

    none at present: the estimator passes every scikit-learn check.
    """
    return {}


@estimator_checks(
    [HybridOvaOvo(), HybridOvaOvo(top_k=3), HybridOvaOvo(top_k=10)],
    sklearn_expected_failures,
)
def test_sklearn_api_contract(
    estimator: HybridOvaOvo, check: Callable[[HybridOvaOvo], None]
) -> None:
    """the reduction passes the scikit-learn estimator checks."""
    check(estimator)
