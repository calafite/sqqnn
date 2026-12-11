# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for one versus one, pairwise coupling and the decision dag."""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pairwise_support import (
    ConstantLearner,
    CountingLogistic,
    blobs,
    digits,
    iris,
)
from sklearn.linear_model import LogisticRegression

from conftest import estimator_checks
from sqqnn._typing import FloatArray, LabelArray
from sqqnn.multiclass import one_vs_rest
from sqqnn.multiclass._pairwise import PairwiseClassifier
from sqqnn.multiclass.pairwise import (
    Aggregation,
    DecisionDag,
    OneVsOne,
    PairwiseCoupling,
    resolve_aggregation,
)
from sqqnn.neuron import SqqnnClassifier

PAIRWISE = (OneVsOne, PairwiseCoupling, DecisionDag)


def accuracy(
    model: PairwiseClassifier, features: FloatArray, labels: LabelArray
) -> float:
    """share of correct predictions of a fitted model."""
    return float((model.predict(features) == labels).mean())


@pytest.mark.parametrize("reduction", PAIRWISE)
@pytest.mark.parametrize("n_classes", [3, 5])
def test_separable_blobs_are_classified_perfectly(
    reduction: type[PairwiseClassifier], n_classes: int
) -> None:
    """well separated classes leave no error."""
    features, labels = blobs(n_classes)
    assert accuracy(reduction().fit(features, labels), features, labels) == 1.0


@pytest.mark.parametrize("aggregation", list(Aggregation))
def test_one_vs_one_perfect_with_both_aggregations(aggregation: Aggregation) -> None:
    """votes and expectation sums both solve the separable problem."""
    features, labels = blobs(4)
    model = OneVsOne(aggregation=aggregation).fit(features, labels)
    assert accuracy(model, features, labels) == 1.0


@pytest.mark.parametrize("reduction", PAIRWISE)
def test_two_classes_match_the_binary_estimator(
    reduction: type[PairwiseClassifier],
) -> None:
    """with two classes there is one pair and the reduction is the binary model."""
    features, labels = blobs(2, seed=5)
    features = features + np.random.default_rng(0).normal(0.0, 1.5, features.shape)
    binary = SqqnnClassifier().fit(features, labels)
    model = reduction().fit(features, labels)
    assert len(model.estimators_) == 1
    assert_array_equal(model.predict(features), binary.predict(features))


def test_two_class_scores_follow_the_binary_convention() -> None:
    """the decision function is one dimensional, positive for the second class."""
    features, labels = blobs(2, seed=5)
    model = OneVsOne().fit(features, labels)
    scores = model.decision_function(features)
    assert scores.shape == (len(features),)
    assert_array_equal((scores > 0).astype(int), model.predict(features))
    first_class = model.estimators_[0].predict_proba(features)[:, 1]
    expected = -2.0 * (2.0 * first_class - 1.0)
    assert_allclose(scores, expected)


def test_coupling_two_classes_gives_the_binary_probabilities() -> None:
    """the coupled probabilities of one pair are the binary probabilities."""
    features, labels = blobs(2, seed=5)
    binary = SqqnnClassifier().fit(features, labels)
    probabilities = PairwiseCoupling().fit(features, labels).predict_proba(features)
    assert_allclose(probabilities, binary.predict_proba(features), atol=1e-6)


@pytest.mark.parametrize("n_classes", [3, 4, 6])
@pytest.mark.parametrize("aggregation", list(Aggregation))
def test_vote_totals_equal_the_number_of_pairs(
    n_classes: int, aggregation: Aggregation
) -> None:
    """each sample distributes one vote per pair."""
    features, labels = blobs(n_classes)
    model = OneVsOne(aggregation=aggregation).fit(features, labels)
    votes = model.votes(features)
    assert votes.shape == (len(features), n_classes)
    pairs = n_classes * (n_classes - 1) // 2
    assert_array_equal(votes.sum(axis=1), np.full(len(features), pairs))


def test_votes_decision_function_is_votes_plus_a_tie_breaker() -> None:
    """the vote scores round to the vote counts and predictions follow them."""
    features, labels = iris()
    model = OneVsOne(aggregation="votes").fit(features, labels)
    scores = model.decision_function(features)
    assert_array_equal(np.rint(scores).astype(int), model.votes(features))
    assert_array_equal(model.predict(features), model.classes_[scores.argmax(axis=1)])


def test_expectation_sum_decision_function_rows_add_up_to_zero() -> None:
    """the sums of pair expectations are balanced between classes."""
    features, labels = iris()
    scores = OneVsOne().fit(features, labels).decision_function(features)
    assert_allclose(scores.sum(axis=1), 0.0, atol=1e-9)


def test_default_aggregation_is_the_expectation_sum() -> None:
    """the default parameter is the plain string of the better measured rule."""
    assert OneVsOne().aggregation == Aggregation.EXPECTATION_SUM
    assert OneVsOne().aggregation == "expectation_sum"


def test_aggregation_accepts_names_and_members() -> None:
    """a name and the matching member are the same parameter."""
    features, labels = iris()
    by_name = OneVsOne(aggregation="votes").fit(features, labels)
    by_member = OneVsOne(aggregation=Aggregation.VOTES).fit(features, labels)
    assert_array_equal(by_name.predict(features), by_member.predict(features))


def test_unknown_aggregation_is_rejected_before_fitting() -> None:
    """an unknown name raises a value error that lists the valid names."""
    features, labels = blobs(3)
    with pytest.raises(ValueError, match="votes, expectation_sum"):
        OneVsOne(aggregation="median").fit(features, labels)
    with pytest.raises(ValueError, match="unknown aggregation"):
        resolve_aggregation("")


def test_votes_break_ties_by_expectation_sum_then_lowest_index() -> None:
    """with every pair undecided the lowest class wins, for every reduction."""
    features, labels = blobs(4)
    for reduction in PAIRWISE:
        model = reduction(ConstantLearner()).fit(features, labels)
        assert_array_equal(model.predict(features), np.zeros(len(features)))
    model = OneVsOne(ConstantLearner(), aggregation="votes").fit(features, labels)
    assert_array_equal(model.predict(features), np.zeros(len(features)))


def test_votes_prefer_the_larger_expectation_sum_among_equal_counts() -> None:
    """two classes with the same votes are separated by their pair confidence."""
    features, labels = digits()
    model = OneVsOne(aggregation="votes").fit(features, labels)
    votes = model.votes(features)
    sums = OneVsOne().fit(features, labels).decision_function(features)
    tied = (votes == votes.max(axis=1, keepdims=True)).sum(axis=1) > 1
    assert tied.any()
    predicted = model.predict(features)
    for row in np.flatnonzero(tied):
        best = np.flatnonzero(votes[row] == votes[row].max())
        assert predicted[row] == best[sums[row, best].argmax()]


def test_coupling_probabilities_are_a_distribution() -> None:
    """rows are non negative and sum to one, and predict is their arg max."""
    features, labels = iris()
    model = PairwiseCoupling().fit(features, labels)
    probabilities = model.predict_proba(features)
    assert probabilities.shape == (150, 3)
    assert probabilities.min() >= 0.0
    assert_allclose(probabilities.sum(axis=1), 1.0)
    assert_array_equal(model.predict(features), np.argmax(probabilities, axis=1))


def test_coupling_probabilities_agree_with_the_pairs_they_come_from() -> None:
    """a confident pair outcome shows up as the larger class probability."""
    features, labels = blobs(3)
    model = PairwiseCoupling().fit(features, labels)
    probabilities = model.predict_proba(features)
    assert (probabilities.max(axis=1) > 0.6).all()


@pytest.mark.parametrize("reduction", PAIRWISE)
def test_pair_models_are_evaluated_the_documented_number_of_times(
    reduction: type[PairwiseClassifier],
) -> None:
    """evaluations per sample: all pairs, except K minus one for the dag."""
    n_classes = 5
    features, labels = blobs(n_classes)
    model = reduction(CountingLogistic()).fit(features, labels)
    for each in model.estimators_:
        each.rows_scored_ = 0
    model.predict(features)
    scored = sum(each.rows_scored_ for each in model.estimators_)
    expected = (
        (n_classes - 1)
        if reduction is DecisionDag
        else n_classes * (n_classes - 1) // 2
    )
    assert scored == len(features) * expected


def test_dag_agrees_with_votes_on_separated_blobs() -> None:
    """clean pair outcomes are transitive, so the dag equals the vote."""
    features, labels = blobs(6)
    dag = DecisionDag().fit(features, labels).predict(features)
    vote = OneVsOne(aggregation="votes").fit(features, labels).predict(features)
    assert_array_equal(dag, vote)


@pytest.mark.parametrize("reduction", PAIRWISE)
def test_works_with_logistic_regression(reduction: type[PairwiseClassifier]) -> None:
    """any classifier with probabilities can be reduced."""
    features, labels = iris()
    model = reduction(LogisticRegression(max_iter=500)).fit(features, labels)
    assert accuracy(model, features, labels) > 0.95


@pytest.mark.parametrize("reduction", PAIRWISE)
def test_masking_on_iris_is_fixed_at_degree_one(
    reduction: type[PairwiseClassifier],
) -> None:
    """a linear one versus rest model masks the middle class, pairs do not."""
    features, labels = iris()
    rest = one_vs_rest(SqqnnClassifier(degree=1)).fit(features, labels)
    rest_accuracy = float((rest.predict(features) == labels).mean())
    pairwise = reduction(SqqnnClassifier(degree=1)).fit(features, labels)
    assert accuracy(pairwise, features, labels) > rest_accuracy + 0.10


def test_digits_pairwise_beats_one_vs_rest_at_degree_one() -> None:
    """ten digit classes in 64 features show the same gap as iris."""
    features, labels = digits()
    rest = one_vs_rest().fit(features, labels)
    rest_accuracy = float((rest.predict(features) == labels).mean())
    for reduction in PAIRWISE:
        model = reduction().fit(features, labels)
        assert accuracy(model, features, labels) > rest_accuracy + 0.03


@pytest.mark.parametrize("reduction", PAIRWISE)
def test_predictions_do_not_depend_on_row_order(
    reduction: type[PairwiseClassifier],
) -> None:
    """each sample is decided alone, so a shuffled batch gives shuffled labels."""
    features, labels = iris()
    model = reduction().fit(features, labels)
    order = np.random.default_rng(1).permutation(len(features))
    assert_array_equal(model.predict(features)[order], model.predict(features[order]))


def sklearn_expected_failures(estimator: object) -> dict[str, str]:
    """checks that cannot hold for these reductions, with the reason.

    none at present: the estimators pass every scikit-learn check.
    """
    return {}


CHECKED = [
    OneVsOne(),
    OneVsOne(aggregation="votes"),
    PairwiseCoupling(),
    DecisionDag(),
]


@estimator_checks(CHECKED, sklearn_expected_failures)
def test_sklearn_api_contract(
    estimator: PairwiseClassifier, check: Callable[[PairwiseClassifier], None]
) -> None:
    """each reduction passes the scikit-learn estimator checks."""
    check(estimator)
