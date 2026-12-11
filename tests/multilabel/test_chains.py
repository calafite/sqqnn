# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for classifier chains and their ensemble."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from multilabel_data import (
    FixedProbability,
    correlated,
    features_for,
    indicator_matrices,
    separable,
)
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import ClassifierChain
from sklearn.svm import LinearSVC

from sqqnn._typing import FloatArray
from sqqnn.multilabel import ClassifierChains
from sqqnn.multilabel._constant import ConstantClassifier
from sqqnn.multilabel._validation import IndicatorArray
from sqqnn.multilabel.chains import chain_seeds, check_order
from sqqnn.neuron import SqqnnClassifier


def chain_orders(
    features: FloatArray, targets: IndicatorArray, seed: int
) -> list[tuple[int, ...]]:
    """the orders of the five chains an ensemble draws for a seed."""
    model = ClassifierChains(n_chains=5, random_state=seed)
    model.fit(features, targets)
    return [tuple(chain.order_) for chain in model.chains_]


def test_order_translation_covers_every_accepted_form() -> None:
    """words and permutations are translated for scikit-learn."""
    assert check_order("random", 3, 1) == "random"
    assert check_order("random", 3, 5) == "random"
    assert check_order("natural", 3, 1) is None
    assert check_order((2, 0, 1), 3, 1) == [2, 0, 1]


@pytest.mark.parametrize(
    ("order", "chains", "message"),
    [
        ("sorted", 1, "order must be 'random', 'natural' or a list"),
        ([0, 1], 1, "must be a permutation of range"),
        ([0, 0, 1], 1, "must be a permutation of range"),
        ([0, 1, 3], 1, "must be a permutation of range"),
        ("natural", 3, "needs order='random'"),
        ([2, 1, 0], 2, "needs order='random'"),
    ],
)
def test_invalid_orders_are_rejected(order: object, chains: int, message: str) -> None:
    """unknown words, non permutations and fixed orders for ensembles fail."""
    with pytest.raises(ValueError, match=message):
        check_order(order, 3, chains)  # type: ignore[arg-type]


def test_chain_seeds_follow_the_random_state() -> None:
    """equal states give equal seeds, and each chain gets its own."""
    assert chain_seeds(5, 4) == chain_seeds(5, 4)
    assert chain_seeds(5, 4) != chain_seeds(6, 4)
    assert len(set(chain_seeds(5, 50))) == 50
    assert len(chain_seeds(None, 3)) == 3


def test_shapes_dtypes_and_member_inputs() -> None:
    """predictions are int64 matrices, and link k sees k earlier labels."""
    features, targets = correlated(120, seed=0)
    model = ClassifierChains(random_state=0).fit(features, targets)
    predictions = model.predict(features)
    assert predictions.shape == targets.shape
    assert predictions.dtype == np.int64
    assert set(np.unique(predictions)) <= {0, 1}
    chain = model.chains_[0]
    for position, link in enumerate(chain.estimators_):
        assert link.model_.n_features_in_ == features.shape[1] + position
        assert isinstance(link.model_, SqqnnClassifier)
    assert model.predict_proba(features).shape == targets.shape
    assert model.n_features_in_ == features.shape[1]


@pytest.mark.parametrize("learner", [None, LogisticRegression()])
def test_perfectly_predictable_labels_are_recovered(
    learner: LogisticRegression | None,
) -> None:
    """separable labels are predicted without error, with chain or ensemble."""
    features, targets = separable(200, 4, seed=1)
    for chains in (1, 3):
        model = ClassifierChains(learner, n_chains=chains, random_state=0)
        assert_array_equal(model.fit(features, targets).predict(features), targets)


@pytest.mark.parametrize("order", [[2, 0, 3, 1], [3, 2, 1, 0], [0, 1, 2, 3]])
def test_single_chain_equals_scikit_learn_chain_with_the_same_order(
    order: list[int],
) -> None:
    """one chain is the library chain, in labels and in probabilities."""
    features, targets = correlated(200, seed=3)
    targets = targets[:, :4]
    ours = ClassifierChains(
        LogisticRegression(max_iter=500), n_chains=1, order=order
    ).fit(features, targets)
    reference = ClassifierChain(LogisticRegression(max_iter=500), order=order)
    reference.fit(features, targets)
    assert_array_equal(ours.predict(features), reference.predict(features))
    assert_allclose(ours.predict_proba(features), reference.predict_proba(features))
    assert_array_equal(ours.chains_[0].order_, order)


def test_single_random_chain_equals_scikit_learn_chain_with_its_order() -> None:
    """the random order drawn for the chain can be replayed on the library."""
    features, targets = correlated(200, seed=4)
    ours = ClassifierChains(LogisticRegression(max_iter=500), random_state=3)
    ours.fit(features, targets)
    order = ours.chains_[0].order_
    assert sorted(order) == list(range(targets.shape[1]))
    reference = ClassifierChain(LogisticRegression(max_iter=500), order=order)
    reference.fit(features, targets)
    assert_array_equal(ours.predict(features), reference.predict(features))


def test_natural_order_is_the_identity() -> None:
    """the natural order keeps the column order of the targets."""
    features, targets = correlated(60, seed=5)
    model = ClassifierChains(order="natural").fit(features, targets)
    assert_array_equal(model.chains_[0].order_, np.arange(targets.shape[1]))


def test_ensemble_averages_member_probabilities_and_thresholds_at_one_half() -> None:
    """the ensemble probability is the mean of the chains, cut strictly above 0.5."""
    features, targets = correlated(200, seed=6)
    model = ClassifierChains(
        LogisticRegression(max_iter=500), n_chains=4, random_state=0
    ).fit(features, targets)
    members = [chain.predict_proba(features) for chain in model.chains_]
    averaged = model.predict_proba(features)
    assert len(model.chains_) == 4
    assert_allclose(averaged, np.mean(members, axis=0))
    assert_array_equal(model.predict(features), (averaged > 0.5).astype(np.int64))
    orders = {tuple(chain.order_) for chain in model.chains_}
    assert len(orders) > 1


def test_an_average_exactly_one_half_leaves_the_label_absent() -> None:
    """the ensemble cut is strict, so a mean of one half is not enough."""
    features, targets = separable(30, 2, seed=0)
    for chains in (1, 3):
        model = ClassifierChains(FixedProbability(0.5), n_chains=chains, random_state=0)
        assert not model.fit(features, targets).predict(features).any()
        above = ClassifierChains(FixedProbability(0.6), n_chains=chains)
        assert above.fit(features, targets).predict(features).all()


def test_ensemble_is_reproducible_and_depends_on_the_seed() -> None:
    """equal seeds give equal orders, other seeds give other orders."""
    features, targets = correlated(60, seed=7)
    assert chain_orders(features, targets, 1) == chain_orders(features, targets, 1)
    assert chain_orders(features, targets, 1) != chain_orders(features, targets, 2)


def test_constant_labels_do_not_crash_in_a_chain() -> None:
    """a constant label inside a chain becomes a constant link."""
    features, targets = separable(60, 2, seed=8)
    targets = np.column_stack([targets, np.zeros(60), np.ones(60)]).astype(np.int64)
    for learner in (None, LogisticRegression()):
        model = ClassifierChains(learner, n_chains=2, random_state=0)
        predictions = model.fit(features, targets).predict(features)
        assert_array_equal(predictions[:, 2], np.zeros(60))
        assert_array_equal(predictions[:, 3], np.ones(60))
        links = model.chains_[0].estimators_
        assert sum(isinstance(link.model_, ConstantClassifier) for link in links) == 2


def test_single_label_matrix_works() -> None:
    """a chain of length one is a binary classifier."""
    features, targets = separable(40, 1, seed=9)
    assert ClassifierChains().fit(features, targets).predict(features).shape == (40, 1)


def test_parameters_are_cloned_not_shared() -> None:
    """the given learner stays unfitted and the model can be cloned."""
    features, targets = correlated(60, seed=10)
    learner = SqqnnClassifier(degree=2)
    model = ClassifierChains(learner, n_chains=2, random_state=1).fit(features, targets)
    assert not hasattr(learner, "pipeline_")
    copy = clone(model)
    assert copy.get_params()["n_chains"] == 2
    assert copy.get_params()["estimator__degree"] == 2
    assert not hasattr(copy, "chains_")


def test_invalid_input_is_rejected() -> None:
    """bad targets, learners, chain counts and orders raise clear errors."""
    features, targets = separable(20, 3, seed=11)
    with pytest.raises(ValueError, match="binary indicator matrix"):
        ClassifierChains().fit(features, targets[:, 0])
    with pytest.raises(ValueError, match="only the values 0 and 1"):
        ClassifierChains().fit(features, targets + 1)
    with pytest.raises(TypeError, match="needs predict_proba"):
        ClassifierChains(LinearSVC()).fit(features, targets)
    with pytest.raises(TypeError, match="n_chains must be an integer"):
        ClassifierChains(n_chains=2.5).fit(features, targets)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_chains must be at least 1"):
        ClassifierChains(n_chains=0).fit(features, targets)
    with pytest.raises(ValueError, match="permutation"):
        ClassifierChains(order=[0, 1]).fit(features, targets)
    with pytest.raises(NotFittedError):
        ClassifierChains().predict(features)
    model = ClassifierChains().fit(features, targets)
    with pytest.raises(ValueError, match="features"):
        model.predict(features[:, :1])


@settings(deadline=None, max_examples=20)
@given(
    targets=indicator_matrices(),
    seed=st.integers(0, 1000),
    chains=st.integers(1, 3),
)
def test_random_indicator_matrices_give_valid_predictions(
    targets: IndicatorArray, seed: int, chains: int
) -> None:
    """any indicator matrix, constant columns included, fits and predicts."""
    features = features_for(targets, seed)
    model = ClassifierChains(n_chains=chains, random_state=seed)
    predictions = model.fit(features, targets).predict(features)
    assert predictions.shape == targets.shape
    assert predictions.dtype == np.int64
    assert set(np.unique(predictions)) <= {0, 1}
    constant = targets.min(axis=0) == targets.max(axis=0)
    assert_array_equal(predictions[:, constant], targets[:, constant])
    probabilities = model.predict_proba(features)
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()
