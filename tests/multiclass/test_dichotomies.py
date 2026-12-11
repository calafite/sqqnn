# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the nested dichotomies reduction and its tree structure."""

import dataclasses
from collections.abc import Callable
from typing import Self

import numpy as np
import pytest
from blob_data import blobs, triangle_blobs
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.datasets import load_digits, load_iris
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.svm import LinearSVC

from conftest import estimator_checks
from sqqnn._typing import FloatArray, LabelArray
from sqqnn.multiclass import one_vs_rest
from sqqnn.multiclass.dichotomies import (
    LEAF,
    DichotomyTree,
    NestedDichotomies,
    Split,
    class_probabilities,
    random_tree,
)
from sqqnn.neuron import SqqnnClassifier


class CountingLearner(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """binary learner that records its training size and evaluation count."""

    def fit(self, X: FloatArray, y: LabelArray) -> Self:
        """remember how many samples and which labels were seen."""
        self.classes_ = np.unique(y)
        self.n_seen_ = len(y)
        self.n_calls_ = 0
        return self

    def predict_proba(self, X: FloatArray) -> FloatArray:
        """count the call and return an even probability."""
        self.n_calls_ += 1
        return np.full((len(X), 2), 0.5)

    def predict(self, X: FloatArray) -> LabelArray:
        """predict the first class."""
        return np.full(len(X), self.classes_[0])


def collect_leaves(tree: DichotomyTree) -> list[int]:
    """list the classes at the leaves of a tree with an explicit stack."""
    leaves: list[int] = []
    stack = [0]
    while stack:
        index = stack.pop()
        split = tree.splits[index]
        for side, members in enumerate((split.left, split.right)):
            child = tree.children[index][side]
            if child == LEAF:
                leaves.extend(members)
            else:
                stack.append(child)
    return sorted(leaves)


@pytest.mark.parametrize("n_classes", [2, 3, 4, 9, 30])
@pytest.mark.parametrize("balanced", [False, True])
def test_tree_has_one_split_less_than_classes(n_classes: int, balanced: bool) -> None:
    """a tree over K classes has K - 1 internal nodes."""
    tree = random_tree(n_classes, balanced, np.random.default_rng(0))
    assert len(tree.splits) == n_classes - 1
    assert len(tree.children) == n_classes - 1


@settings(deadline=None, max_examples=80)
@given(
    n_classes=st.integers(min_value=2, max_value=30),
    balanced=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_property_tree_is_a_valid_partition(
    n_classes: int, balanced: bool, seed: int
) -> None:
    """every split divides its group into two sorted, disjoint, non empty groups.

    every class is a leaf exactly once, the root holds all classes, and the
    balanced option keeps the sizes of the two groups within one.
    """
    tree = random_tree(n_classes, balanced, np.random.default_rng(seed))
    root = tree.splits[0]
    assert sorted(root.left + root.right) == list(range(n_classes))
    assert collect_leaves(tree) == list(range(n_classes))
    for index, split in enumerate(tree.splits):
        assert split.left
        assert split.right
        assert not set(split.left) & set(split.right)
        assert list(split.left) == sorted(split.left)
        assert list(split.right) == sorted(split.right)
        left_child, right_child = tree.children[index]
        assert (left_child == LEAF) == (len(split.left) == 1)
        assert (right_child == LEAF) == (len(split.right) == 1)
        if balanced:
            assert abs(len(split.left) - len(split.right)) <= 1


def test_children_are_groups_of_their_parent() -> None:
    """the split below a group divides exactly the classes of that group."""
    tree = random_tree(12, False, np.random.default_rng(3))
    for index, split in enumerate(tree.splits):
        for side, members in enumerate((split.left, split.right)):
            child = tree.children[index][side]
            if child != LEAF:
                below = tree.splits[child]
                assert sorted(below.left + below.right) == list(members)


def test_same_seed_gives_same_tree_and_other_seeds_differ() -> None:
    """a tree is reproducible from its generator seed."""
    first = random_tree(10, False, np.random.default_rng(1))
    again = random_tree(10, False, np.random.default_rng(1))
    other = random_tree(10, False, np.random.default_rng(2))
    assert first == again
    assert first != other


def test_trees_are_frozen() -> None:
    """splits and trees cannot be changed after they are built."""
    tree = random_tree(4, False, np.random.default_rng(0))
    with pytest.raises(dataclasses.FrozenInstanceError):
        tree.splits = ()  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        tree.splits[0].left = (0,)  # type: ignore[misc]


def test_large_tree_builds_without_recursion() -> None:
    """a tree over many classes builds quickly and covers every class."""
    tree = random_tree(2000, False, np.random.default_rng(0))
    assert len(tree.splits) == 1999
    assert collect_leaves(tree) == list(range(2000))


@pytest.mark.parametrize("n_classes", [-1, 0, 1])
def test_tree_needs_two_classes(n_classes: int) -> None:
    """a tree over fewer than two classes raises a value error."""
    with pytest.raises(ValueError, match="at least 2 classes"):
        random_tree(n_classes, False, np.random.default_rng(0))


def test_tree_structure_is_checked() -> None:
    """a tree with mismatched children or no split is rejected."""
    split = Split((0,), (1,))
    with pytest.raises(AssertionError):
        DichotomyTree((split,), ())
    with pytest.raises(AssertionError):
        DichotomyTree((), ())


def test_class_probabilities_by_hand() -> None:
    """the path products of a three class tree match a hand calculation."""
    tree = DichotomyTree(
        (Split((0,), (1, 2)), Split((1,), (2,))), ((LEAF, 1), (LEAF, LEAF))
    )
    right = [np.array([0.6, 0.0]), np.array([0.25, 1.0])]
    expected = np.array([[0.4, 0.45, 0.15], [1.0, 0.0, 0.0]])
    assert_allclose(class_probabilities(tree, right, 3), expected)


@settings(deadline=None, max_examples=80)
@given(
    n_classes=st.integers(min_value=2, max_value=20),
    balanced=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_property_tree_probabilities_sum_to_one(
    n_classes: int, balanced: bool, seed: int
) -> None:
    """for any node probabilities the class probabilities are a distribution."""
    rng = np.random.default_rng(seed)
    tree = random_tree(n_classes, balanced, rng)
    right = [rng.uniform(0.0, 1.0, size=6) for _ in tree.splits]
    probabilities = class_probabilities(tree, right, n_classes)
    assert probabilities.shape == (6, n_classes)
    assert (probabilities >= 0.0).all()
    assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)


def test_separable_blobs_are_classified_perfectly() -> None:
    """well separated classes are recovered exactly."""
    features, labels = triangle_blobs()
    model = NestedDichotomies(random_state=0).fit(features, labels)
    assert_array_equal(model.predict(features), labels)


def test_probabilities_form_a_distribution() -> None:
    """the ensemble probabilities are non negative and sum to one."""
    features, labels = load_iris(return_X_y=True)
    model = NestedDichotomies(n_estimators=7, random_state=1).fit(features, labels)
    probabilities = model.predict_proba(features)
    assert probabilities.shape == (150, 3)
    assert (probabilities >= 0.0).all()
    assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)


@settings(deadline=None, max_examples=15)
@given(
    n_classes=st.integers(min_value=2, max_value=6),
    seed=st.integers(min_value=0, max_value=100),
)
def test_property_fitted_probabilities_sum_to_one(n_classes: int, seed: int) -> None:
    """a fitted ensemble gives probabilities that sum to one on any data."""
    features, labels = blobs(n_classes=n_classes, seed=seed)
    model = NestedDichotomies(n_estimators=3, random_state=seed).fit(features, labels)
    probabilities = model.predict_proba(features)
    assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
    assert (probabilities >= 0.0).all()


def test_two_classes_match_the_binary_classifier() -> None:
    """with two classes every tree is the single binary model."""
    features, labels = blobs(n_classes=2, seed=5)
    model = NestedDichotomies(n_estimators=4, random_state=0).fit(features, labels)
    binary = SqqnnClassifier().fit(features, labels)
    assert len(model.models_) == 1
    assert_allclose(
        model.predict_proba(features), binary.predict_proba(features), atol=1e-12
    )
    assert_array_equal(model.predict(features), binary.predict(features))


def test_every_tree_has_k_minus_one_models() -> None:
    """the fitted trees and the model dictionary follow the cost formula."""
    features, labels = blobs(n_classes=6)
    model = NestedDichotomies(n_estimators=5, random_state=0).fit(features, labels)
    assert len(model.trees_) == 5
    assert all(len(tree.splits) == 5 for tree in model.trees_)
    all_splits = {split for tree in model.trees_ for split in tree.splits}
    assert set(model.models_) == all_splits
    assert len(model.models_) <= 5 * 5


def test_balanced_option_balances_every_fitted_tree() -> None:
    """with the balanced option no split is lopsided."""
    features, labels = blobs(n_classes=9)
    model = NestedDichotomies(balanced=True, random_state=0).fit(features, labels)
    for tree in model.trees_:
        for split in tree.splits:
            assert abs(len(split.left) - len(split.right)) <= 1


def test_each_model_sees_only_the_samples_of_its_classes() -> None:
    """a node model is trained on the samples of the classes below that node."""
    features, labels = blobs(n_classes=5)
    model = NestedDichotomies(CountingLearner(), random_state=0).fit(features, labels)
    for split, learner in model.models_.items():
        members = set(split.left) | set(split.right)
        assert learner.n_seen_ == int(np.isin(labels, list(members)).sum())
        assert_array_equal(learner.classes_, [0, 1])


def test_models_shared_between_trees_are_evaluated_once() -> None:
    """a repeated split is fitted once and evaluated once per prediction."""
    features, labels = blobs(n_classes=4)
    model = NestedDichotomies(CountingLearner(), n_estimators=12, random_state=0)
    model.fit(features, labels)
    assert len(model.models_) < 12 * 3
    model.predict_proba(features)
    assert {learner.n_calls_ for learner in model.models_.values()} == {1}


def test_same_seed_is_reproducible() -> None:
    """equal seeds give equal trees and equal probabilities."""
    features, labels = load_digits(return_X_y=True)
    first = NestedDichotomies(n_estimators=3, random_state=7).fit(features, labels)
    second = NestedDichotomies(n_estimators=3, random_state=7).fit(features, labels)
    other = NestedDichotomies(n_estimators=3, random_state=8).fit(features, labels)
    assert first.trees_ == second.trees_
    assert_array_equal(first.predict_proba(features), second.predict_proba(features))
    assert first.trees_ != other.trees_


def test_fitting_twice_gives_the_same_model() -> None:
    """refitting the same estimator with an integer seed is idempotent."""
    features, labels = blobs(n_classes=5)
    model = NestedDichotomies(random_state=3)
    first = model.fit(features, labels).predict_proba(features)
    second = model.fit(features, labels).predict_proba(features)
    assert_array_equal(first, second)


def test_generator_seed_is_accepted() -> None:
    """a numpy generator is a valid source of randomness."""
    features, labels = triangle_blobs()
    model = NestedDichotomies(random_state=np.random.default_rng(0))
    assert (model.fit(features, labels).predict(features) == labels).all()


def test_negative_seed_is_rejected() -> None:
    """an invalid seed raises a value error at fit time."""
    features, labels = blobs()
    with pytest.raises(ValueError, match="negative"):
        NestedDichotomies(random_state=-1).fit(features, labels)


def test_works_with_logistic_regression() -> None:
    """any classifier with probabilities can be nested, such as logistic regression."""
    features, labels = load_iris(return_X_y=True)
    model = NestedDichotomies(LogisticRegression(max_iter=500), random_state=0)
    assert model.fit(features, labels).score(features, labels) > 0.95


def test_ensemble_beats_one_versus_rest_on_digits() -> None:
    """ten random trees do better than one-versus-rest on digits."""
    features, labels = load_digits(return_X_y=True)
    nested = cross_val_score(NestedDichotomies(random_state=0), features, labels, cv=3)
    rest = cross_val_score(one_vs_rest(), features, labels, cv=3)
    assert nested.mean() > rest.mean() + 0.01


def test_ties_go_to_the_lowest_class_index() -> None:
    """when two classes are equally likely the first one wins."""
    features, labels = blobs(n_classes=2)
    model = NestedDichotomies(CountingLearner(), random_state=0).fit(features, labels)
    assert_allclose(model.predict_proba(features), 0.5)
    assert_array_equal(model.predict(features), np.zeros(len(features), dtype=int))


def test_string_labels_round_trip() -> None:
    """predictions come back in the original label type."""
    features, labels = blobs(n_classes=3)
    names = np.array(["red", "green", "blue"])[labels]
    model = NestedDichotomies(random_state=0).fit(features, names)
    assert set(model.classes_) == {"red", "green", "blue"}
    assert model.classes_.dtype == names.dtype
    assert_array_equal(model.predict(features), names)


def test_single_class_is_rejected() -> None:
    """one class raises a clear value error before any fitting."""
    with pytest.raises(ValueError, match="at least 2 classes"):
        NestedDichotomies().fit(np.ones((4, 2)), np.array([1, 1, 1, 1]))


@pytest.mark.parametrize("count", [0, -2, 2.5, True, "3"])
def test_invalid_ensemble_size_is_rejected(count: object) -> None:
    """the number of trees must be a positive integer."""
    features, labels = blobs()
    with pytest.raises(ValueError, match="n_estimators"):
        NestedDichotomies(n_estimators=count).fit(features, labels)  # type: ignore[arg-type]


def test_invalid_balanced_flag_is_rejected() -> None:
    """the balanced option must be a boolean."""
    features, labels = blobs()
    with pytest.raises(ValueError, match="balanced"):
        NestedDichotomies(balanced="yes").fit(features, labels)  # type: ignore[arg-type]


def test_learner_without_probabilities_is_rejected() -> None:
    """a learner that gives only scores cannot be multiplied along a path."""
    features, labels = blobs()
    with pytest.raises(TypeError, match="predict_proba"):
        NestedDichotomies(LinearSVC()).fit(features, labels)


def test_invalid_learner_is_rejected() -> None:
    """an object that is not a classifier raises a type error."""
    features, labels = blobs()
    with pytest.raises(TypeError, match="scikit-learn classifier"):
        NestedDichotomies(object()).fit(features, labels)


def test_given_learner_is_not_fitted_in_place() -> None:
    """the learner parameter stays unfitted, each node gets its own copy."""
    features, labels = blobs(n_classes=4)
    learner = SqqnnClassifier()
    model = NestedDichotomies(learner, random_state=0).fit(features, labels)
    assert not hasattr(learner, "classes_")
    nodes = list(model.models_.values())
    assert len({id(node) for node in nodes}) == len(nodes)


def test_unfitted_model_raises() -> None:
    """predicting before fit raises the scikit-learn not fitted error."""
    with pytest.raises(NotFittedError):
        NestedDichotomies().predict_proba(np.zeros((2, 2)))


def test_meta_estimator_can_be_cloned() -> None:
    """the reduction follows the scikit-learn parameter protocol."""
    model = NestedDichotomies(SqqnnClassifier(degree=2), 4, True, 5)
    copy = clone(model)
    params = copy.get_params()
    assert params["estimator__degree"] == 2
    assert (params["n_estimators"], params["balanced"]) == (4, True)
    assert params["random_state"] == 5


@estimator_checks(
    [
        NestedDichotomies(random_state=0),
        NestedDichotomies(SqqnnClassifier(degree=2), 3, True, 1),
        NestedDichotomies(LogisticRegression(), 2, False, 2),
    ]
)
def test_sklearn_api_contract(
    estimator: NestedDichotomies, check: Callable[[NestedDichotomies], None]
) -> None:
    """the reduction passes the full scikit-learn estimator checks."""
    check(estimator)
