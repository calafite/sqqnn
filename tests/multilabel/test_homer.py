# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the hierarchy of multilabel classifiers."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from multilabel_data import (
    correlated,
    features_for,
    indicator_matrices,
    separable,
    staircase,
    twins,
)
from numpy.testing import assert_array_equal
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sqqnn.multilabel import BinaryRelevance, Homer
from sqqnn.multilabel._validation import IndicatorArray
from sqqnn.multilabel.homer import (
    HomerNode,
    build_tree,
    fit_models,
    node_targets,
    training_rows,
)
from sqqnn.neuron import SqqnnClassifier


def sibling_sizes(nodes: tuple[HomerNode, ...]) -> list[list[int]]:
    """the label counts of the children of every inner node."""
    return [
        [len(nodes[child].labels) for child in node.children]
        for node in nodes
        if not node.is_leaf
    ]


def leaf_labels(nodes: tuple[HomerNode, ...]) -> list[int]:
    """every label held by a leaf, in tree order."""
    return [label for node in nodes if node.is_leaf for label in node.labels]


@settings(deadline=None, max_examples=60)
@given(
    targets=indicator_matrices(),
    clusters=st.integers(2, 5),
    seed=st.integers(0, 1000),
)
def test_tree_invariants_hold_for_any_indicator_matrix(
    targets: IndicatorArray, clusters: int, seed: int
) -> None:
    """the tree is a balanced partition of the labels, parents before children."""
    n_labels = targets.shape[1]
    nodes = build_tree(targets, clusters, np.random.default_rng(seed))
    assert nodes[0].labels == tuple(range(n_labels))
    assert sorted(leaf_labels(nodes)) == list(range(n_labels))
    for position, node in enumerate(nodes):
        assert node.labels == tuple(sorted(node.labels))
        assert all(child > position for child in node.children)
        if node.is_leaf:
            assert len(node.labels) <= clusters
            continue
        assert len(node.children) == clusters
        merged = sorted(
            label for child in node.children for label in nodes[child].labels
        )
        assert merged == list(node.labels)
    for sizes in sibling_sizes(nodes):
        assert max(sizes) - min(sizes) <= 1
    for node in nodes:
        if not node.is_leaf:
            capacity = -(-len(node.labels) // clusters)
            assert all(len(nodes[child].labels) <= capacity for child in node.children)


def test_few_labels_give_a_single_leaf() -> None:
    """with at most n_clusters labels the root is the only node."""
    targets = np.eye(4, dtype=np.int64)
    for clusters in (4, 5, 100):
        nodes = build_tree(targets, clusters, np.random.default_rng(0))
        assert nodes == (HomerNode((0, 1, 2, 3)),)
        assert nodes[0].is_leaf


def test_labels_that_share_samples_are_grouped() -> None:
    """two groups of identical labels end up in two separate children."""
    first = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    second = np.array([0, 0, 0, 0, 1, 1, 1, 0])
    targets = np.column_stack([first, second, first, second, first, second])
    nodes = build_tree(targets, 2, np.random.default_rng(0))
    groups = {nodes[child].labels for child in nodes[0].children}
    assert groups == {(0, 2, 4), (1, 3, 5)}


def test_tree_is_deterministic_for_a_seed_and_built_without_recursion() -> None:
    """equal seeds give equal trees, and a deep tree needs no recursion."""
    rng = np.random.default_rng(0)
    targets = rng.integers(0, 2, size=(30, 300)).astype(np.int64)
    first = build_tree(targets, 2, np.random.default_rng(5))
    second = build_tree(targets, 2, np.random.default_rng(5))
    assert first == second
    assert len(first) < 2 * 300
    assert sorted(leaf_labels(first)) == list(range(300))


def test_the_seed_changes_the_tree() -> None:
    """different generators give different trees on labels without structure."""
    targets = np.random.default_rng(1).integers(0, 2, size=(30, 40)).astype(np.int64)
    trees = {build_tree(targets, 3, np.random.default_rng(seed)) for seed in range(6)}
    assert len(trees) > 1


def test_nodes_are_frozen() -> None:
    """tree nodes are immutable values."""
    node = HomerNode((0, 1))
    with pytest.raises(FrozenInstanceError):
        node.labels = (2,)  # type: ignore[misc]


def test_a_split_needs_at_least_two_children() -> None:
    """one child per node would never end, which is an invariant violation."""
    with pytest.raises(AssertionError, match="at least two children"):
        build_tree(np.eye(3, dtype=np.int64), 1, np.random.default_rng(0))


def test_training_rows_and_meta_labels_follow_the_definition() -> None:
    """the root takes all rows, others take rows with a label, meta labels are or."""
    targets = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])
    nodes = (
        HomerNode((0, 1, 2, 3), (1, 2)),
        HomerNode((0, 1)),
        HomerNode((2, 3)),
    )
    assert_array_equal(training_rows(targets, 0, nodes), [0, 1, 2, 3])
    assert_array_equal(training_rows(targets, 1, nodes), [0, 1])
    assert_array_equal(training_rows(targets, 2, nodes), [2])
    assert_array_equal(
        node_targets(targets, 0, nodes), [[1, 0], [1, 0], [0, 1], [0, 0]]
    )
    assert_array_equal(node_targets(targets, 1, nodes), targets[:, [0, 1]])


def test_nodes_without_samples_get_no_model() -> None:
    """a child whose labels never occur is skipped, and prediction ignores it."""
    features, targets = separable(60, 4, seed=0)
    targets[:, 3] = 0
    targets[:, 2] = 0
    nodes = (
        HomerNode((0, 1, 2, 3), (1, 2)),
        HomerNode((0, 1)),
        HomerNode((2, 3)),
    )
    models = fit_models(SqqnnClassifier(), features, targets, nodes)
    assert models[0] is not None
    assert models[1] is not None
    assert models[2] is None


@pytest.mark.parametrize("clusters", [4, 5, 40])
@pytest.mark.parametrize("learner", [None, LogisticRegression(max_iter=500)])
def test_enough_clusters_equal_binary_relevance(
    clusters: int, learner: LogisticRegression | None
) -> None:
    """with n_clusters at least the label count the tree is binary relevance."""
    features, targets = correlated(150, seed=1)
    targets = targets[:, :4]
    hierarchy = Homer(learner, n_clusters=clusters, random_state=0)
    relevance = BinaryRelevance(learner)
    assert_array_equal(
        hierarchy.fit(features, targets).predict(features),
        relevance.fit(features, targets).predict(features),
    )
    assert len(hierarchy.nodes_) == 1


def test_shapes_dtypes_and_tree_attributes() -> None:
    """predictions are int64 matrices and the fitted tree is exposed."""
    features, targets = correlated(150, seed=2)
    model = Homer(n_clusters=2, random_state=0).fit(features, targets)
    predictions = model.predict(features)
    assert predictions.shape == targets.shape
    assert predictions.dtype == np.int64
    assert set(np.unique(predictions)) <= {0, 1}
    assert len(model.models_) == len(model.nodes_)
    assert model.n_labels_ == targets.shape[1]
    assert model.n_features_in_ == features.shape[1]
    assert not model.nodes_[0].is_leaf


@pytest.mark.parametrize("learner", [None, LogisticRegression(max_iter=500)])
@pytest.mark.parametrize("clusters", [2, 3])
def test_perfectly_predictable_labels_are_recovered(
    learner: LogisticRegression | None, clusters: int
) -> None:
    """copies of separable labels are predicted exactly through the tree."""
    features, targets = twins(200, seed=0)
    model = Homer(learner, n_clusters=clusters, random_state=0)
    assert_array_equal(model.fit(features, targets).predict(features), targets)
    assert len(model.nodes_) > 1


@pytest.mark.parametrize("clusters", [2, 3])
def test_nested_thresholds_are_recovered_by_a_linear_base(clusters: int) -> None:
    """or of nested steps is a step again, so logistic regression is exact.

    the sqqnn classifier fits the steps by least squares, which cannot be exact
    at the edges of a staircase, so only the probabilistic base is checked.
    """
    features, targets = staircase(7)
    model = Homer(LogisticRegression(max_iter=500), n_clusters=clusters)
    model.set_params(random_state=0)
    assert_array_equal(model.fit(features, targets).predict(features), targets)
    assert len(model.nodes_) > 1


def test_unreached_leaves_predict_absent() -> None:
    """when no branch is predicted present, every label is absent."""
    features, targets = twins(200, seed=1)
    model = Homer(n_clusters=2, random_state=0).fit(features, targets)
    below = np.array([[-1.0, -1.0], [-0.7, -1.4]])
    assert_array_equal(model.predict(below), np.zeros((2, 6)))
    only_first = np.array([[1.0, -1.0]])
    assert_array_equal(model.predict(only_first), [[1, 0, 1, 0, 1, 0]])


def test_constant_labels_do_not_crash() -> None:
    """all zero and all one columns are handled in the tree."""
    features, targets = separable(60, 3, seed=3)
    targets = np.column_stack([targets, np.zeros(60), np.ones(60)]).astype(np.int64)
    for learner in (None, LogisticRegression()):
        model = Homer(learner, n_clusters=2, random_state=0)
        predictions = model.fit(features, targets).predict(features)
        assert_array_equal(predictions[:, 3], np.zeros(60))
        assert predictions[:, 4].all()


def test_single_label_matrix_works() -> None:
    """one label is a tree with one leaf."""
    features, targets = separable(40, 1, seed=4)
    assert Homer().fit(features, targets).predict(features).shape == (40, 1)


def test_reproducible_with_a_random_state() -> None:
    """equal seeds give equal trees and predictions."""
    features, targets = correlated(120, seed=5)
    first = Homer(n_clusters=2, random_state=3).fit(features, targets)
    second = Homer(n_clusters=2, random_state=3).fit(features, targets)
    assert first.nodes_ == second.nodes_
    assert_array_equal(first.predict(features), second.predict(features))


def test_parameters_are_cloned_not_shared() -> None:
    """the given learner stays unfitted and the model can be cloned."""
    features, targets = correlated(80, seed=6)
    learner = SqqnnClassifier(degree=2)
    model = Homer(learner, n_clusters=2, random_state=0).fit(features, targets)
    assert not hasattr(learner, "pipeline_")
    copy = clone(model)
    assert copy.get_params()["n_clusters"] == 2
    assert copy.get_params()["estimator__degree"] == 2
    assert not hasattr(copy, "nodes_")


def test_invalid_input_is_rejected() -> None:
    """bad targets, learners and cluster counts raise clear errors."""
    features, targets = separable(20, 4, seed=7)
    with pytest.raises(ValueError, match="binary indicator matrix"):
        Homer().fit(features, targets[:, 0])
    with pytest.raises(ValueError, match="only the values 0 and 1"):
        Homer().fit(features, targets - 1)
    with pytest.raises(TypeError, match="needs predict_proba"):
        Homer(LinearSVC()).fit(features, targets)
    for bad in (1, 0, -3):
        with pytest.raises(ValueError, match="n_clusters must be at least 2"):
            Homer(n_clusters=bad).fit(features, targets)
    for bad_type in (2.5, "3", True):
        with pytest.raises(TypeError, match="n_clusters must be an integer"):
            Homer(n_clusters=bad_type).fit(features, targets)  # type: ignore[arg-type]
    with pytest.raises(NotFittedError):
        Homer().predict(features)
    model = Homer().fit(features, targets)
    with pytest.raises(ValueError, match="features"):
        model.predict(features[:, :1])


@settings(deadline=None, max_examples=20)
@given(
    targets=indicator_matrices(),
    seed=st.integers(0, 1000),
    clusters=st.integers(2, 4),
)
def test_random_indicator_matrices_give_valid_predictions(
    targets: IndicatorArray, seed: int, clusters: int
) -> None:
    """any indicator matrix, constant columns included, fits and predicts."""
    features = features_for(targets, seed)
    model = Homer(n_clusters=clusters, random_state=seed).fit(features, targets)
    predictions = model.predict(features)
    assert predictions.shape == targets.shape
    assert predictions.dtype == np.int64
    assert set(np.unique(predictions)) <= {0, 1}
    constant_zero = targets.max(axis=0) == 0
    assert not predictions[:, constant_zero].any()


@settings(deadline=None, max_examples=15)
@given(targets=indicator_matrices(), seed=st.integers(0, 1000))
def test_one_leaf_tree_equals_relevance_on_random_matrices(
    targets: IndicatorArray, seed: int
) -> None:
    """with n_clusters at least the label count the tree matches binary relevance."""
    features = features_for(targets, seed)
    clusters = max(2, targets.shape[1])
    tree = Homer(n_clusters=clusters, random_state=seed).fit(features, targets)
    flat = BinaryRelevance().fit(features, targets)
    assert_array_equal(tree.predict(features), flat.predict(features))
