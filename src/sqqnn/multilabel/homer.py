# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""HOMER: hierarchy of multilabel classifiers.

reference: Tsoumakas, Katakis and Vlahavas, "effective and efficient
multilabel classification in domains with large number of labels", ECML PKDD
workshop on mining multidimensional data, 2008,
http://lpis.csd.auth.gr/publications/tsoumakas-mmd08.pdf.

how it works: the labels are arranged in a tree. the root holds all labels. a
node with more labels than n_clusters is split into n_clusters children by
balanced k-means on the label vectors, the columns of the indicator matrix,
so labels that occur on the same samples end up together. a node with at most
n_clusters labels is a leaf. the meta label of a child is present on a sample
when any of its labels is. an inner node is a binary relevance model over the
meta labels of its children, and a leaf is a binary relevance model over its
own labels. every node except the root is trained only on the samples that
carry at least one of its labels. the root is trained on all samples, so that
it also learns when no label is present. a
prediction starts at the root and descends into every child whose meta label
is predicted present, and the labels of the reached leaves are the answer.
labels of unreached leaves are absent. a node that sees no training sample
predicts nothing.

balanced k-means: no maintained library implements it for HOMER, so it is
implemented in the balanced module on top of k-means++ seeding and an optimal
assignment solver. it keeps the child sizes within one of each other, with a
capacity of the ceiling of labels divided by n_clusters.

cost: the tree has fewer than 2L nodes for L labels. an inner node trains one
binary model per child and a leaf one per label, so fewer than 3L binary
models are trained in total, each on a subset of the samples. a prediction
evaluates only the models along the branches it visits.

compatibility with the closed form sqqnn: every node model is binary relevance
of paper classifiers on indicator targets, so only the choice of samples and
targets of each binary model changes. with n_clusters at least L the tree is
one leaf and the result equals binary relevance.

the tree is built with an explicit stack, so no recursion is used. the tree
nodes are frozen dataclasses kept in a tuple, and children refer to their
position in it. predictions are labels only, because the threshold acts at
every node and a single probability per label has no clean meaning.
"""

from dataclasses import dataclass
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted, validate_data

from sqqnn._random import SEED_LIMIT, RandomState, make_rng
from sqqnn._typing import FloatArray
from sqqnn.multilabel._balanced import balanced_kmeans
from sqqnn.multilabel._validation import (
    IndicatorArray,
    check_count,
    check_indicator,
    multilabel_tags,
    resolve_learner,
)
from sqqnn.multilabel.relevance import BinaryRelevance

__all__ = ["Homer", "HomerNode", "build_tree"]

MIN_CLUSTERS = 2
ROOT = 0


@dataclass(frozen=True)
class HomerNode:
    """one node of the label hierarchy.

    labels holds the sorted label indices below the node. children holds the
    positions of the child nodes in the tree tuple, and is empty for a leaf.
    """

    labels: tuple[int, ...]
    children: tuple[int, ...] = ()

    @property
    def is_leaf(self) -> bool:
        """tell whether the node has no children."""
        return not self.children


def partition(
    label_matrix: IndicatorArray,
    labels: tuple[int, ...],
    clusters: int,
    seed: int,
) -> tuple[tuple[int, ...], ...]:
    """split the labels of a node into balanced groups.

    purpose: group labels that occur on the same samples.
    algorithm: each label is a point whose coordinates are its values over all
    samples, and the points are clustered with balanced k-means.

    params: the indicator matrix, the sorted labels to split, the number of
    groups and a seed.
    returns: disjoint groups of sorted labels, ordered by their first label.
    """
    points = label_matrix[:, list(labels)].T.astype(np.float64)
    assignment = balanced_kmeans(points, clusters, seed)
    groups = [
        tuple(labels[position] for position in np.flatnonzero(assignment == cluster))
        for cluster in range(clusters)
    ]
    return tuple(sorted(groups))


def build_tree(
    label_matrix: IndicatorArray, clusters: int, rng: np.random.Generator
) -> tuple[HomerNode, ...]:
    """build the label hierarchy without recursion.

    invariants: the root is the first node and holds every label. a parent
    always comes before its children. every inner node has exactly
    clusters children with sizes that differ by at most one, and every leaf
    has at most clusters labels. the labels of the leaves partition all
    labels.
    algorithm: keep a stack of nodes still to split. pop a node, and when it
    has more labels than clusters, partition it and push the new children.

    params: the indicator matrix, the number of children per node, at least
    two, and a generator that supplies the seeds of the clustering.
    returns: the nodes in creation order.
    """
    assert clusters >= MIN_CLUSTERS, "a split needs at least two children"
    label_sets: list[tuple[int, ...]] = [tuple(range(label_matrix.shape[1]))]
    child_ids: list[list[int]] = [[]]
    stack = [ROOT]
    while stack:
        node_id = stack.pop()
        labels = label_sets[node_id]
        if len(labels) <= clusters:
            continue
        seed = int(rng.integers(SEED_LIMIT))
        for group in partition(label_matrix, labels, clusters, seed):
            label_sets.append(group)
            child_ids.append([])
            child_ids[node_id].append(len(label_sets) - 1)
            stack.append(len(label_sets) - 1)
    return tuple(
        HomerNode(labels, tuple(children))
        for labels, children in zip(label_sets, child_ids, strict=True)
    )


def training_rows(
    targets: IndicatorArray, node_id: int, nodes: tuple[HomerNode, ...]
) -> NDArray[np.intp]:
    """select the samples a node is trained on.

    the root takes all samples. any other node takes the samples that carry
    at least one of its labels.

    returns: sorted row positions, possibly empty.
    """
    if node_id == ROOT:
        return np.arange(len(targets))
    columns = list(nodes[node_id].labels)
    return np.flatnonzero(targets[:, columns].any(axis=1))


def node_targets(
    targets: IndicatorArray, node_id: int, nodes: tuple[HomerNode, ...]
) -> IndicatorArray:
    """build the indicator matrix a node model is trained on.

    a leaf learns its own labels. an inner node learns one meta label per
    child, present when any label of the child is present.

    params: the targets of the samples of the node, the node position and the
    tree.
    returns: shape (n_samples, n_slots), one column per label of a leaf or per
    child of an inner node.
    """
    node = nodes[node_id]
    if node.is_leaf:
        return targets[:, list(node.labels)]
    metas = [
        targets[:, list(nodes[child].labels)].any(axis=1) for child in node.children
    ]
    return np.column_stack(metas).astype(np.int64)


def fit_models(
    learner: BaseEstimator,
    features: FloatArray,
    targets: IndicatorArray,
    nodes: tuple[HomerNode, ...],
) -> list[BinaryRelevance | None]:
    """fit one binary relevance model per node.

    invariants: a node without training samples gets no model.

    params: unfitted learner, data and the tree.
    returns: one fitted model or none per node, in node order.
    """
    models: list[BinaryRelevance | None] = []
    for node_id in range(len(nodes)):
        rows = training_rows(targets, node_id, nodes)
        if len(rows) == 0:
            models.append(None)
            continue
        slots = node_targets(targets[rows], node_id, nodes)
        model = BinaryRelevance(clone(learner))
        models.append(model.fit(features[rows], slots))
    return models


class Homer(ClassifierMixin, BaseEstimator):
    """hierarchy of multilabel classifiers over a balanced label tree.

    params: estimator is any binary classifier with predict_proba and defaults
    to the sqqnn classifier. n_clusters is the number of children of a node,
    at least two, and also the largest number of labels in a leaf.
    random_state fixes the clustering.
    fitted attributes: nodes_, the tree as a tuple of HomerNode, models_, one
    fitted binary relevance model or none per node, n_labels_ and
    n_features_in_.
    """

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        n_clusters: int = 3,
        random_state: RandomState = None,
    ) -> None:
        self.estimator = estimator
        self.n_clusters = n_clusters
        self.random_state = random_state

    def __sklearn_tags__(self) -> Any:
        """declare the estimator as multilabel for the estimator checks."""
        return multilabel_tags(super().__sklearn_tags__())

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """build the label tree and fit the node models.

        params: features and a binary indicator matrix of shape
        (n_samples, n_labels).
        returns: the fitted estimator.
        raises: ValueError for a target that is not an indicator matrix or
        for n_clusters below two, TypeError for a learner without
        predict_proba or a cluster count that is not an integer.
        """
        features, raw = validate_data(self, X, y, multi_output=True)
        targets = check_indicator(raw)
        learner = resolve_learner(self.estimator)
        clusters = check_count(self.n_clusters, "n_clusters", MIN_CLUSTERS)
        rng = make_rng(self.random_state)
        self.n_labels_ = targets.shape[1]
        self.nodes_ = build_tree(targets, clusters, rng)
        self.models_ = fit_models(learner, features, targets, self.nodes_)
        return self

    def predict(self, X: ArrayLike) -> IndicatorArray:
        """predict the indicator matrix by descending the tree.

        algorithm: keep a stack of nodes with the samples that reached them.
        a leaf writes the predictions of its labels, and an inner node sends
        each sample on to every child whose meta label is predicted present.

        returns: shape (n_samples, n_labels) with dtype int64.
        """
        check_is_fitted(self)
        features = validate_data(self, X, reset=False)
        output = np.zeros((len(features), self.n_labels_), dtype=np.int64)
        stack = [(ROOT, np.arange(len(features)))]
        while stack:
            node_id, rows = stack.pop()
            model = self.models_[node_id]
            if model is None or len(rows) == 0:
                continue
            node = self.nodes_[node_id]
            decisions = model.predict(features[rows])
            if node.is_leaf:
                output[np.ix_(rows, list(node.labels))] = decisions
                continue
            for slot, child in enumerate(node.children):
                reached = rows[decisions[:, slot] == 1]
                stack.append((child, reached))
        return output
