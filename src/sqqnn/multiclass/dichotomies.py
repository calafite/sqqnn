# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""ensembles of nested dichotomies.

references: Frank and Kramer, "ensembles of nested dichotomies for multi-class
problems", international conference on machine learning 2004,
https://doi.org/10.1145/1015330.1015363. the class balanced variant and the
caching of repeated models are described in Dong, Frank and Kramer, "ensembles
of balanced nested dichotomies for multi-class problems", european conference
on principles and practice of knowledge discovery in databases 2005,
https://doi.org/10.1007/11564126_13.

how it works: a nested dichotomy is a binary tree over the classes. the root
holds every class and each internal node splits its classes into a left and a
right group. one binary classifier per internal node is trained to tell the
right group from the left group, using only the samples of the classes of that
node. the probability of a class is the product of the branch probabilities
along the path from the root to its leaf, so the probabilities of all classes
sum to one by construction. an ensemble averages the probabilities of several
random trees. with the balanced option every split puts half of the classes
on each side, which keeps the trees shallow.

cost: a tree over K classes has K - 1 internal nodes, so K - 1 binary models,
and each one sees only the samples of its own classes. an ensemble of T trees
trains at most T * (K - 1) models. a model for the same two groups of classes
is shared between trees, so repeated splits are fitted and evaluated once.
predicting evaluates every distinct model once on every sample.

the random cut is simpler than the uniform sampling over all trees of the
original paper: classes are shuffled and cut at a uniformly drawn size.
for three classes both give each tree shape the same chance.

compatibility with the closed form sqqnn: each node model is the paper
classifier on a relabelled subset of the samples. the probability of the right
group is the probability of the second basis state, which is one half of one
plus the expectation value. only the relabelling and the classical product and
average of probabilities are added.

a single class in the labels raises a value error before any fitting.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from sqqnn._random import RandomState, make_rng
from sqqnn._typing import FloatArray, LabelArray
from sqqnn.multiclass._validation import (
    check_labels,
    default_estimator,
    positive_probability,
)

__all__ = [
    "DichotomyTree",
    "NestedDichotomies",
    "Split",
    "class_probabilities",
    "random_tree",
]

MIN_CLASSES = 2
LEAF = -1
NO_PARENT = -1
ROOT = 0
LEFT_SIDE = 0
RIGHT_SIDE = 1


@dataclass(frozen=True)
class Split:
    """one internal node of a dichotomy: two disjoint groups of class indices.

    the groups are sorted and not empty, and the left group holds the smallest
    class index. two splits with the same groups are equal, which lets trees
    share the model of a repeated split.
    """

    left: tuple[int, ...]
    right: tuple[int, ...]


@dataclass(frozen=True)
class DichotomyTree:
    """a binary tree over the classes, stored as flat tuples.

    invariants: the splits come in depth first order and the root is index
    zero. children holds for every split the index of the split below its left
    group and below its right group, or the leaf marker when that group is a
    single class. a tree over K classes has K - 1 splits.
    """

    splits: tuple[Split, ...]
    children: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        """check that every split has its pair of children."""
        assert len(self.splits) == len(self.children), "children must match splits"
        assert len(self.splits) >= 1, "a tree needs at least one split"


def _random_partition(
    members: tuple[int, ...], balanced: bool, rng: np.random.Generator
) -> Split:
    """split a group of classes into two non empty groups.

    algorithm: shuffle the classes, then cut after a random position. the
    balanced option cuts in the middle, so the group sizes differ by at most
    one. the class balanced variant of Dong, Frank and Kramer is this one.
    the group with the smallest class index goes left, so the same pair of
    groups always gives the same split, whatever the shuffle did.

    params: sorted class indices, at least two of them, the balance option and
    the generator that supplies the randomness.
    returns: the split with both groups sorted.
    """
    shuffled = np.asarray(members)[rng.permutation(len(members))]
    cut = len(members) // 2 if balanced else int(rng.integers(1, len(members)))
    first = tuple(sorted(int(item) for item in shuffled[:cut]))
    second = tuple(sorted(int(item) for item in shuffled[cut:]))
    if first[0] < second[0]:
        return Split(first, second)
    return Split(second, first)


def random_tree(
    n_classes: int, balanced: bool, rng: np.random.Generator
) -> DichotomyTree:
    """draw a random nested dichotomy over the classes zero to n_classes - 1.

    algorithm: an explicit stack holds the groups that still need a split,
    with the parent and side they hang from. popping a group of one class
    ends a branch, otherwise the group is split and both halves are pushed.
    the left half is pushed last so it is handled first. no recursion is used,
    so the depth is not limited by the call stack.

    params: number of classes, at least two, the balance option and the
    generator for the random choices.
    returns: a tree with n_classes - 1 splits.
    raises: ValueError when there are fewer than two classes.
    """
    if n_classes < MIN_CLASSES:
        raise ValueError(f"a dichotomy needs at least 2 classes, got {n_classes}")
    splits: list[Split] = []
    children: list[list[int]] = []
    stack = [(tuple(range(n_classes)), NO_PARENT, LEFT_SIDE)]
    while stack:
        members, parent, side = stack.pop()
        if len(members) == 1:
            continue
        index = len(splits)
        if parent != NO_PARENT:
            children[parent][side] = index
        split = _random_partition(members, balanced, rng)
        splits.append(split)
        children.append([LEAF, LEAF])
        stack.append((split.right, index, RIGHT_SIDE))
        stack.append((split.left, index, LEFT_SIDE))
    frozen = tuple((pair[LEFT_SIDE], pair[RIGHT_SIDE]) for pair in children)
    return DichotomyTree(tuple(splits), frozen)


def class_probabilities(
    tree: DichotomyTree, right_probabilities: Sequence[FloatArray], n_classes: int
) -> FloatArray:
    """combine the node probabilities of one tree into class probabilities.

    invariants: at every split the left and right shares add up to what
    reached the split, so every row of the result sums to one.

    algorithm: an explicit stack carries, for each split, the probability that
    a sample reaches it. the share that goes right is that probability times
    the probability of the right group, and the rest goes left. a share that
    reaches a single class group is stored as the probability of that class.

    params: the tree, for every split the probability of its right group for
    every sample, and the number of classes.
    returns: array of shape (n_samples, n_classes).
    """
    n_samples = len(right_probabilities[ROOT])
    result = np.zeros((n_samples, n_classes))
    stack = [(ROOT, np.ones(n_samples))]
    while stack:
        index, reach = stack.pop()
        split = tree.splits[index]
        right = right_probabilities[index]
        shares = ((split.left, reach * (1.0 - right)), (split.right, reach * right))
        for side, (members, share) in enumerate(shares):
            child = tree.children[index][side]
            if child == LEAF:
                result[:, members[0]] = share
            else:
                stack.append((child, share))
    return result


def _check_settings(n_estimators: int, balanced: bool) -> None:
    """validate the ensemble settings.

    raises: ValueError when the number of trees is not a positive integer or
    the balance option is not a boolean.
    """
    is_count = isinstance(n_estimators, int | np.integer)
    if not is_count or isinstance(n_estimators, bool) or n_estimators < 1:
        raise ValueError(f"n_estimators must be a positive integer, got {n_estimators}")
    if not isinstance(balanced, bool | np.bool_):
        raise ValueError(f"balanced must be a boolean, got {balanced}")


def _require_probabilities(learner: object) -> None:
    """require a learner that reports probabilities.

    the product along a path needs real probabilities, which a raw score does
    not give.

    raises: TypeError when the learner has no probability output.
    """
    if not hasattr(learner, "predict_proba"):
        name = type(learner).__name__
        raise TypeError(f"{name} needs predict_proba to build nested dichotomies")


def _fit_split(
    split: Split,
    learner: BaseEstimator,
    features: FloatArray,
    indices: NDArray[np.intp],
) -> BaseEstimator:
    """fit a copy of the learner on the samples of one split.

    only samples of the classes in the split are used. the right group is the
    positive class, so the probability of the second class is the probability
    of the right group.

    returns: the fitted copy.
    """
    selected = np.isin(indices, split.left + split.right)
    right = np.isin(indices[selected], split.right).astype(np.intp)
    return clone(learner).fit(features[selected], right)


def _fit_models(
    trees: Sequence[DichotomyTree],
    learner: BaseEstimator,
    features: FloatArray,
    indices: NDArray[np.intp],
) -> dict[Split, BaseEstimator]:
    """fit one model per distinct split over all trees.

    a split that appears in several trees is fitted once, which is exact for
    learners that give the same model for the same data.

    returns: dictionary from split to its fitted model.
    """
    models: dict[Split, BaseEstimator] = {}
    for tree in trees:
        for split in tree.splits:
            if split not in models:
                models[split] = _fit_split(split, learner, features, indices)
    return models


class NestedDichotomies(ClassifierMixin, BaseEstimator):
    """ensemble of random nested dichotomies over a binary learner.

    params: estimator is a binary classifier with predict_proba, or none for
    the default sqqnn classifier. n_estimators is the number of trees, balanced
    asks for splits with half of the classes on each side, and random_state
    seeds the choice of the trees.
    fitted attributes: classes_ with the original labels, trees_ with one tree
    per ensemble member, models_ with the model of each distinct split, and
    n_features_in_.
    thread safety: fitted models are read only, so prediction may run in
    several threads. fitting is not thread safe.
    """

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        n_estimators: int = 10,
        balanced: bool = False,
        random_state: RandomState = None,
    ) -> None:
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.balanced = balanced
        self.random_state = random_state

    def fit(self, X: FloatArray, y: LabelArray) -> Self:
        """draw the trees and fit the node models.

        params: feature matrix and class labels of any sortable type.
        returns: the fitted estimator. equal seeds give equal trees.
        raises: ValueError on invalid settings, invalid data or a single
        class, TypeError when the learner cannot be used.
        """
        _check_settings(self.n_estimators, self.balanced)
        learner = default_estimator(self.estimator)
        _require_probabilities(learner)
        features, labels = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(labels)
        classes, indices = check_labels(labels)
        rng = make_rng(self.random_state)
        trees = tuple(
            random_tree(len(classes), bool(self.balanced), rng)
            for _ in range(int(self.n_estimators))
        )
        self.models_ = _fit_models(trees, learner, features, indices)
        self.trees_ = trees
        self.classes_ = classes
        return self

    def predict_proba(self, X: FloatArray) -> FloatArray:
        """average the class probabilities of the trees.

        every model is evaluated once, even when several trees share it.

        returns: shape (n_samples, n_classes), rows sum to one.
        raises: NotFittedError before fit, ValueError on invalid data.
        """
        check_is_fitted(self)
        features = validate_data(self, X, reset=False, dtype=np.float64)
        right = {
            split: np.clip(positive_probability(model, features), 0.0, 1.0)
            for split, model in self.models_.items()
        }
        total = np.zeros((len(features), len(self.classes_)))
        for tree in self.trees_:
            per_split = [right[split] for split in tree.splits]
            total += class_probabilities(tree, per_split, len(self.classes_))
        return np.asarray(total / len(self.trees_))

    def predict(self, X: FloatArray) -> LabelArray:
        """predict the most probable class, lowest index on ties."""
        winners = np.argmax(self.predict_proba(X), axis=1)
        labels: LabelArray = self.classes_[winners]
        return labels
