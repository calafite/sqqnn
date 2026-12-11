# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""the one fitted structure shared by every pairwise reduction.

a problem with K classes has K times K minus one over two class pairs. for each
pair of class indices i below j there is one binary model, trained only on the
samples of those two classes, with class i as the positive class. the models
sit in lexicographic pair order. the one versus one vote, the pairwise
coupling, the decision dag and the hybrid reduction all fit exactly this
structure, and differ only in how the pair outputs are combined. so fitting,
input checks and the evaluation of pair models live here, once.

the pair models are binary classifiers fitted on integer targets, so the
positive class of a model is its second class and its probability column is
the probability of the first class of the pair.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from sqqnn._typing import FloatArray, LabelArray
from sqqnn.multiclass._validation import (
    check_labels,
    default_estimator,
    positive_probability,
)

__all__ = [
    "NEUTRAL_PROBABILITY",
    "PairLayout",
    "PairwiseClassifier",
    "fit_pairs",
    "make_layout",
    "require_probabilities",
]

MIN_CLASSES = 2
NEUTRAL_PROBABILITY = 0.5


@dataclass(frozen=True, eq=False)
class PairLayout:
    """index tables of the class pairs of a problem.

    invariants: pair p joins classes first[p] and second[p] with first below
    second, pairs are in lexicographic order, and lookup maps a class pair back
    to its position.

    fields: the number of classes, the first and second class index of every
    pair, a square table from a class pair to its position, and a table with
    one row per pair that holds plus one at the first class and minus one at
    the second class.
    """

    n_classes: int
    first: NDArray[np.intp]
    second: NDArray[np.intp]
    lookup: NDArray[np.intp]
    signed: FloatArray

    @property
    def n_pairs(self) -> int:
        """number of class pairs."""
        return len(self.first)


def make_layout(n_classes: int) -> PairLayout:
    """build the pair tables for a number of classes.

    params: the number of classes, at least two.
    returns: the layout with n_classes times n_classes minus one over two pairs.
    """
    assert n_classes >= MIN_CLASSES, "a pair needs two classes"
    first, second = np.triu_indices(n_classes, k=1)
    positions = np.arange(len(first), dtype=np.intp)
    lookup = np.zeros((n_classes, n_classes), dtype=np.intp)
    lookup[first, second] = positions
    signed = np.zeros((len(first), n_classes), dtype=np.float64)
    signed[positions, first] = 1.0
    signed[positions, second] = -1.0
    return PairLayout(
        n_classes=n_classes,
        first=first.astype(np.intp),
        second=second.astype(np.intp),
        lookup=lookup,
        signed=signed,
    )


def require_probabilities(estimator: object) -> None:
    """require a learner that reports class probabilities.

    every pairwise decoder reads probabilities, so a learner with only a
    decision function is refused instead of being guessed at.

    raises: TypeError naming the learner.
    """
    if not hasattr(estimator, "predict_proba"):
        raise TypeError(
            f"{type(estimator).__name__} needs predict_proba for a pairwise reduction"
        )


def fit_pairs(
    learner: BaseEstimator,
    features: FloatArray,
    indices: NDArray[np.intp],
    layout: PairLayout,
) -> list[BaseEstimator]:
    """fit one clone of the learner for every class pair.

    each model sees only the samples of its two classes, with class one of the
    pair encoded as one and the other as zero. the learner itself is never
    fitted.

    params: an unfitted binary learner, the feature matrix, the class index of
    every sample, and the pair layout.
    returns: fitted models in pair order.
    raises: whatever the learner raises while fitting.
    """
    models: list[BaseEstimator] = []
    for lower, upper in zip(layout.first, layout.second, strict=True):
        keep = (indices == lower) | (indices == upper)
        targets = (indices[keep] == lower).astype(np.intp)
        model = clone(learner)
        model.fit(features[keep], targets)
        models.append(model)
    return models


class PairwiseClassifier(ClassifierMixin, BaseEstimator, ABC):
    """base of the pairwise reductions: fitting and pair evaluation.

    a subclass supplies how the pair outputs become a class index, and may add
    parameters and fitted state through the two hooks.

    params: a binary classifier with predict_proba, or none for the default
    sqqnn classifier. it is cloned once per pair and never fitted itself.
    fitted attributes: classes_ with the original labels, layout_ with the pair
    tables and estimators_ with the pair models.
    thread safety: fitting and predicting touch only the instance, so one
    fitted instance may predict from several threads.
    """

    def __init__(self, estimator: BaseEstimator | None = None) -> None:
        """store the learner as given, as scikit-learn requires."""
        self.estimator = estimator

    def _validate_parameters(self) -> None:
        """check the parameters of a subclass before any model is fitted.

        the base class has none, so it accepts everything.
        """

    def _fit_extra(
        self, learner: BaseEstimator, features: FloatArray, indices: NDArray[np.intp]
    ) -> None:
        """fit state a subclass needs on top of the pair models.

        the base class has none. params: the unfitted learner, the checked
        features and the class index of every sample.
        """

    @abstractmethod
    def _decode(self, features: FloatArray) -> NDArray[np.intp]:
        """turn checked features into one class index per sample."""

    def fit(self, X: FloatArray, y: LabelArray) -> Self:
        """fit one binary model for every pair of classes.

        params: feature matrix and class labels of any sortable type.
        returns: the fitted estimator.
        raises: ValueError for invalid data, invalid parameters or fewer than
        two classes, or TypeError for a learner without probabilities.
        """
        self._validate_parameters()
        features, labels = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(labels)
        learner = default_estimator(self.estimator)
        require_probabilities(learner)
        classes, indices = check_labels(labels)
        layout = make_layout(len(classes))
        self.classes_ = classes
        self.layout_ = layout
        self.estimators_ = fit_pairs(learner, features, indices, layout)
        self._fit_extra(learner, features, indices)
        return self

    def _check_features(self, X: Any) -> FloatArray:
        """validate features of a fitted estimator.

        raises: NotFittedError before fit, ValueError for the wrong shape.
        """
        check_is_fitted(self)
        checked: FloatArray = validate_data(self, X, reset=False, dtype=np.float64)
        return checked

    def _pair_probabilities(
        self, features: FloatArray, active: NDArray[np.bool_] | None = None
    ) -> FloatArray:
        """evaluate pair models on checked features.

        this is private because it trusts its caller to have validated the
        features. each model reports the probability that a sample belongs to
        the first class of its pair, given that it belongs to one of the two.
        entries that are not evaluated hold one half, which is the neutral
        value.

        params: the features, and optionally a boolean table with one row per
        sample and one column per pair that marks the evaluations to run. no
        table means every pair on every sample.
        returns: shape (n_samples, n_pairs), not clipped.
        """
        n_samples = len(features)
        probabilities = np.full((n_samples, self.layout_.n_pairs), NEUTRAL_PROBABILITY)
        for position, model in enumerate(self.estimators_):
            if active is None:
                probabilities[:, position] = positive_probability(model, features)
                continue
            rows = active[:, position]
            if rows.any():
                probabilities[rows, position] = positive_probability(
                    model, features[rows]
                )
        return probabilities

    def predict(self, X: FloatArray) -> LabelArray:
        """predict the original class labels.

        returns: shape (n_samples,), ties go to the lowest class index.
        raises: NotFittedError before fit, ValueError for the wrong shape.
        """
        features = self._check_features(X)
        labels: LabelArray = self.classes_[self._decode(features)]
        return labels
