# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""shared data and stub learners for the pairwise reduction tests."""

from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import load_digits, load_iris, make_blobs
from sklearn.linear_model import LogisticRegression

from sqqnn._typing import FloatArray, LabelArray
from sqqnn.multiclass.hybrid import HybridOvaOvo
from sqqnn.multiclass.pairwise import DecisionDag, OneVsOne, PairwiseCoupling

REDUCTIONS = (OneVsOne, PairwiseCoupling, DecisionDag, HybridOvaOvo)


def blobs(n_classes: int, seed: int = 0) -> tuple[FloatArray, LabelArray]:
    """well separated gaussian blobs with integer labels."""
    features, labels = make_blobs(
        n_samples=20 * n_classes, centers=n_classes, cluster_std=0.5, random_state=seed
    )
    return features, labels


def ring(n_classes: int, seed: int = 0) -> tuple[FloatArray, LabelArray]:
    """blobs on a circle, where every class is separable from the rest."""
    angles = 2.0 * np.pi * np.arange(n_classes) / n_classes
    centers = 6.0 * np.column_stack([np.cos(angles), np.sin(angles)])
    features, labels = make_blobs(
        n_samples=20 * n_classes, centers=centers, cluster_std=0.4, random_state=seed
    )
    return features, labels


def iris() -> tuple[FloatArray, LabelArray]:
    """the iris data as arrays."""
    features, labels = load_iris(return_X_y=True)
    return np.asarray(features), np.asarray(labels)


def digits() -> tuple[FloatArray, LabelArray]:
    """the digits data as arrays."""
    features, labels = load_digits(return_X_y=True)
    return np.asarray(features), np.asarray(labels)


class CountingLogistic(LogisticRegression):  # type: ignore[misc]
    """logistic regression that counts the rows it is asked to score."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Self:
        """fit and reset the counter of scored rows."""
        super().fit(X, y, sample_weight)
        self.rows_scored_ = 0
        self.rows_trained_ = len(X)
        return self

    def predict_proba(self, X: Any) -> FloatArray:
        """score rows and count them."""
        self.rows_scored_ += len(X)
        probabilities: FloatArray = super().predict_proba(X)
        return probabilities


class ConstantLearner(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """binary learner that is undecided about every sample."""

    def fit(self, X: Any, y: Any) -> Self:
        """remember the classes."""
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X: Any) -> FloatArray:
        """give every class one half."""
        return np.full((len(X), 2), 0.5)

    def decision_function(self, X: Any) -> FloatArray:
        """give a zero score."""
        return np.zeros(len(X))


class CentroidLearner(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """binary learner that scores by closeness to its positive class.

    the decision function ranks samples, while the probabilities are always one
    half, so the learner tells classes apart only through the raw score and
    leaves every pair undecided.
    """

    def fit(self, X: Any, y: Any) -> Self:
        """remember the classes and the mean of the positive class."""
        self.classes_ = np.unique(y)
        self.centroid_ = X[y == self.classes_[-1]].mean(axis=0)
        return self

    def decision_function(self, X: Any) -> FloatArray:
        """give the negative distance to the positive class mean."""
        return np.asarray(-np.linalg.norm(X - self.centroid_, axis=1))

    def predict_proba(self, X: Any) -> FloatArray:
        """give every class one half."""
        return np.full((len(X), 2), 0.5)
