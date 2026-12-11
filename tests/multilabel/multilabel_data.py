# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""data builders and strategies shared by the multilabel tests."""

from typing import Any, Self

import numpy as np
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import make_multilabel_classification

from sqqnn._typing import FloatArray
from sqqnn.multilabel._validation import IndicatorArray

MAX_SAMPLES = 24
MAX_LABELS = 6


class FixedProbability(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """binary learner that gives every sample one fixed positive probability.

    it lets a test place a probability exactly on a threshold, which no
    fitted model does on purpose. the label it predicts is the positive one
    only when the probability is above one half.
    """

    def __init__(self, probability: float = 0.5) -> None:
        self.probability = probability

    def fit(self, X: Any, y: Any) -> Self:
        """remember the two classes and ignore the data."""
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X: Any) -> IndicatorArray:
        """predict the positive class for all samples or for none."""
        return np.full(len(X), int(self.probability > 0.5), dtype=np.int64)

    def predict_proba(self, X: Any) -> FloatArray:
        """give the fixed probability to the positive class of every sample."""
        positive = np.full(len(X), self.probability, dtype=np.float64)
        return np.column_stack([1.0 - positive, positive])


def separable(
    n_samples: int, n_labels: int, seed: int
) -> tuple[FloatArray, IndicatorArray]:
    """features whose sign decides each label, with a clear margin.

    label j is present exactly when feature j is positive, and no feature is
    closer than a half to zero, so a linear model can reproduce every label.
    """
    rng = np.random.default_rng(seed)
    magnitude = rng.uniform(0.5, 1.5, size=(n_samples, n_labels))
    sign = rng.choice([-1.0, 1.0], size=(n_samples, n_labels))
    features = magnitude * sign
    return features.astype(np.float64), (features > 0).astype(np.int64)


def staircase(n_labels: int) -> tuple[FloatArray, IndicatorArray]:
    """one feature with a step for every label, so meta labels stay separable.

    label j is present when the feature is above j. every level between two
    steps is repeated, so nothing sits on a boundary. the or of any group of
    labels is again a single threshold, which linear learners can fit.
    """
    levels = np.arange(n_labels + 1) + 0.5
    feature = np.repeat(levels, 20)
    features = np.column_stack([feature, np.zeros_like(feature)])
    steps = np.arange(n_labels)
    return features, (feature[:, None] > steps[None, :]).astype(np.int64)


def twins(n_samples: int, seed: int) -> tuple[FloatArray, IndicatorArray]:
    """six labels that are three copies of each of two separable labels.

    labels 0, 2 and 4 follow the first feature and labels 1, 3 and 5 follow the
    second, so a tree over the label vectors splits the two groups, and the or
    of a group equals each of its labels.
    """
    features, base = separable(n_samples, 2, seed)
    return features, base[:, [0, 1, 0, 1, 0, 1]]


def correlated(n_samples: int, seed: int) -> tuple[FloatArray, IndicatorArray]:
    """a small noisy multilabel problem from scikit-learn."""
    features, targets = make_multilabel_classification(
        n_samples=n_samples,
        n_features=8,
        n_classes=5,
        n_labels=2,
        random_state=seed,
    )
    return features.astype(np.float64), targets.astype(np.int64)


@st.composite
def indicator_matrices(draw: st.DrawFn) -> IndicatorArray:
    """draw an indicator matrix where some columns may be constant.

    each column is all zero, all one or random, so constant and all zero
    columns appear often.
    """
    n_samples = draw(st.integers(4, MAX_SAMPLES))
    n_labels = draw(st.integers(1, MAX_LABELS))
    columns = []
    for _ in range(n_labels):
        kind = draw(st.sampled_from(["zero", "one", "random"]))
        if kind == "random":
            column = draw(arrays(np.int64, n_samples, elements=st.integers(0, 1)))
        else:
            column = np.full(n_samples, int(kind == "one"), dtype=np.int64)
        columns.append(column)
    return np.column_stack(columns)


def features_for(targets: IndicatorArray, seed: int) -> FloatArray:
    """random features with one row per sample of the targets."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(len(targets), 3))
