# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""shared checks and helpers for the multiclass reductions.

every reduction splits a multiclass problem into binary problems, fits one
binary classifier per problem, and combines their outputs. the helpers here
keep the rules for the default learner, the accepted learners, label handling
and the two kinds of confidence the same everywhere.

confidence conventions used by the reductions:

- argmax style decoders read the raw score from decision_function. for the
  sqqnn classifier that is the pre-activation, which never saturates.
- sum and probability decoders read the probability of the second class from
  predict_proba, clipped away from zero and one before logs or ratios.
- raw scores are never summed across models, because scores of different
  models are not on a common scale.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.utils.validation import column_or_1d

from sqqnn._typing import FloatArray, LabelArray
from sqqnn.neuron.classifier import SqqnnClassifier

__all__ = [
    "PROBABILITY_FLOOR",
    "check_binary_learner",
    "check_labels",
    "clip_probabilities",
    "default_estimator",
    "positive_probability",
    "raw_score",
]

PROBABILITY_FLOOR = 1e-7
MIN_CLASSES = 2


def default_estimator(estimator: BaseEstimator | None) -> BaseEstimator:
    """resolve the learner parameter of a reduction.

    a missing learner means the sqqnn classifier with its default settings.
    a given learner is returned as it is, so reductions store parameters
    verbatim and clone them only when they fit.

    params: a binary classifier or none.
    returns: the learner to use.
    raises: TypeError when the learner cannot be used, see check_binary_learner.
    """
    learner = SqqnnClassifier() if estimator is None else estimator
    check_binary_learner(learner)
    return learner


def check_binary_learner(estimator: object) -> None:
    """require a scikit-learn style binary classifier.

    the learner needs fit and at least one confidence method, either
    predict_proba or decision_function.

    raises: TypeError naming the missing capability.
    """
    if not hasattr(estimator, "fit") or not hasattr(estimator, "get_params"):
        name = type(estimator).__name__
        raise TypeError(f"estimator must be a scikit-learn classifier, got {name}")
    has_proba = hasattr(estimator, "predict_proba")
    has_scores = hasattr(estimator, "decision_function")
    if not (has_proba or has_scores):
        raise TypeError(
            f"{type(estimator).__name__} needs predict_proba or decision_function"
        )


def check_labels(labels: Any) -> tuple[LabelArray, NDArray[np.intp]]:
    """validate class labels and encode them as indices.

    invariants: the returned indices point into the sorted classes, so the
    class of sample i is classes[indices[i]], and every class occurs.

    params: one dimensional labels of any sortable type, including strings.
    returns: the sorted distinct classes and one index per sample.
    raises: ValueError when the labels are not one dimensional or hold fewer
    than two classes.
    """
    column = column_or_1d(labels, warn=True)
    classes, indices = np.unique(column, return_inverse=True)
    if len(classes) < MIN_CLASSES:
        raise ValueError(
            f"need at least {MIN_CLASSES} classes to reduce a multiclass problem, "
            f"y has {len(classes)} class: {classes[0]}"
        )
    return classes, np.asarray(indices, dtype=np.intp)


def clip_probabilities(probabilities: FloatArray) -> FloatArray:
    """clip probabilities into the open interval used for logs and ratios."""
    return np.asarray(
        np.clip(probabilities, PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
    )


def positive_probability(estimator: Any, features: FloatArray) -> FloatArray:
    """read the probability of the second class from a fitted learner.

    for the sqqnn classifier this is the probability of measuring the first
    basis state, and two times it minus one is the expectation value.

    returns: shape (n_samples,), not clipped.
    """
    probabilities = np.asarray(estimator.predict_proba(features), dtype=np.float64)
    return np.asarray(probabilities[:, 1])


def raw_score(estimator: Any, features: FloatArray) -> FloatArray:
    """read the raw confidence for the second class from a fitted learner.

    the decision function is used when the learner has one. otherwise the
    probability of the second class stands in, which is monotone in the score
    but can tie where the probability saturates.

    returns: shape (n_samples,).
    """
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(features), dtype=np.float64)
    return positive_probability(estimator, features)
