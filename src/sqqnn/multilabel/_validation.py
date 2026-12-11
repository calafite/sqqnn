# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""shared checks for the multilabel reductions.

a multilabel target is a binary indicator matrix with one row per sample and
one column per label. the checks here keep the rules for that matrix, for the
learner and for the small integer parameters the same in every reduction.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import issparse
from sklearn.base import BaseEstimator

from sqqnn.multiclass._validation import default_estimator

__all__ = [
    "IndicatorArray",
    "check_count",
    "check_indicator",
    "multilabel_tags",
    "resolve_learner",
]

IndicatorArray = NDArray[np.int64]

INDICATOR_VALUES = (0, 1)
NUMERIC_KINDS = "biuf"
MATRIX_DIMENSIONS = 2


def check_indicator(targets: Any) -> IndicatorArray:
    """validate a binary indicator matrix and return it as integers.

    invariants: the result has shape (n_samples, n_labels) with both sizes at
    least one, holds only zeros and ones, and is a new array, so the input is
    never changed. boolean and floating point matrices are accepted when their
    values are zero or one. a sparse matrix is converted to a dense one.

    params: the target matrix, as an array like or a scipy sparse matrix.
    returns: the matrix with dtype int64.
    raises: ValueError when the matrix is not two dimensional, is empty, is
    not numeric, or holds a value other than zero and one, including nan.
    """
    dense = targets.toarray() if issparse(targets) else targets
    array = np.asarray(dense)
    if array.ndim != MATRIX_DIMENSIONS:
        raise ValueError(
            "y must be a binary indicator matrix of shape (n_samples, n_labels), "
            f"got an array with {array.ndim} dimensions"
        )
    if 0 in array.shape:
        raise ValueError(f"y must not be empty, got shape {array.shape}")
    if array.dtype.kind not in NUMERIC_KINDS:
        raise ValueError(f"y must be numeric or boolean, got dtype {array.dtype}")
    if not np.isin(array, INDICATOR_VALUES).all():
        raise ValueError("y must hold only the values 0 and 1")
    return array.astype(np.int64, copy=True)


def resolve_learner(estimator: BaseEstimator | None) -> BaseEstimator:
    """resolve the learner parameter of a multilabel reduction.

    a missing learner means the sqqnn classifier. every reduction averages or
    thresholds probabilities, so the learner must offer predict_proba, which
    is stricter than the multiclass reductions.

    params: a binary classifier or none.
    returns: the learner, unchanged and unfitted.
    raises: TypeError when the learner is not a classifier or has no
    predict_proba.
    """
    learner = default_estimator(estimator)
    if not hasattr(learner, "predict_proba"):
        raise TypeError(
            f"{type(learner).__name__} needs predict_proba to be used for "
            "multilabel reductions"
        )
    return learner


def check_count(value: object, name: str, minimum: int) -> int:
    """validate an integer parameter with a lower bound.

    params: the value, the parameter name for the message and the smallest
    accepted value.
    returns: the value as a plain integer.
    raises: TypeError when the value is not an integer, booleans included, and
    a value error when it is below the minimum.
    """
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    count = int(value)
    if count < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {count}")
    return count


def multilabel_tags(tags: Any) -> Any:
    """mark scikit-learn estimator tags as those of a multilabel classifier.

    the estimators take several binary targets at once, never one multiclass
    target, which steers the generic estimator checks.

    params: the tags of the estimator, changed in place.
    returns: the same tags object.
    """
    tags.classifier_tags.multi_class = False
    tags.classifier_tags.multi_label = True
    tags.target_tags.single_output = False
    tags.target_tags.multi_output = True
    return tags
