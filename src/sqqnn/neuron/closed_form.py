# author: Walter Linhares
# created: 2026-08-05
# modified: 2026-12-11
"""closed form single-qubit neuron.

a single qubit circuit with the paper reduction compiles to one rotation by
the angle arccos(tanh(z)), where z is a weighted sum of the design columns.
the expectation value of the measurement is then tanh(z). this is a linear
model followed by a tanh activation, so the weights follow from linear least
squares on the inverse activation of the targets.

targets must lie in the interval minus one to one. values at the very border
are clipped by a tiny epsilon before the inverse activation, because the
inverse of tanh is infinite there.

the design matrix is expected to carry its own bias column, as produced by
the basis expansion. no scaling or intercept is added here.
"""

from typing import Self

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from sqqnn._typing import FloatArray

__all__ = ["LlsNeuron"]


def _check_settings(epsilon: float, l2_penalty: float) -> None:
    """validate the numeric settings.

    raises: ValueError when the clip distance leaves the open interval zero to
    one, when the clipped border would round to one, or when the penalty is
    negative.
    """
    if not 0.0 < epsilon < 1.0:
        raise ValueError(f"epsilon must be between 0 and 1, got {epsilon}")
    if 1.0 - epsilon >= 1.0:
        raise ValueError(f"epsilon {epsilon} is too small to clip the targets")
    if l2_penalty < 0.0:
        raise ValueError(f"l2_penalty must not be negative, got {l2_penalty}")


def _check_targets(targets: FloatArray) -> None:
    """require every target to lie between minus one and one.

    raises: ValueError naming the offending range.
    """
    if targets.size and (targets.min() < -1.0 or targets.max() > 1.0):
        raise ValueError(
            "targets must lie in [-1, 1], got range "
            f"[{targets.min():.6g}, {targets.max():.6g}]"
        )


def _solve_weights(
    design: FloatArray, linear_targets: FloatArray, l2_penalty: float
) -> FloatArray:
    """solve the least squares problem for one or many target columns.

    algorithm: without a penalty the minimum norm solution through the
    pseudo inverse, which also handles rank deficient designs. with a penalty
    the ridge normal equations are solved directly.

    returns: weights with one row per design column.
    """
    if l2_penalty == 0.0:
        return np.asarray(np.linalg.pinv(design) @ linear_targets)
    width = design.shape[1]
    gram = design.T @ design + l2_penalty * np.eye(width)
    return np.asarray(np.linalg.solve(gram, design.T @ linear_targets))


class LlsNeuron(RegressorMixin, BaseEstimator):
    """linear least squares neuron with a tanh activation.

    it handles one or many target columns. several columns are independent
    problems solved together, which is how one-vs-rest indicators are fitted.

    params: epsilon is the distance by which targets are clipped away from the
    border, l2_penalty is the ridge penalty and zero means plain least squares.
    fitted attributes: coef_ and n_features_in_. coef_ has shape (n_features,)
    for one dimensional targets and (n_targets, n_features) for a target matrix,
    like the linear models of scikit-learn.
    """

    coef_: FloatArray

    def __init__(self, epsilon: float = 1e-16, l2_penalty: float = 0.0) -> None:
        self.epsilon = epsilon
        self.l2_penalty = l2_penalty

    def fit(self, X: FloatArray, y: FloatArray) -> Self:
        """fit the weights.

        params: design matrix including its bias column, and targets in
        minus one to one with shape (n_samples,) or (n_samples, n_targets).
        raises: ValueError on invalid settings, data or targets outside the
        interval.
        """
        _check_settings(self.epsilon, self.l2_penalty)
        design, targets = validate_data(
            self, X, y, multi_output=True, y_numeric=True, dtype=np.float64
        )
        _check_targets(targets)
        limit = 1.0 - self.epsilon
        linear_targets = np.arctanh(np.clip(targets, -limit, limit))
        weights = _solve_weights(design, linear_targets, self.l2_penalty)
        self.coef_ = weights.T if weights.ndim > 1 else weights
        return self

    def activation(self, X: FloatArray) -> FloatArray:
        """compute the pre-activation z, the weighted sum of the design columns.

        returns: shape (n_samples,) or (n_samples, n_targets) like the fitted
        targets.
        raises: NotFittedError before fit, ValueError on invalid data.
        """
        check_is_fitted(self)
        design = validate_data(self, X, reset=False, dtype=np.float64)
        return np.asarray(design @ self.coef_.T)

    def predict(self, X: FloatArray) -> FloatArray:
        """predict the expectation value, which is tanh of the pre-activation."""
        return np.asarray(np.tanh(self.activation(X)))
