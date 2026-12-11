# author: Walter Linhares
# created: 2026-08-05
# modified: 2026-12-11
"""gradient trained full single-qubit neuron for regression.

the full neuron has three angles that depend on the data, each a weighted sum
of the design matrix columns, and two free angles. its output is an
expectation value in the interval minus one to one, so the regression target
is scaled into that interval during training and scaled back afterwards.

unlike the closed form classifier there is no direct solution, so the weights
are trained by gradient descent on the mean squared error. the initial angles
are drawn uniformly from minus pi to pi.
"""

from dataclasses import dataclass
from typing import Self

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.validation import check_is_fitted, validate_data

from sqqnn._random import RandomState, make_rng
from sqqnn._typing import FloatArray
from sqqnn.features.basis import BasisType
from sqqnn.features.design import design_pipeline
from sqqnn.features.scaling import symmetric_scaler
from sqqnn.neuron.optimisers import Optimiser, OptimiserKind, make_optimiser
from sqqnn.neuron.projections import (
    compute_derivatives,
    compute_output,
    make_state,
)

__all__ = [
    "SqqnnRegressor",
    "VariationalParams",
    "initial_params",
    "loss_and_gradient",
    "model_output",
    "train_params",
]

SCALAR_COUNT = 2
WEIGHT_GROUPS = 3


@dataclass(frozen=True)
class VariationalParams:
    """all trainable values of the full neuron.

    alpha, beta and gamma are weight vectors with one entry per design column.
    theta and omega are single angles. the same container also holds a
    gradient, where each field is the derivative of the loss for that field.
    """

    alpha: FloatArray
    beta: FloatArray
    gamma: FloatArray
    theta: float
    omega: float

    def to_vector(self) -> FloatArray:
        """flatten into one vector: alpha, beta, gamma, theta, omega."""
        scalars = np.array([self.theta, self.omega])
        return np.concatenate([self.alpha, self.beta, self.gamma, scalars])

    @classmethod
    def from_vector(cls, vector: FloatArray) -> Self:
        """rebuild the parameters from a flat vector.

        invariants: the length is three times the number of design columns
        plus two.

        raises: ValueError when the length cannot be split that way.
        """
        remainder = len(vector) - SCALAR_COUNT
        if remainder < WEIGHT_GROUPS or remainder % WEIGHT_GROUPS != 0:
            raise ValueError(f"cannot split a vector of length {len(vector)}")
        width = remainder // WEIGHT_GROUPS
        return cls(
            alpha=vector[:width].copy(),
            beta=vector[width : 2 * width].copy(),
            gamma=vector[2 * width : 3 * width].copy(),
            theta=float(vector[3 * width]),
            omega=float(vector[3 * width + 1]),
        )


def model_output(params: VariationalParams, design: FloatArray) -> FloatArray:
    """compute the neuron expectation value for every design row."""
    state = make_state(
        design @ params.alpha,
        design @ params.beta,
        design @ params.gamma,
        params.theta,
        params.omega,
    )
    return compute_output(state)


def loss_and_gradient(
    params: VariationalParams, design: FloatArray, targets: FloatArray
) -> tuple[float, VariationalParams]:
    """compute the mean squared error and its gradient.

    algorithm: the residual of the output against the targets is multiplied by
    the derivative of the output for each angle. weight vectors sum that over
    samples through the design matrix, scalar angles sum it directly.

    params: current parameters, design matrix, targets in the output range.
    returns: the loss and a container with the gradient of every field.
    """
    state = make_state(
        design @ params.alpha,
        design @ params.beta,
        design @ params.gamma,
        params.theta,
        params.omega,
    )
    residual = compute_output(state) - targets
    loss = float(np.mean(residual**2))
    derivatives = compute_derivatives(state)
    factor = 2.0 / design.shape[0]
    gradient = VariationalParams(
        alpha=factor * (residual * derivatives.alpha) @ design,
        beta=factor * (residual * derivatives.beta) @ design,
        gamma=factor * (residual * derivatives.gamma) @ design,
        theta=float(factor * np.sum(residual * derivatives.theta)),
        omega=float(factor * np.sum(residual * derivatives.omega)),
    )
    return loss, gradient


def initial_params(width: int, rng: np.random.Generator) -> VariationalParams:
    """draw the starting angles uniformly from minus pi to pi.

    the draw order is alpha, beta, gamma, theta, omega, which keeps runs
    reproducible for a seeded generator.

    params: number of design columns and the generator to draw from.
    """
    alpha = rng.uniform(-np.pi, np.pi, size=width)
    beta = rng.uniform(-np.pi, np.pi, size=width)
    gamma = rng.uniform(-np.pi, np.pi, size=width)
    theta = float(rng.uniform(-np.pi, np.pi))
    omega = float(rng.uniform(-np.pi, np.pi))
    return VariationalParams(alpha, beta, gamma, theta, omega)


def train_params(
    design: FloatArray,
    targets: FloatArray,
    start: VariationalParams,
    optimiser: Optimiser,
    epochs: int,
) -> tuple[VariationalParams, FloatArray]:
    """run full batch gradient training for a fixed number of epochs.

    the recorded loss of an epoch is the loss before that epoch update, so the
    history has one entry per epoch and starts at the initial loss.

    params: design matrix, targets, starting parameters, optimiser, epochs.
    returns: the trained parameters and the loss history.
    """
    assert epochs >= 1, "epochs must be positive"
    vector = start.to_vector()
    history = np.empty(epochs)
    for epoch in range(epochs):
        params = VariationalParams.from_vector(vector)
        loss, gradient = loss_and_gradient(params, design, targets)
        history[epoch] = loss
        vector = optimiser.update(vector, gradient.to_vector())
    return VariationalParams.from_vector(vector), history


class SqqnnRegressor(RegressorMixin, BaseEstimator):
    """regressor built on the full single-qubit neuron.

    the target is scaled into the interval minus one to one, the neuron is
    trained there, and predictions are scaled back to the original range.

    params: degree and basis of the feature expansion, scale to scale the
    input features first, optimiser (adam or gd), learning_rate, l2_penalty,
    epochs, and random_state for the initial angles.
    fitted attributes: params_, loss_history_, design_pipeline_, target_scaler_
    and n_features_in_.
    """

    def __init__(
        self,
        degree: int = 1,
        basis: BasisType | str = "standard",
        scale: bool = False,
        optimiser: OptimiserKind | str = "adam",
        learning_rate: float = 0.1,
        l2_penalty: float = 0.0,
        epochs: int = 100,
        random_state: RandomState = None,
    ) -> None:
        self.degree = degree
        self.basis = basis
        self.scale = scale
        self.optimiser = optimiser
        self.learning_rate = learning_rate
        self.l2_penalty = l2_penalty
        self.epochs = epochs
        self.random_state = random_state

    def _check_epochs(self) -> None:
        """validate the number of epochs.

        raises: ValueError when it is smaller than one.
        """
        if self.epochs < 1:
            raise ValueError(f"epochs must be at least 1, got {self.epochs}")

    def fit(self, X: FloatArray, y: FloatArray) -> Self:
        """train the neuron.

        params: feature matrix and one dimensional numeric targets.
        returns: the fitted estimator.
        raises: ValueError on invalid parameters or data.
        """
        self._check_epochs()
        optimiser = make_optimiser(self.optimiser, self.learning_rate, self.l2_penalty)
        features, targets = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        pipeline: Pipeline = design_pipeline(self.degree, self.basis, scale=self.scale)
        design = pipeline.fit_transform(features)
        scaler: MinMaxScaler = symmetric_scaler().fit(targets.reshape(-1, 1))
        scaled = scaler.transform(targets.reshape(-1, 1)).ravel()
        rng = make_rng(self.random_state)
        start = initial_params(design.shape[1], rng)
        self.params_, self.loss_history_ = train_params(
            design, scaled, start, optimiser, self.epochs
        )
        self.design_pipeline_ = pipeline
        self.target_scaler_ = scaler
        return self

    def predict(self, X: FloatArray) -> FloatArray:
        """predict targets in the original range.

        raises: NotFittedError before fit, ValueError on invalid data.
        """
        check_is_fitted(self)
        features = validate_data(self, X, reset=False, dtype=np.float64)
        design = self.design_pipeline_.transform(features)
        scaled = model_output(self.params_, design)
        restored = self.target_scaler_.inverse_transform(scaled.reshape(-1, 1))
        return np.asarray(restored, dtype=np.float64).ravel()
