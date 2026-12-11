# author: Walter Linhares
# created: 2026-08-06
# modified: 2026-12-11
"""first order optimisers for the variational neuron.

both optimisers work on one flat parameter vector and one flat gradient
vector, element by element, so the order of parameters does not matter. an
optional l2 penalty adds the parameter times the penalty to the gradient.
"""

import enum
from typing import Protocol, assert_never

import numpy as np

from sqqnn._typing import FloatArray

__all__ = ["Adam", "GradientDescent", "Optimiser", "OptimiserKind", "make_optimiser"]


class OptimiserKind(enum.StrEnum):
    """closed set of optimisers, usable as a plain string parameter."""

    ADAM = "adam"
    GD = "gd"


class Optimiser(Protocol):
    """anything that turns a parameter vector and its gradient into a new vector."""

    def update(self, parameters: FloatArray, gradient: FloatArray) -> FloatArray:
        """return the parameters after one step, without changing the inputs."""
        ...


def _check_rates(learning_rate: float, l2_penalty: float) -> None:
    """validate the settings shared by every optimiser.

    raises: ValueError when the learning rate is not positive or the penalty
    is negative.
    """
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}")
    if l2_penalty < 0.0:
        raise ValueError(f"l2_penalty must not be negative, got {l2_penalty}")


def _penalised(
    parameters: FloatArray, gradient: FloatArray, l2_penalty: float
) -> FloatArray:
    """add the l2 penalty term to a gradient when the penalty is positive."""
    if l2_penalty > 0.0:
        return gradient + l2_penalty * parameters
    return gradient


class GradientDescent:
    """plain gradient descent with a fixed step size.

    the object keeps no state between steps, so one instance can be reused.

    params: learning_rate is the step size, l2_penalty the ridge weight.
    raises: ValueError at construction for a non positive rate or a negative
    penalty.
    """

    def __init__(self, learning_rate: float = 0.1, l2_penalty: float = 0.0) -> None:
        _check_rates(learning_rate, l2_penalty)
        self.learning_rate = learning_rate
        self.l2_penalty = l2_penalty

    def update(self, parameters: FloatArray, gradient: FloatArray) -> FloatArray:
        """move against the gradient by the learning rate."""
        penalised = _penalised(parameters, gradient, self.l2_penalty)
        return np.asarray(parameters - self.learning_rate * penalised)


class Adam:
    """adaptive moment estimation with bias correction.

    algorithm: keep exponential moving averages of the gradient and of its
    square, correct both for their zero start, then step by the ratio of the
    two. the averages and the step count live in the object, so each training
    run needs its own instance. the object is not safe to share across threads.

    params: the step size, the two decay rates, the division guard epsilon and
    the l2 penalty.
    raises: ValueError at construction for a non positive rate or a negative
    penalty.
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        first_decay: float = 0.9,
        second_decay: float = 0.999,
        epsilon: float = 1e-8,
        l2_penalty: float = 0.0,
    ) -> None:
        _check_rates(learning_rate, l2_penalty)
        self.learning_rate = learning_rate
        self.first_decay = first_decay
        self.second_decay = second_decay
        self.epsilon = epsilon
        self.l2_penalty = l2_penalty
        self._first: FloatArray | None = None
        self._second: FloatArray | None = None
        self._steps = 0

    def update(self, parameters: FloatArray, gradient: FloatArray) -> FloatArray:
        """take one adaptive step and advance the internal averages."""
        penalised = _penalised(parameters, gradient, self.l2_penalty)
        first = self._first if self._first is not None else np.zeros_like(parameters)
        second = self._second if self._second is not None else np.zeros_like(parameters)
        self._steps += 1
        first = self.first_decay * first + (1.0 - self.first_decay) * penalised
        second = self.second_decay * second + (1.0 - self.second_decay) * (penalised**2)
        self._first = first
        self._second = second
        first_hat = first / (1.0 - self.first_decay**self._steps)
        second_hat = second / (1.0 - self.second_decay**self._steps)
        step = self.learning_rate * first_hat / (np.sqrt(second_hat) + self.epsilon)
        return np.asarray(parameters - step)


def make_optimiser(
    kind: OptimiserKind | str, learning_rate: float, l2_penalty: float
) -> Optimiser:
    """build a fresh optimiser of the requested kind.

    params: kind or its name, learning rate and l2 penalty.
    returns: a new optimiser with no history.
    raises: ValueError for an unknown name, a non positive learning rate or a
    negative penalty.
    """
    try:
        known = OptimiserKind(kind)
    except ValueError:
        valid = ", ".join(member.value for member in OptimiserKind)
        raise ValueError(
            f"unknown optimiser {kind!r}, expected one of: {valid}"
        ) from None
    match known:
        case OptimiserKind.ADAM:
            return Adam(learning_rate=learning_rate, l2_penalty=l2_penalty)
        case OptimiserKind.GD:
            return GradientDescent(learning_rate=learning_rate, l2_penalty=l2_penalty)
        case _:
            assert_never(known)
