# author: Walter Linhares
# created: 2026-08-05
# modified: 2026-12-11
"""closed form output and derivatives of the full single-qubit neuron.

the full neuron applies three data dependent rotations, set by the angles
alpha, beta and gamma, and two trainable rotations, set by theta and omega.
its expectation value is a sum of five products, each of one parameter
dependent weight and one data dependent term:

output = sum over five terms of weight times term.

the module computes the output and the partial derivatives of the output with
respect to every angle, from sines and cosines evaluated once per call.
"""

from dataclasses import dataclass

import numpy as np

from sqqnn._typing import FloatArray

__all__ = [
    "Derivatives",
    "TrigState",
    "compute_derivatives",
    "compute_output",
    "make_state",
]


@dataclass(frozen=True)
class TrigState:
    """sines and cosines of every angle, computed once and reused.

    the three data angles hold one value per sample. the two parameter angles
    are single numbers.
    """

    sin_alpha: FloatArray
    cos_alpha: FloatArray
    sin_beta: FloatArray
    cos_beta: FloatArray
    sin_gamma: FloatArray
    cos_gamma: FloatArray
    sin_theta: float
    cos_theta: float
    sin_omega: float
    cos_omega: float


@dataclass(frozen=True)
class Derivatives:
    """partial derivatives of the output, one value per sample for each angle."""

    alpha: FloatArray
    beta: FloatArray
    gamma: FloatArray
    theta: FloatArray
    omega: FloatArray


def make_state(
    alpha: FloatArray, beta: FloatArray, gamma: FloatArray, theta: float, omega: float
) -> TrigState:
    """evaluate the sine and cosine of every angle.

    params: the three data angles per sample and the two parameter angles.
    returns: the cached trigonometric values.
    """
    return TrigState(
        sin_alpha=np.sin(alpha),
        cos_alpha=np.cos(alpha),
        sin_beta=np.sin(beta),
        cos_beta=np.cos(beta),
        sin_gamma=np.sin(gamma),
        cos_gamma=np.cos(gamma),
        sin_theta=float(np.sin(theta)),
        cos_theta=float(np.cos(theta)),
        sin_omega=float(np.sin(omega)),
        cos_omega=float(np.cos(omega)),
    )


def _data_terms(state: TrigState) -> FloatArray:
    """stack the five data dependent terms, one row per term."""
    first = state.cos_beta
    second = -state.cos_alpha * state.sin_beta
    third = -state.sin_beta * state.cos_gamma
    fourth = state.sin_alpha * state.sin_gamma
    fifth = -state.cos_alpha * state.cos_beta * state.cos_gamma
    return np.array([first, second, third, fourth, fifth])


def _weights(state: TrigState) -> FloatArray:
    """collect the five parameter dependent weights.

    the last two weights are equal by construction of the circuit.
    """
    first = state.cos_theta * state.cos_omega
    second = state.sin_theta * state.cos_omega
    third = state.cos_theta * state.sin_omega
    fourth = state.sin_theta * state.sin_omega
    return np.array([first, second, third, fourth, fourth])


def _alpha_partials(state: TrigState) -> FloatArray:
    """derivatives of the five data terms with respect to alpha."""
    zeros = np.zeros_like(state.sin_alpha)
    second = state.sin_alpha * state.sin_beta
    fourth = state.cos_alpha * state.sin_gamma
    fifth = state.sin_alpha * state.cos_beta * state.cos_gamma
    return np.array([zeros, second, zeros, fourth, fifth])


def _beta_partials(state: TrigState) -> FloatArray:
    """derivatives of the five data terms with respect to beta."""
    zeros = np.zeros_like(state.sin_alpha)
    first = -state.sin_beta
    second = -state.cos_alpha * state.cos_beta
    third = -state.cos_beta * state.cos_gamma
    fifth = state.cos_alpha * state.sin_beta * state.cos_gamma
    return np.array([first, second, third, zeros, fifth])


def _gamma_partials(state: TrigState) -> FloatArray:
    """derivatives of the five data terms with respect to gamma."""
    zeros = np.zeros_like(state.sin_alpha)
    third = state.sin_beta * state.sin_gamma
    fourth = state.sin_alpha * state.cos_gamma
    fifth = state.cos_alpha * state.cos_beta * state.sin_gamma
    return np.array([zeros, zeros, third, fourth, fifth])


def _theta_partials(state: TrigState) -> FloatArray:
    """derivatives of the five weights with respect to theta."""
    first = -state.sin_theta * state.cos_omega
    second = state.cos_theta * state.cos_omega
    third = -state.sin_theta * state.sin_omega
    fourth = state.cos_theta * state.sin_omega
    return np.array([first, second, third, fourth, fourth])


def _omega_partials(state: TrigState) -> FloatArray:
    """derivatives of the five weights with respect to omega."""
    first = -state.cos_theta * state.sin_omega
    second = -state.sin_theta * state.sin_omega
    third = state.cos_theta * state.cos_omega
    fourth = state.sin_theta * state.cos_omega
    return np.array([first, second, third, fourth, fourth])


def compute_output(state: TrigState) -> FloatArray:
    """evaluate the expectation value for every sample.

    returns: one value per sample, always between minus one and one.
    """
    return np.asarray(_weights(state) @ _data_terms(state))


def compute_derivatives(state: TrigState) -> Derivatives:
    """evaluate the partial derivatives of the output for every sample.

    algorithm: the data angles only change the data terms, so their
    derivatives are the weights times the term derivatives. the parameter
    angles only change the weights, so their derivatives are the weight
    derivatives times the data terms.

    returns: one array per angle with one value per sample.
    """
    weights = _weights(state)
    terms = _data_terms(state)
    return Derivatives(
        alpha=np.asarray(weights @ _alpha_partials(state)),
        beta=np.asarray(weights @ _beta_partials(state)),
        gamma=np.asarray(weights @ _gamma_partials(state)),
        theta=np.asarray(_theta_partials(state) @ terms),
        omega=np.asarray(_omega_partials(state) @ terms),
    )
