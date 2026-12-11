# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the closed form output and derivatives of the full neuron."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.testing import assert_allclose

from sqqnn._typing import FloatArray
from sqqnn.neuron.projections import compute_derivatives, compute_output, make_state

ANGLES = arrays(
    np.float64,
    st.just(5),
    elements=st.floats(min_value=-np.pi, max_value=np.pi, allow_nan=False),
)
STEP = 1e-6


def output_at(angles: FloatArray) -> float:
    """evaluate the output for one sample given alpha, beta, gamma, theta, omega."""
    state = make_state(
        angles[0:1], angles[1:2], angles[2:3], float(angles[3]), float(angles[4])
    )
    return float(compute_output(state)[0])


def test_zero_angles_give_output_one() -> None:
    """with every angle zero the circuit leaves the qubit in its first state."""
    zeros = np.zeros(3)
    state = make_state(zeros, zeros, zeros, 0.0, 0.0)
    assert_allclose(compute_output(state), np.ones(3))


def test_state_caches_sines_and_cosines() -> None:
    """the cached values are the sine and cosine of the angles."""
    angles = np.array([0.1, 0.2])
    state = make_state(angles, angles, angles, 0.3, 0.4)
    assert_allclose(state.sin_alpha, np.sin(angles))
    assert_allclose(state.cos_gamma, np.cos(angles))
    assert state.sin_theta == np.sin(0.3)
    assert state.cos_omega == np.cos(0.4)


def test_output_has_one_value_per_sample() -> None:
    """the output and every derivative have one entry per sample."""
    angles = np.linspace(-1, 1, 7)
    state = make_state(angles, angles, angles, 0.5, -0.5)
    derivatives = compute_derivatives(state)
    assert compute_output(state).shape == (7,)
    for values in (
        derivatives.alpha,
        derivatives.beta,
        derivatives.gamma,
        derivatives.theta,
        derivatives.omega,
    ):
        assert values.shape == (7,)


@settings(deadline=None, max_examples=80)
@given(angles=ANGLES)
def test_property_output_is_an_expectation_value(angles: FloatArray) -> None:
    """the output always lies between minus one and one."""
    assert abs(output_at(angles)) <= 1.0 + 1e-12


@settings(deadline=None, max_examples=60)
@given(angles=ANGLES)
def test_property_derivatives_match_finite_differences(angles: FloatArray) -> None:
    """each analytic derivative agrees with a central finite difference."""
    state = make_state(
        angles[0:1], angles[1:2], angles[2:3], float(angles[3]), float(angles[4])
    )
    derivatives = compute_derivatives(state)
    analytic = [
        derivatives.alpha[0],
        derivatives.beta[0],
        derivatives.gamma[0],
        derivatives.theta[0],
        derivatives.omega[0],
    ]
    for index in range(5):
        forward = angles.copy()
        backward = angles.copy()
        forward[index] += STEP
        backward[index] -= STEP
        numeric = (output_at(forward) - output_at(backward)) / (2 * STEP)
        assert_allclose(analytic[index], numeric, atol=1e-6)
