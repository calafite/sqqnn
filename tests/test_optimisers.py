# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the gradient descent and adam optimisers."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.testing import assert_allclose, assert_array_equal

from sqqnn._typing import FloatArray
from sqqnn.neuron.optimisers import (
    Adam,
    GradientDescent,
    OptimiserKind,
    make_optimiser,
)

AWAY_FROM_ZERO = arrays(
    np.float64,
    st.integers(1, 6),
    elements=st.floats(min_value=0.5, max_value=10.0),
)
VECTORS = arrays(
    np.float64,
    st.integers(1, 6),
    elements=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False),
)


def test_gradient_descent_step() -> None:
    """one step moves against the gradient by the learning rate."""
    optimiser = GradientDescent(learning_rate=0.5)
    result = optimiser.update(np.array([1.0, 2.0]), np.array([0.2, -0.4]))
    assert_allclose(result, [0.9, 2.2])


def test_gradient_descent_l2_penalty_shrinks_parameters() -> None:
    """with a penalty and a zero gradient the parameters shrink towards zero."""
    optimiser = GradientDescent(learning_rate=0.1, l2_penalty=1.0)
    result = optimiser.update(np.array([2.0]), np.zeros(1))
    assert_allclose(result, [1.8])


def test_inputs_are_not_modified() -> None:
    """update returns new arrays and leaves its inputs alone."""
    parameters = np.array([1.0, -1.0])
    gradient = np.array([0.5, 0.5])
    for optimiser in (GradientDescent(), Adam()):
        optimiser.update(parameters, gradient)
        assert_array_equal(parameters, [1.0, -1.0])
        assert_array_equal(gradient, [0.5, 0.5])


def test_adam_first_step_is_learning_rate_times_sign() -> None:
    """bias correction makes the first adam step about the learning rate."""
    optimiser = Adam(learning_rate=0.01)
    result = optimiser.update(np.zeros(3), np.array([5.0, -0.1, 300.0]))
    assert_allclose(result, [-0.01, 0.01, -0.01], rtol=1e-6)


def test_adam_matches_manual_two_steps() -> None:
    """two adam steps equal a hand written computation of the same recurrence."""
    optimiser = Adam(learning_rate=0.1)
    parameters = np.array([1.0])
    grads = [np.array([0.3]), np.array([-0.2])]
    first, second = np.zeros(1), np.zeros(1)
    expected = parameters.copy()
    actual = parameters.copy()
    for step, gradient in enumerate(grads, start=1):
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient**2
        correction_first = first / (1 - 0.9**step)
        correction_second = second / (1 - 0.999**step)
        expected = expected - 0.1 * correction_first / (
            np.sqrt(correction_second) + 1e-8
        )
        actual = optimiser.update(actual, gradient)
    assert_allclose(actual, expected, rtol=1e-12)


def test_adam_instances_do_not_share_state() -> None:
    """a new adam instance starts from zero averages, whatever others did."""
    used = Adam()
    first_step = used.update(np.zeros(1), np.ones(1))
    used.update(np.zeros(1), 5.0 * np.ones(1))
    fresh = Adam().update(np.zeros(1), np.ones(1))
    assert_array_equal(fresh, first_step)


@settings(deadline=None, max_examples=60)
@given(parameters=VECTORS)
def test_property_zero_gradient_is_a_fixed_point(parameters: FloatArray) -> None:
    """with no gradient and no penalty neither optimiser moves."""
    zeros = np.zeros_like(parameters)
    assert_array_equal(GradientDescent().update(parameters, zeros), parameters)
    assert_array_equal(Adam().update(parameters, zeros), parameters)


@settings(deadline=None, max_examples=40)
@given(start=AWAY_FROM_ZERO, sign=st.sampled_from([-1.0, 1.0]))
def test_property_both_minimise_a_quadratic(start: FloatArray, sign: float) -> None:
    """both optimisers reduce the squared norm of a quadratic bowl.

    the start stays away from the minimum, because adam takes steps of about the
    learning rate whatever the size of the gradient, so near the minimum it
    circles at that distance instead of shrinking further.
    """
    signed = sign * start
    for optimiser in (GradientDescent(learning_rate=0.1), Adam(learning_rate=0.1)):
        position = signed.copy()
        for _ in range(200):
            position = optimiser.update(position, 2.0 * position)
        assert np.sum(position**2) < np.sum(signed**2)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("adam", Adam), (OptimiserKind.ADAM, Adam), ("gd", GradientDescent)],
)
def test_factory_builds_each_kind(kind: str, expected: type) -> None:
    """the factory accepts names and members and builds the right class."""
    optimiser = make_optimiser(kind, 0.1, 0.0)
    assert isinstance(optimiser, expected)


def test_factory_rejects_unknown_kind() -> None:
    """an unknown name raises and lists the valid names."""
    with pytest.raises(ValueError, match="adam, gd"):
        make_optimiser("sgd", 0.1, 0.0)


@pytest.mark.parametrize("learning_rate", [0.0, -0.1])
def test_non_positive_learning_rate_is_rejected(learning_rate: float) -> None:
    """a learning rate that is not positive raises."""
    with pytest.raises(ValueError, match="learning_rate"):
        GradientDescent(learning_rate=learning_rate)
    with pytest.raises(ValueError, match="learning_rate"):
        Adam(learning_rate=learning_rate)


def test_negative_penalty_is_rejected() -> None:
    """a negative l2 penalty raises."""
    with pytest.raises(ValueError, match="l2_penalty"):
        make_optimiser("adam", 0.1, -1.0)
