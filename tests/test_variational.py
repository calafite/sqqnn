# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the gradient trained full neuron and its regressor.

the legacy code drew initial angles from one module level generator. the new
estimator takes a random_state and draws in the same order from a fresh
generator, so seed 42 reproduces a legacy fit started from a fresh generator.
the one intended difference is that repeated fits no longer share one stream.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError

from conftest import GoldenLoader, estimator_checks
from sqqnn._typing import FloatArray
from sqqnn.neuron import SqqnnRegressor, VariationalParams
from sqqnn.neuron.optimisers import GradientDescent
from sqqnn.neuron.variational import (
    initial_params,
    loss_and_gradient,
    model_output,
    train_params,
)

CASES: dict[str, dict[str, Any]] = {
    "sinc_adam": {"degree": 1, "epochs": 60, "learning_rate": 0.05},
    "sinc_adam_l2_scaled": {
        "degree": 3,
        "basis": "fourier",
        "epochs": 40,
        "learning_rate": 0.02,
        "l2_penalty": 1e-3,
        "scale": True,
    },
    "xor_adam": {"degree": 1, "epochs": 79, "learning_rate": 0.05},
}
CHAOTIC_CASE: dict[str, Any] = {
    "degree": 2,
    "basis": "chebyshev",
    "optimiser": "gd",
    "epochs": 60,
    "learning_rate": 0.1,
}
CHAOTIC_PREFIX = 24
ANGLE_VECTORS = arrays(
    np.float64,
    st.sampled_from([5, 8, 11, 14, 17]),
    elements=st.floats(min_value=-4.0, max_value=4.0, allow_nan=False),
)


def sinc_data() -> tuple[FloatArray, FloatArray]:
    """a small smooth regression problem."""
    features = np.linspace(-3.0, 3.0, 40).reshape(-1, 1)
    return features, np.sinc(features.ravel() / np.pi) * 2.0 + 0.5


@pytest.mark.parametrize("name", sorted(CASES))
def test_fit_matches_legacy_regression(golden: GoldenLoader, name: str) -> None:
    """a seeded fit reproduces the legacy loss history and predictions."""
    fixture = golden("regression")
    model = SqqnnRegressor(random_state=42, **CASES[name])
    model.fit(fixture[f"{name}_x"], fixture[f"{name}_y"])
    assert_allclose(model.loss_history_, fixture[f"{name}_loss"], rtol=1e-9, atol=1e-12)
    assert_allclose(
        model.predict(fixture[f"{name}_x"]), fixture[f"{name}_pred"], atol=1e-9
    )


def test_chaotic_case_matches_legacy_for_early_epochs(golden: GoldenLoader) -> None:
    """a large step gradient descent run agrees with legacy until roundoff grows.

    rounding differences of about 1e-16 in the scaled targets are amplified by
    the oscillating dynamics, so only the first epochs are compared tightly.
    """
    fixture = golden("regression")
    model = SqqnnRegressor(random_state=42, **CHAOTIC_CASE)
    model.fit(fixture["sinc_gd_cheb_x"], fixture["sinc_gd_cheb_y"])
    expected = fixture["sinc_gd_cheb_loss"]
    assert_allclose(
        model.loss_history_[:CHAOTIC_PREFIX], expected[:CHAOTIC_PREFIX], atol=1e-9
    )
    assert model.loss_history_.shape == expected.shape


def test_gradient_matches_legacy(golden: GoldenLoader) -> None:
    """loss, gradient and output at fixed parameters equal the legacy values."""
    fixture = golden("regression")
    params = VariationalParams(
        alpha=fixture["grad_param_w_alpha"],
        beta=fixture["grad_param_w_beta"],
        gamma=fixture["grad_param_w_gamma"],
        theta=float(fixture["grad_param_theta"]),
        omega=float(fixture["grad_param_omega"]),
    )
    design, targets = fixture["grad_design"], fixture["grad_targets"]
    loss, gradient = loss_and_gradient(params, design, targets)
    assert loss == pytest.approx(float(fixture["grad_loss"]), rel=1e-12)
    assert_allclose(gradient.alpha, fixture["grad_w_alpha"], rtol=1e-10)
    assert_allclose(gradient.beta, fixture["grad_w_beta"], rtol=1e-10)
    assert_allclose(gradient.gamma, fixture["grad_w_gamma"], rtol=1e-10)
    assert gradient.theta == pytest.approx(float(fixture["grad_theta"]), rel=1e-10)
    assert gradient.omega == pytest.approx(float(fixture["grad_omega"]), rel=1e-10)
    assert_allclose(model_output(params, design), fixture["grad_output"], rtol=1e-12)


@settings(deadline=None, max_examples=25)
@given(vector=ANGLE_VECTORS)
def test_property_gradient_matches_finite_differences(vector: FloatArray) -> None:
    """the analytic gradient agrees with central differences of the loss."""
    width = (len(vector) - 2) // 3
    rng = np.random.default_rng(0)
    design = rng.uniform(-1.0, 1.0, size=(6, width))
    targets = rng.uniform(-1.0, 1.0, size=6)
    _, gradient = loss_and_gradient(
        VariationalParams.from_vector(vector), design, targets
    )
    analytic = gradient.to_vector()
    step = 1e-6
    for index in range(len(vector)):
        forward, backward = vector.copy(), vector.copy()
        forward[index] += step
        backward[index] -= step
        loss_up, _ = loss_and_gradient(
            VariationalParams.from_vector(forward), design, targets
        )
        loss_down, _ = loss_and_gradient(
            VariationalParams.from_vector(backward), design, targets
        )
        assert_allclose(analytic[index], (loss_up - loss_down) / (2 * step), atol=1e-6)


@settings(deadline=None, max_examples=60)
@given(vector=ANGLE_VECTORS)
def test_property_vector_round_trip(vector: FloatArray) -> None:
    """flattening and rebuilding the parameters is lossless."""
    rebuilt = VariationalParams.from_vector(vector)
    assert_array_equal(rebuilt.to_vector(), vector)


@pytest.mark.parametrize("length", [0, 1, 2, 4, 6])
def test_vector_with_invalid_length_is_rejected(length: int) -> None:
    """a vector that cannot be split into three weight groups and two angles raises."""
    with pytest.raises(ValueError, match="cannot split"):
        VariationalParams.from_vector(np.zeros(length))


def test_initial_params_draw_order_and_range() -> None:
    """angles are drawn alpha, beta, gamma, theta, omega from minus pi to pi."""
    params = initial_params(3, np.random.default_rng(42))
    reference = np.random.default_rng(42)
    assert_array_equal(params.alpha, reference.uniform(-np.pi, np.pi, size=3))
    assert_array_equal(params.beta, reference.uniform(-np.pi, np.pi, size=3))
    assert_array_equal(params.gamma, reference.uniform(-np.pi, np.pi, size=3))
    assert params.theta == float(reference.uniform(-np.pi, np.pi))
    assert params.omega == float(reference.uniform(-np.pi, np.pi))


def test_training_lowers_the_loss() -> None:
    """gradient training makes the loss at the end smaller than at the start."""
    features, targets = sinc_data()
    design = np.column_stack([np.ones(40), features])
    scaled = targets / np.abs(targets).max()
    start = initial_params(2, np.random.default_rng(0))
    _, history = train_params(design, scaled, start, GradientDescent(0.05), 200)
    assert history.shape == (200,)
    assert history[-1] < history[0]


def test_same_seed_is_reproducible_and_seeds_differ() -> None:
    """equal seeds give identical fits and different seeds give different starts."""
    features, targets = sinc_data()
    first = SqqnnRegressor(random_state=1, epochs=5).fit(features, targets)
    again = SqqnnRegressor(random_state=1, epochs=5).fit(features, targets)
    other = SqqnnRegressor(random_state=2, epochs=5).fit(features, targets)
    assert_array_equal(first.loss_history_, again.loss_history_)
    assert not np.array_equal(first.loss_history_, other.loss_history_)


def test_repeated_fits_do_not_share_random_state() -> None:
    """refitting one seeded estimator gives the same result each time."""
    features, targets = sinc_data()
    model = SqqnnRegressor(random_state=3, epochs=5)
    first = model.fit(features, targets).loss_history_.copy()
    second = model.fit(features, targets).loss_history_
    assert_array_equal(first, second)


def test_predictions_are_in_the_original_range() -> None:
    """a well trained model predicts values on the scale of the targets."""
    features = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    targets = np.array([-1.0, 1.0, 1.0, -1.0]) * 50.0
    model = SqqnnRegressor(random_state=42, epochs=300, learning_rate=0.05)
    predictions = model.fit(features, targets).predict(features)
    assert np.all(np.abs(predictions) <= 50.0 + 1e-9)
    assert np.mean((predictions - targets) ** 2) < 1.0


def test_constant_target_is_handled() -> None:
    """a constant target maps to a constant prediction without errors."""
    features, _ = sinc_data()
    model = SqqnnRegressor(random_state=0, epochs=3).fit(features, np.full(40, 7.0))
    assert np.all(np.isfinite(model.predict(features)))


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"epochs": 0}, "epochs"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"l2_penalty": -1.0}, "l2_penalty"),
        ({"optimiser": "sgd"}, "adam, gd"),
        ({"degree": 0}, "at least 1"),
        ({"random_state": -3}, "negative"),
    ],
)
def test_invalid_parameters_are_rejected(params: dict[str, Any], message: str) -> None:
    """invalid parameters raise a value error on fit."""
    features, targets = sinc_data()
    with pytest.raises(ValueError, match=message):
        SqqnnRegressor(**params).fit(features, targets)


def test_predict_needs_a_fit_and_the_fitted_width() -> None:
    """prediction raises before fit and on a wrong column count."""
    features, targets = sinc_data()
    model = SqqnnRegressor(epochs=2)
    with pytest.raises(NotFittedError):
        model.predict(features)
    model.fit(features, targets)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.ones((2, 2)))


def regressor_expected_failures(estimator: BaseEstimator) -> dict[str, str]:
    """name the checks that a non convex model cannot be expected to pass."""
    return {
        "check_regressors_train": (
            "the full neuron is trained by gradient descent from random angles on a "
            "non convex loss, so reaching a score above 0.5 on the generic dataset "
            "is not guaranteed"
        )
    }


@estimator_checks(
    [SqqnnRegressor(epochs=50, random_state=0)],
    expected_failures=regressor_expected_failures,
)
def test_sklearn_api_contract(
    estimator: SqqnnRegressor, check: Callable[[SqqnnRegressor], None]
) -> None:
    """the regressor passes the scikit-learn estimator checks except one."""
    check(estimator)
