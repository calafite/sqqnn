# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the symmetric scaler against the legacy scaling formula."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.testing import assert_allclose, assert_array_equal

from sqqnn._typing import FloatArray
from sqqnn.features import design_pipeline, symmetric_scaler

WHOLE_NUMBERS = st.integers(-(10**6), 10**6)
MATRICES = arrays(
    np.float64, st.tuples(st.integers(2, 8), st.integers(1, 4)), elements=WHOLE_NUMBERS
)


def legacy_scale(data: FloatArray) -> FloatArray:
    """reference copy of the removed legacy formula, kept as a test oracle."""
    minimum = np.min(data, axis=0)
    value_range = np.max(data, axis=0) - minimum
    value_range[value_range == 0] = 1.0
    return np.asarray((data - minimum) / value_range * 2.0 - 1.0)


def test_scaler_maps_range_onto_unit_interval() -> None:
    """minimum and maximum of each column land on minus one and one."""
    data = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]])
    scaled = symmetric_scaler().fit_transform(data)
    assert_allclose(scaled.min(axis=0), [-1.0, -1.0])
    assert_allclose(scaled.max(axis=0), [1.0, 1.0])


def test_constant_column_maps_to_minus_one() -> None:
    """a constant column has no range and maps to minus one, as in legacy."""
    data = np.array([[3.0, 1.0], [3.0, 2.0]])
    scaled = symmetric_scaler().fit_transform(data)
    assert_array_equal(scaled[:, 0], [-1.0, -1.0])
    assert_array_equal(legacy_scale(data)[:, 0], scaled[:, 0])


def test_values_outside_fit_range_are_not_clipped() -> None:
    """unseen values beyond the fitted range leave the unit interval."""
    scaler = symmetric_scaler().fit(np.array([[0.0], [1.0]]))
    assert_allclose(scaler.transform(np.array([[2.0]])), [[3.0]])


def test_each_call_gives_a_fresh_scaler() -> None:
    """two scalers never share fitted state."""
    first = symmetric_scaler().fit(np.array([[0.0], [1.0]]))
    second = symmetric_scaler()
    assert not hasattr(second, "data_min_")
    assert first is not second


@settings(deadline=None, max_examples=80)
@given(data=MATRICES)
def test_property_matches_legacy_formula(data: FloatArray) -> None:
    """the library scaler equals the legacy formula up to rounding.

    whole numbers avoid ranges below the library threshold, where it treats a
    column as constant while the legacy formula still divides by the range.
    """
    scaled = symmetric_scaler().fit_transform(data)
    assert_allclose(scaled, legacy_scale(data), rtol=1e-9, atol=1e-9)


@settings(deadline=None, max_examples=80)
@given(data=MATRICES)
def test_property_round_trip(data: FloatArray) -> None:
    """inverse transform recovers the original data."""
    scaler = symmetric_scaler().fit(data)
    restored = scaler.inverse_transform(scaler.transform(data))
    assert_allclose(restored, data, rtol=1e-6, atol=1e-6)


def test_design_pipeline_steps() -> None:
    """scaling is an optional first step and the basis is always last."""
    scaled = design_pipeline(2, "fourier", scale=True)
    plain = design_pipeline(2, "fourier", scale=False)
    assert [name for name, _ in scaled.steps] == ["scale", "basis"]
    assert [name for name, _ in plain.steps] == ["basis"]
    data = np.array([[0.0, 10.0], [5.0, 20.0]])
    assert scaled.fit_transform(data).shape == (2, 9)
