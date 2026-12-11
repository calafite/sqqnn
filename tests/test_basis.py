# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the basis expansion: differential, edge cases and properties."""

import math
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.testing import assert_allclose, assert_array_equal, assert_array_max_ulp
from sklearn.exceptions import NotFittedError

from conftest import GoldenLoader, estimator_checks
from sqqnn._typing import FloatArray
from sqqnn.features import BasisExpansion, BasisType, expand_basis, feature_names

BASES = [BasisType.STANDARD, BasisType.CHEBYSHEV, BasisType.FOURIER]
MAX_ULPS = 4
UNIT_FLOATS = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False)
MATRICES = arrays(
    np.float64,
    st.tuples(st.integers(1, 6), st.integers(1, 4)),
    elements=UNIT_FLOATS,
)


@pytest.mark.parametrize("basis", BASES)
@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_matches_legacy_feature_map(
    golden: GoldenLoader, basis: BasisType, degree: int
) -> None:
    """the expansion reproduces the golden legacy matrices to a few ulps.

    equality of every bit is not a valid invariant across machines. the power,
    sine and cosine functions come from the math library of the platform or
    from vectorised numpy kernels, and their results are only promised to be
    accurate to within about one unit in the last place. the golden matrices
    come from one machine, so another one may round a single element to the
    neighbouring float. a runner with the same locked versions differed by
    exactly one ulp in two standard bases. the bound of four ulps allows an
    error of two on each side and stays far below any mistake in a formula,
    which moves values by many orders of magnitude more.
    """
    fixture = golden("features")
    expected = fixture[f"{basis.value}_{degree}"]
    actual = expand_basis(fixture["input"], degree, basis)
    assert_array_max_ulp(actual, expected, maxulp=MAX_ULPS)


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_other_power_implementations_stay_within_the_ulp_bound(
    golden: GoldenLoader, degree: int
) -> None:
    """the libm power and a repeated product differ by an ulp and are accepted.

    this reproduces on one machine the kind of difference that another
    platform shows. a relative error of one part in a trillion is a real
    mistake and is rejected.
    """
    inputs = golden("features")["input"]
    block = expand_basis(inputs, degree, "standard")[:, -inputs.shape[1] :]
    libm = np.array([[math.pow(value, degree) for value in row] for row in inputs])
    assert_array_max_ulp(libm, block, maxulp=MAX_ULPS)
    with pytest.raises(AssertionError):
        assert_array_max_ulp(block * (1.0 + 1e-12), block, maxulp=MAX_ULPS)


@pytest.mark.parametrize("basis", BASES)
def test_transformer_matches_function(golden: GoldenLoader, basis: BasisType) -> None:
    """the estimator and the plain function give the same matrix."""
    features = golden("features")["input"]
    transformer = BasisExpansion(degree=3, basis=basis)
    assert_array_equal(
        transformer.fit_transform(features), expand_basis(features, 3, basis)
    )


@pytest.mark.parametrize(
    ("basis", "columns"),
    [("standard", 10), ("chebyshev", 10), ("fourier", 19)],
)
def test_output_width(basis: str, columns: int) -> None:
    """the width follows one plus the per degree block size, three inputs."""
    features = np.linspace(-1, 1, 12).reshape(4, 3)
    transformer = BasisExpansion(degree=3, basis=basis).fit(features)
    assert transformer.transform(features).shape == (4, columns)
    assert transformer.n_features_out_ == columns


def test_bias_column_is_first_and_one() -> None:
    """the first column is a constant one for every basis."""
    features = np.array([[0.3, -0.7], [0.9, 0.1]])
    for basis in BASES:
        design = expand_basis(features, 2, basis)
        assert_array_equal(design[:, 0], np.ones(2))


def test_string_and_member_are_equivalent() -> None:
    """a basis given as text equals the enum member."""
    features = np.array([[0.5, -0.5]])
    assert_array_equal(
        expand_basis(features, 2, "fourier"),
        expand_basis(features, 2, BasisType.FOURIER),
    )


def test_known_values() -> None:
    """hand computed values for a single input and degree three."""
    features = np.array([[0.5]])
    standard = expand_basis(features, 3, "standard")
    assert_allclose(standard, [[1.0, 0.5, 0.25, 0.125]])
    chebyshev = expand_basis(features, 3, "chebyshev")
    assert_allclose(chebyshev, [[1.0, 0.5, -0.5, -1.0]])
    fourier = expand_basis(features, 1, "fourier")
    assert_allclose(fourier, [[1.0, 1.0, 0.0]], atol=1e-15)


@pytest.mark.parametrize("degree", [0, -1])
def test_degree_below_one_is_rejected(degree: int) -> None:
    """a degree smaller than one raises a value error."""
    with pytest.raises(ValueError, match="at least 1"):
        BasisExpansion(degree=degree).fit(np.zeros((2, 2)))


@pytest.mark.parametrize("degree", [1.5, True, "2"])
def test_non_integer_degree_is_rejected(degree: object) -> None:
    """a degree that is not an integer raises a type error."""
    with pytest.raises(TypeError, match="degree must be an int"):
        BasisExpansion(degree=degree).fit(np.zeros((2, 2)))  # type: ignore[arg-type]


def test_unknown_basis_is_rejected() -> None:
    """an unknown basis name raises and lists the valid names."""
    with pytest.raises(ValueError, match="standard, chebyshev, fourier"):
        BasisExpansion(basis="legendre").fit(np.zeros((2, 2)))


def test_invalid_data_is_rejected() -> None:
    """non finite values and one dimensional input raise value errors."""
    transformer = BasisExpansion()
    with pytest.raises(ValueError, match="NaN"):
        transformer.fit(np.array([[np.nan, 1.0]]))
    with pytest.raises(ValueError, match="2D"):
        transformer.fit(np.array([1.0, 2.0]))


def test_transform_before_fit_and_wrong_width() -> None:
    """transform needs a fit and the same number of columns."""
    transformer = BasisExpansion()
    with pytest.raises(NotFittedError):
        transformer.transform(np.zeros((2, 2)))
    transformer.fit(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="features"):
        transformer.transform(np.zeros((2, 3)))


@pytest.mark.parametrize("basis", BASES)
def test_feature_names_match_columns(basis: BasisType) -> None:
    """every generated name describes the column in the same position."""
    features = np.array([[0.2, -0.4], [0.6, 0.8]])
    transformer = BasisExpansion(degree=2, basis=basis).fit(features)
    names = list(transformer.get_feature_names_out())
    design = transformer.transform(features)
    assert names[0] == "bias"
    assert len(names) == design.shape[1]
    lookup = {
        "x1^2": features[:, 1] ** 2,
        "T2(x0)": 2 * features[:, 0] ** 2 - 1,
        "sin(2*pi*x1)": np.sin(2 * np.pi * features[:, 1]),
        "cos(1*pi*x0)": np.cos(np.pi * features[:, 0]),
    }
    for name, column in lookup.items():
        if name in names:
            assert_allclose(design[:, names.index(name)], column, atol=1e-12)


def test_feature_names_with_custom_inputs() -> None:
    """given input names are used and the length is validated."""
    transformer = BasisExpansion(degree=1).fit(np.zeros((2, 2)))
    assert list(transformer.get_feature_names_out(["a", "b"])) == ["bias", "a^1", "b^1"]
    with pytest.raises(ValueError, match="expected 2 input names"):
        transformer.get_feature_names_out(["a"])
    assert feature_names(["u"], 2, "chebyshev") == ["bias", "T1(u)", "T2(u)"]


@settings(deadline=None, max_examples=60)
@given(features=MATRICES, degree=st.integers(1, 4), basis=st.sampled_from(BASES))
def test_property_columns_depend_on_one_input(
    features: FloatArray, degree: int, basis: BasisType
) -> None:
    """each input column expands on its own, so there are no cross terms."""
    full = expand_basis(features, degree, basis)
    width = features.shape[1]
    block = 2 if basis is BasisType.FOURIER else 1
    for column in range(width):
        single = expand_basis(features[:, [column]], degree, basis)
        for order in range(degree):
            start = 1 + order * block * width
            for part in range(block):
                source = full[:, start + part * width + column]
                target = single[:, 1 + order * block + part]
                assert_allclose(source, target, atol=1e-12)


@settings(deadline=None, max_examples=60)
@given(features=MATRICES, degree=st.integers(1, 5))
def test_property_chebyshev_is_cosine_of_angle(
    features: FloatArray, degree: int
) -> None:
    """on the unit interval the chebyshev term of order k is cos(k acos(x))."""
    design = expand_basis(features, degree, "chebyshev")
    width = features.shape[1]
    for order in range(1, degree + 1):
        block = design[:, 1 + (order - 1) * width : 1 + order * width]
        expected = np.cos(order * np.arccos(features))
        assert_allclose(block, expected, atol=1e-9)


@settings(deadline=None, max_examples=60)
@given(features=MATRICES, degree=st.integers(1, 4))
def test_property_fourier_is_bounded(features: FloatArray, degree: int) -> None:
    """fourier terms always lie between minus one and one."""
    design = expand_basis(features, degree, "fourier")
    assert np.all(np.abs(design) <= 1.0)


@settings(deadline=None, max_examples=60)
@given(features=MATRICES, basis=st.sampled_from(BASES))
def test_property_rows_are_independent(features: FloatArray, basis: BasisType) -> None:
    """reversing the rows reverses the design rows, with no mixing of samples."""
    forward = expand_basis(features, 3, basis)
    backward = expand_basis(features[::-1], 3, basis)
    assert_allclose(forward[::-1], backward, rtol=1e-12, atol=1e-12)


@estimator_checks(
    [
        BasisExpansion(degree=2, basis=BasisType.STANDARD),
        BasisExpansion(degree=3, basis=BasisType.CHEBYSHEV),
        BasisExpansion(degree=2, basis=BasisType.FOURIER),
    ]
)
def test_sklearn_api_contract(
    estimator: BasisExpansion, check: Callable[[BasisExpansion], None]
) -> None:
    """the transformer passes the scikit-learn estimator checks."""
    check(estimator)
