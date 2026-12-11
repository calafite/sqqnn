# author: Walter Linhares
# created: 2026-08-05
# modified: 2026-12-11
"""additive basis expansion of the input features.

every input column is expanded on its own into powers, chebyshev polynomials
or fourier terms, with no cross terms between columns. a constant bias column
always comes first, so a linear model on the expansion needs no intercept.

column order of the output, for n input columns and degree d:
standard and chebyshev give the bias, then n columns for each degree from 1
to d. fourier gives the bias, then for each degree a block of n sine columns
followed by a block of n cosine columns.
"""

import enum
from collections.abc import Sequence
from typing import Self, assert_never

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from sqqnn._typing import FloatArray

__all__ = ["BasisExpansion", "BasisType", "expand_basis", "feature_names"]

MATRIX_NDIM = 2


class BasisType(enum.StrEnum):
    """closed set of supported bases.

    the values are plain lowercase names, so the string and the member are
    interchangeable as estimator parameters.
    """

    STANDARD = "standard"
    CHEBYSHEV = "chebyshev"
    FOURIER = "fourier"


def _standard_blocks(features: FloatArray, degree: int) -> list[FloatArray]:
    """build the power blocks, one per degree from 1 to the given degree."""
    return [np.power(features, power) for power in range(1, degree + 1)]


def _chebyshev_blocks(features: FloatArray, degree: int) -> list[FloatArray]:
    """build chebyshev polynomial blocks of the first kind.

    algorithm: the three term recurrence, starting from the constant one and
    the identity, advances one degree per loop step. no recursion is used.
    """
    previous = np.ones_like(features)
    current = features
    blocks = [features]
    for _ in range(2, degree + 1):
        following = 2.0 * features * current - previous
        blocks.append(following)
        previous, current = current, following
    return blocks


def _fourier_blocks(features: FloatArray, degree: int) -> list[FloatArray]:
    """build a sine block then a cosine block for each frequency.

    the frequency of degree k is k times pi, which matches the paper encoding
    for inputs scaled to the interval minus one to one.
    """
    blocks: list[FloatArray] = []
    for frequency in range(1, degree + 1):
        phase = frequency * np.pi * features
        blocks.append(np.sin(phase))
        blocks.append(np.cos(phase))
    return blocks


def _check_degree(degree: int) -> None:
    """validate the degree parameter.

    raises: TypeError when the degree is not an integer, ValueError when it
    is smaller than one.
    """
    if isinstance(degree, bool) or not isinstance(degree, int):
        raise TypeError(f"degree must be an int, got {type(degree).__name__}")
    if degree < 1:
        raise ValueError(f"degree must be at least 1, got {degree}")


def _as_basis(basis: BasisType | str) -> BasisType:
    """convert a basis name or member into the enum.

    raises: ValueError listing the valid names when the basis is unknown.
    """
    try:
        return BasisType(basis)
    except ValueError:
        valid = ", ".join(member.value for member in BasisType)
        raise ValueError(f"unknown basis {basis!r}, expected one of: {valid}") from None


def expand_basis(
    features: FloatArray, degree: int, basis: BasisType | str = "standard"
) -> FloatArray:
    """expand a feature matrix into the design matrix of a linear model.

    invariants: the first output column is exactly one, the output has the
    same number of rows as the input, and every column is a function of one
    input column only.

    params: finite two dimensional float matrix, degree of at least one, basis.
    returns: matrix with one plus (or one plus two times) columns times degree
    columns, see the module description for the order.
    raises: TypeError or ValueError on an invalid degree or basis.
    """
    _check_degree(degree)
    kind = _as_basis(basis)
    assert features.ndim == MATRIX_NDIM, "features must be a matrix"
    match kind:
        case BasisType.STANDARD:
            blocks = _standard_blocks(features, degree)
        case BasisType.CHEBYSHEV:
            blocks = _chebyshev_blocks(features, degree)
        case BasisType.FOURIER:
            blocks = _fourier_blocks(features, degree)
        case _:
            assert_never(kind)
    bias = np.ones((features.shape[0], 1))
    design = np.concatenate([bias, *blocks], axis=1)
    assert design.shape[0] == features.shape[0]
    return np.asarray(design, dtype=np.float64)


def _block_names(names: list[str], degree: int, basis: BasisType) -> list[str]:
    """name the columns that follow the bias column, in output order."""
    labels: list[str] = []
    for order in range(1, degree + 1):
        match basis:
            case BasisType.STANDARD:
                labels.extend(f"{name}^{order}" for name in names)
            case BasisType.CHEBYSHEV:
                labels.extend(f"T{order}({name})" for name in names)
            case BasisType.FOURIER:
                labels.extend(f"sin({order}*pi*{name})" for name in names)
                labels.extend(f"cos({order}*pi*{name})" for name in names)
            case _:
                assert_never(basis)
    return labels


def feature_names(
    names: list[str], degree: int, basis: BasisType | str = "standard"
) -> list[str]:
    """name the output columns of an expansion.

    params: input column names, degree, basis.
    returns: the bias name followed by one name per generated column, in the
    same order as the expanded matrix.
    """
    _check_degree(degree)
    return ["bias", *_block_names(names, degree, _as_basis(basis))]


class BasisExpansion(TransformerMixin, BaseEstimator):
    """scikit-learn transformer for the additive basis expansion.

    the transformer is stateless apart from the input width seen in fit, so
    fit only validates the data and records the number of features.

    params: degree is the highest order, basis picks the function family.
    fitted attributes: n_features_in_ and n_features_out_.
    """

    def __init__(self, degree: int = 1, basis: BasisType | str = "standard") -> None:
        self.degree = degree
        self.basis = basis

    def fit(self, X: FloatArray, y: object = None) -> Self:
        """validate the parameters and the data, and record the input width.

        params: feature matrix, and an ignored target kept for the pipeline api.
        returns: the fitted transformer.
        raises: TypeError or ValueError on invalid parameters or data.
        """
        _check_degree(self.degree)
        kind = _as_basis(self.basis)
        checked = validate_data(self, X, dtype=np.float64)
        width = checked.shape[1]
        per_degree = 2 * width if kind is BasisType.FOURIER else width
        self.n_features_out_ = 1 + per_degree * self.degree
        return self

    def transform(self, X: FloatArray) -> FloatArray:
        """expand the features.

        params: feature matrix with the same number of columns as in fit.
        returns: the design matrix, bias column first.
        raises: NotFittedError before fit, ValueError when the number of
        columns differs from fit or the data is not finite.
        """
        check_is_fitted(self)
        checked = validate_data(self, X, reset=False, dtype=np.float64)
        return expand_basis(checked, self.degree, self.basis)

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> NDArray[np.object_]:
        """name the output columns.

        params: optional input names, which must match the fitted width.
        returns: array of column names, bias first.
        raises: ValueError when the given names have the wrong length.
        """
        check_is_fitted(self)
        names = self._input_names(input_features)
        labels = feature_names(names, self.degree, self.basis)
        return np.asarray(labels, dtype=object)

    def _input_names(self, input_features: Sequence[str] | None) -> list[str]:
        """pick the input column names from the argument, fit or defaults."""
        if input_features is not None:
            names = [str(name) for name in input_features]
        elif hasattr(self, "feature_names_in_"):
            names = [str(name) for name in self.feature_names_in_]
        else:
            names = [f"x{index}" for index in range(self.n_features_in_)]
        if len(names) != self.n_features_in_:
            raise ValueError(
                f"expected {self.n_features_in_} input names, got {len(names)}"
            )
        return names
