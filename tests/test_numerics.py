# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the conditioning aware comparison helpers.

the helpers decide when a legacy differential test passes, so they get their
own tests: the condition numbers are checked on matrices where the answer is
known, and the comparison is shown to accept rounding level differences and to
reject a solver that is wrong. the wrong solvers below are mutants of the
closed form neuron, kept in the suite as a permanent mutation check.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.datasets import load_breast_cancer

from conftest import GoldenLoader
from numerics import (
    EPSILON,
    TOLERANCE_CEILING,
    TOLERANCE_FLOOR,
    assert_labels,
    assert_legacy_agreement,
    assert_outputs,
    assert_residual,
    conditioning,
    output_tolerance,
)
from sqqnn._typing import FloatArray
from sqqnn.neuron import SqqnnClassifier


def diagonal_design(values: list[float]) -> FloatArray:
    """build a square design whose singular values are the given values."""
    return np.diag(np.array(values, dtype=np.float64))


def legacy_case(
    golden: GoldenLoader, degree: int, l2_penalty: float, scale: bool
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """return the design, the signed targets and the golden outputs of one case."""
    features, labels = load_breast_cancer(return_X_y=True)
    signed = np.where(labels == 0, -1.0, 1.0)
    model = SqqnnClassifier(degree=degree, l2_penalty=l2_penalty, scale=scale)
    design = model.fit(features, signed).pipeline_[:-1].transform(features)
    key = f"wbcd_d{degree}_l{int(l2_penalty > 0)}_s{int(scale)}"
    return design, signed, golden("classification")[key]


def mutant_outputs(
    design: FloatArray,
    targets: FloatArray,
    l2_penalty: float,
    *,
    inverse: bool = True,
    penalty_factor: float = 1.0,
) -> FloatArray:
    """solve like the closed form neuron, with optional deliberate mistakes.

    with the default arguments this is the correct solver. turning off the
    inverse activation or scaling the penalty gives a wrong solver.
    """
    limit = 1.0 - 1e-16
    clipped = np.clip(targets, -limit, limit)
    linear = np.arctanh(clipped) if inverse else clipped
    if l2_penalty == 0.0:
        weights = np.linalg.pinv(design) @ linear
    else:
        penalty = l2_penalty * penalty_factor
        gram = design.T @ design + penalty * np.eye(design.shape[1])
        weights = np.linalg.solve(gram, design.T @ linear)
    return np.asarray(np.tanh(design @ weights))


def test_condition_of_a_diagonal_design_is_the_singular_value_ratio() -> None:
    """singular values one and one thousandth give a condition number of 1000."""
    solve = conditioning(diagonal_design([1.0, 1e-3]), 0.0)
    assert_allclose(solve.number, 1e3)


def test_pinv_condition_ignores_singular_values_below_the_cutoff() -> None:
    """a singular value below the pseudo inverse cutoff is not counted."""
    design = diagonal_design([1.0, 1e-2, 1e-20])
    assert_allclose(conditioning(design, 0.0).number, 1e2)


def test_pinv_cutoff_matches_the_pseudo_inverse_of_numpy() -> None:
    """the singular values kept here are the ones the pseudo inverse keeps."""
    design = diagonal_design([1.0, 1e-2, 1e-20])
    kept = np.diag([1.0, 1e2, 0.0])
    assert_allclose(np.linalg.pinv(design), kept)


def test_pinv_rank_matches_numpy_on_a_rank_deficient_design(
    golden: GoldenLoader,
) -> None:
    """on the unscaled degree three design the kept count equals the numpy rank."""
    design, _, _ = legacy_case(golden, 3, 0.0, False)
    values = np.linalg.svd(design, compute_uv=False)
    solve = conditioning(design, 0.0)
    rank = int(np.linalg.matrix_rank(design))
    assert rank < design.shape[1]
    assert_allclose(solve.number, values[0] / values[rank - 1])


def test_ridge_condition_uses_the_squared_singular_values() -> None:
    """ridge condition is the squared spread with the penalty added to both ends."""
    design = diagonal_design([10.0, 1.0])
    assert_allclose(conditioning(design, 1.0).number, 101.0 / 2.0)


def test_ridge_condition_of_a_wide_design_is_bounded_by_the_penalty() -> None:
    """a design with fewer rows than columns is bounded by the penalty."""
    design = np.array([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    assert_allclose(conditioning(design, 2.0).number, (16.0 + 2.0) / 2.0)


def test_rank_and_deficiency_follow_the_solver(golden: GoldenLoader) -> None:
    """a rank deficient design is flagged, and a penalty always has full rank."""
    deficient, _, _ = legacy_case(golden, 3, 0.0, False)
    solve = conditioning(deficient, 0.0)
    assert solve.deficient
    assert solve.rank < solve.columns == 91
    assert not conditioning(deficient, 1e-3).deficient
    full, _, _ = legacy_case(golden, 3, 0.0, True)
    assert not conditioning(full, 0.0).deficient


def test_conditioning_rejects_invalid_input() -> None:
    """a negative penalty and a zero matrix are errors, not silent numbers."""
    with pytest.raises(ValueError, match="must not be negative"):
        conditioning(diagonal_design([1.0, 1.0]), -1.0)
    with pytest.raises(ValueError, match="zero design"):
        conditioning(np.zeros((3, 2)), 0.0)


def test_tolerance_has_a_floor_and_a_ceiling() -> None:
    """well conditioned problems keep the floor and hopeless ones the ceiling."""
    assert output_tolerance(1.0) == TOLERANCE_FLOOR
    assert output_tolerance(1e30) == TOLERANCE_CEILING
    middle = output_tolerance(1e12)
    assert TOLERANCE_FLOOR < middle < TOLERANCE_CEILING
    assert middle > output_tolerance(1e11)


def test_tolerance_scales_with_condition_times_epsilon() -> None:
    """between the floor and the ceiling the tolerance is linear in the condition."""
    ratio = output_tolerance(2e12) / output_tolerance(1e12)
    assert_allclose(ratio, 2.0)
    assert output_tolerance(1e12) >= 1e12 * EPSILON


@pytest.mark.parametrize(
    ("degree", "l2_penalty", "scale", "tight"),
    [
        (1, 0.0, True, True),
        (3, 0.0, True, True),
        (1, 1e-3, True, True),
        (2, 0.0, False, False),
        (3, 0.0, False, False),
    ],
)
def test_golden_cases_pass_with_the_correct_solver(
    golden: GoldenLoader, degree: int, l2_penalty: float, scale: bool, tight: bool
) -> None:
    """the correct solver passes, and scaled designs keep the tight tolerance."""
    design, targets, expected = legacy_case(golden, degree, l2_penalty, scale)
    solve = conditioning(design, l2_penalty)
    assert (solve.tolerance <= 1e-8) is tight
    actual = mutant_outputs(design, targets, l2_penalty)
    predicted = np.where(actual > 0.0, 1.0, -1.0)
    assert_legacy_agreement(actual, expected, targets, predicted, solve)


@pytest.mark.parametrize(
    ("degree", "scale"), [(1, True), (3, True), (2, False), (3, False)]
)
def test_mutant_without_inverse_activation_is_rejected(
    golden: GoldenLoader, degree: int, scale: bool
) -> None:
    """dropping the inverse tanh fails even on the most ill conditioned design."""
    design, targets, expected = legacy_case(golden, degree, 0.0, scale)
    solve = conditioning(design, 0.0)
    actual = mutant_outputs(design, targets, 0.0, inverse=False)
    predicted = np.where(actual > 0.0, 1.0, -1.0)
    with pytest.raises(AssertionError, match="output difference"):
        assert_outputs(actual, expected, solve.tolerance)
    with pytest.raises(AssertionError, match="residual"):
        assert_residual(actual, expected, targets, solve.tolerance)
    with pytest.raises(AssertionError):
        assert_legacy_agreement(actual, expected, targets, predicted, solve)


def test_mutant_with_a_wrong_penalty_is_rejected_when_well_conditioned(
    golden: GoldenLoader,
) -> None:
    """a ridge penalty that is twice too large is caught at the tight tolerance."""
    design, targets, expected = legacy_case(golden, 1, 1e-3, True)
    solve = conditioning(design, 1e-3)
    actual = mutant_outputs(design, targets, 1e-3, penalty_factor=2.0)
    with pytest.raises(AssertionError, match="output difference"):
        assert_outputs(actual, expected, solve.tolerance)


def test_rounding_sized_noise_is_accepted_and_larger_noise_is_not() -> None:
    """noise just inside the tolerance passes and noise just outside fails."""
    expected = np.linspace(-0.9, 0.9, 50)
    tolerance = 1e-6
    assert_outputs(expected + 0.5 * tolerance, expected, tolerance)
    with pytest.raises(AssertionError, match="exceeds the tolerance"):
        assert_outputs(expected + 2.0 * tolerance, expected, tolerance)


def test_output_shapes_must_match() -> None:
    """outputs of different shapes are never silently broadcast."""
    with pytest.raises(AssertionError, match="shapes differ"):
        assert_outputs(np.zeros(3), np.zeros((3, 1)), 1e-6)


def test_residual_check_rejects_a_worse_fit() -> None:
    """a residual that differs from the legacy one by more than the tolerance fails."""
    targets = np.array([1.0, -1.0, 1.0, -1.0])
    expected = np.array([0.9, -0.9, 0.9, -0.9])
    assert_residual(expected, expected, targets, 1e-9)
    with pytest.raises(AssertionError, match="residual"):
        assert_residual(np.zeros(4), expected, targets, 1e-2)


def test_residual_check_needs_a_nonzero_legacy_residual() -> None:
    """a perfect legacy fit gives nothing to compare against and is reported."""
    targets = np.array([1.0, -1.0])
    with pytest.raises(AssertionError, match="nothing to compare"):
        assert_residual(targets, targets, targets, 1e-2)


def test_labels_may_flip_only_next_to_the_boundary() -> None:
    """a flip inside the margin is allowed, a flip far from it is not."""
    expected = np.array([-0.9, -1e-12, 1e-12, 0.9])
    flipped_near = np.array([-1.0, 1.0, -1.0, 1.0])
    assert_labels(flipped_near, expected, 1e-9)
    flipped_far = np.array([1.0, 1.0, 1.0, 1.0])
    with pytest.raises(AssertionError, match="away from the decision boundary"):
        assert_labels(flipped_far, expected, 1e-9)


def test_labels_must_agree_where_the_legacy_output_is_clear() -> None:
    """with no margin, any flipped label of a nonzero legacy output is reported."""
    expected = np.array([0.0, 0.5, -0.5])
    assert_labels(np.array([1.0, 1.0, -1.0]), expected, 0.0)
    with pytest.raises(AssertionError, match="1 labels differ"):
        assert_labels(np.array([1.0, -1.0, -1.0]), expected, 0.0)
