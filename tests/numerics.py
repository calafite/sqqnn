# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""conditioning aware tolerances for comparing least squares results.

the closed form neuron solves a linear least squares problem. no blas or
lapack build promises the same bits as another one, so a test that demands
bitwise equal solutions of such a problem checks the machine and not the
code. what is guaranteed is a perturbation bound: a backward stable solver
returns the exact answer of a problem whose data moved by a few units of
machine epsilon, and the answer moves by the condition number of the
problem times that amount.

bound used here. the fitted pre-activation changes by at most the solve
condition number times machine epsilon, relative to its own size. the output
of the neuron is tanh of the pre-activation, and tanh never stretches a
distance, so the same figure bounds the change of the output in absolute
terms. the solve condition number depends on how the weights are computed:

- without a penalty the weights come from the pseudo inverse, which drops
  every singular value below the cutoff of the maximum matrix dimension times
  machine epsilon, relative to the largest. the condition number is the
  largest singular value over the smallest one kept. the weights themselves
  would scale with its square, but the fitted values, which are all that a
  prediction uses, scale with the first power.
- with a ridge penalty the weights come from the normal equations, which
  square the condition number of the design. the matrix that is factorised
  has the singular values squared plus the penalty.

the tolerance is a safety factor times that bound, with a floor and a
ceiling. the floor keeps well conditioned problems at a tight tolerance. the
ceiling exists because a bound above it says nothing: an output error of one
percent is a wrong solver, not rounding. dropping the inverse tanh from the
solver, for example, moves the outputs by 0.86. when the ceiling applies, the
measured spread over seven openblas kernels (haswell, skylakex, sandybridge,
nehalem, prescott, zen and core2) was at most 2.4e-4, forty
times below it.

besides the bound, two checks do not depend on the platform: the residual
norm against the targets must agree with the legacy residual, and predicted
labels must agree except for samples whose legacy output is within the
tolerance of the decision boundary.

the bound covers the rows the model was fitted on. scores on held out rows,
such as cross validation, are counts of correct labels, and they can change by
a few samples when the design is ill conditioned or rank deficient, because a
held out row may lie outside the space spanned by the training rows.
"""

from dataclasses import dataclass

import numpy as np

from sqqnn._typing import FloatArray

EPSILON = float(np.finfo(np.float64).eps)
SAFETY_FACTOR = 16.0
TOLERANCE_FLOOR = 1e-9
TOLERANCE_CEILING = 1e-2


@dataclass(frozen=True)
class Conditioning:
    """condition number of a least squares solve and what follows from it.

    fields: the solve condition number, the absolute tolerance on the neuron
    output that follows from it, the numerical rank of the solve and the
    number of design columns.

    a design is rank deficient when the solve keeps fewer independent
    directions than the design has columns.
    its weights are then only fixed on the row space of the training rows. a
    new sample outside that space, such as a pixel that was constant in the
    training data, multiplies rounding noise in the weights, so held out
    predictions are sensitive even when the tolerance on the training rows is
    small.
    """

    number: float
    tolerance: float
    rank: int
    columns: int

    @property
    def deficient(self) -> bool:
        """whether the solve dropped at least one direction of the design."""
        return self.rank < self.columns


def _singular_values(design: FloatArray) -> FloatArray:
    """return the singular values of a design matrix, largest first.

    raises: ValueError for a matrix of only zeros, which has no condition
    number.
    """
    values: FloatArray = np.linalg.svd(design, compute_uv=False)
    if values.size == 0 or values[0] == 0.0:
        raise ValueError("a zero design matrix has no condition number")
    return values


def _pinv_condition(design: FloatArray) -> tuple[float, int]:
    """condition number and rank of the singular values the pseudo inverse keeps.

    the cutoff is the default of numpy: the largest matrix dimension times
    machine epsilon, relative to the largest singular value.
    """
    values = _singular_values(design)
    cutoff = max(design.shape) * EPSILON * values[0]
    kept = values[values > cutoff]
    return float(values[0] / kept[-1]), len(kept)


def _ridge_condition(design: FloatArray, l2_penalty: float) -> float:
    """condition number of the ridge normal equations.

    the smallest eigenvalue of the normal matrix is zero when the design has
    fewer rows than columns, so only the penalty is left in that case.
    """
    values = _singular_values(design)
    rows, columns = design.shape
    smallest = values[-1] ** 2 if rows >= columns else 0.0
    return float((values[0] ** 2 + l2_penalty) / (smallest + l2_penalty))


def output_tolerance(number: float) -> float:
    """turn a solve condition number into an absolute output tolerance.

    algorithm: safety factor times condition number times machine epsilon,
    raised to the floor and cut at the ceiling.
    """
    bound = SAFETY_FACTOR * number * EPSILON
    return min(TOLERANCE_CEILING, max(TOLERANCE_FLOOR, bound))


def conditioning(design: FloatArray, l2_penalty: float) -> Conditioning:
    """measure how sensitive the weights of a design matrix are to rounding.

    params: the design matrix, with its bias column, and the ridge penalty,
    where zero selects the pseudo inverse. a penalty makes the normal matrix
    invertible, so a penalised solve always has full rank.
    returns: the solve condition number, its tolerance and the rank.
    raises: ValueError for a zero design matrix or a negative penalty.
    """
    if l2_penalty < 0.0:
        raise ValueError(f"l2_penalty must not be negative, got {l2_penalty}")
    columns = design.shape[1]
    if l2_penalty == 0.0:
        number, rank = _pinv_condition(design)
    else:
        number, rank = _ridge_condition(design, l2_penalty), columns
    return Conditioning(number, output_tolerance(number), rank, columns)


def assert_outputs(actual: FloatArray, expected: FloatArray, tolerance: float) -> None:
    """require every output to be within the tolerance of the legacy output."""
    assert actual.shape == expected.shape, "output shapes differ"
    worst = float(np.max(np.abs(actual - expected)))
    assert worst <= tolerance, (
        f"largest output difference {worst:.3e} exceeds the tolerance {tolerance:.3e}"
    )


def assert_residual(
    actual: FloatArray, expected: FloatArray, targets: FloatArray, tolerance: float
) -> None:
    """require the residual norm against the targets to match the legacy one.

    the difference is taken relative to the legacy residual. a solver that
    is wrong, and not merely rounded differently, shows up here even when
    single outputs stay inside their tolerance.
    """
    ours = float(np.linalg.norm(actual - targets))
    legacy = float(np.linalg.norm(expected - targets))
    assert legacy > 0.0, "legacy residual is zero, nothing to compare"
    relative = abs(ours - legacy) / legacy
    assert relative <= tolerance, (
        f"residual {ours:.6f} differs from the legacy {legacy:.6f} by "
        f"{relative:.3e}, more than {tolerance:.3e}"
    )


def assert_labels(
    predicted: FloatArray, expected: FloatArray, tolerance: float
) -> None:
    """require equal signed labels except next to the decision boundary.

    the legacy label is plus one for a legacy output of zero or more. a
    sample may flip only when the magnitude of its legacy output is within
    the tolerance, because only then can rounding decide its sign.
    """
    legacy = np.where(expected >= 0.0, 1.0, -1.0)
    flipped = predicted != legacy
    margins = np.abs(expected[flipped])
    assert np.all(margins <= tolerance), (
        f"{int(np.sum(margins > tolerance))} labels differ away from the "
        f"decision boundary, the largest legacy output among them is "
        f"{float(margins.max()):.3e}"
    )


def assert_legacy_agreement(
    actual: FloatArray,
    expected: FloatArray,
    targets: FloatArray,
    predicted: FloatArray,
    solve: Conditioning,
) -> None:
    """run the three platform independent comparisons against legacy output.

    params: new outputs, legacy outputs, signed targets, new signed labels and
    the conditioning of the problem.
    raises: AssertionError naming the check that failed.
    """
    assert_outputs(actual, expected, solve.tolerance)
    assert_residual(actual, expected, targets, solve.tolerance)
    assert_labels(predicted, expected, solve.tolerance)
