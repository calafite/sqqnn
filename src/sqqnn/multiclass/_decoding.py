# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""pure decoders that combine pair outputs into class scores.

every function here reads probabilities of the first class of each pair, in
the pair order of a layout, and has no state. they are the only place where
the pairwise reductions differ, which keeps each rule small and testable on
hand made probability tables.

conventions: the expectation of a pair is two times its probability minus one,
so it lies in minus one to one and is the expectation value of the qubit for
the sqqnn classifier. a pair that is exactly undecided goes to the lower class
index, and arg max ties go to the lowest class index.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from sqqnn._typing import FloatArray
from sqqnn.multiclass._pairwise import NEUTRAL_PROBABILITY, PairLayout
from sqqnn.multiclass._validation import clip_probabilities

__all__ = [
    "DagEvaluator",
    "coupled_probabilities",
    "dag_winners",
    "expectation_sums",
    "expectations",
    "vote_counts",
    "vote_scores",
]

DagEvaluator = Callable[[int, NDArray[np.intp]], FloatArray]

COUPLING_CHUNK = 4096
TIE_WEIGHT = 3.0


def expectations(probabilities: FloatArray) -> FloatArray:
    """map probabilities of the first class onto expectations in minus one to one."""
    return np.asarray(2.0 * probabilities - 1.0)


def expectation_sums(pair_expectations: FloatArray, layout: PairLayout) -> FloatArray:
    """sum the pair expectations into one score per class.

    a pair adds its expectation to its first class and subtracts it from its
    second class, so the scores of a sample add up to zero.

    params: shape (n_samples, n_pairs) and the pair layout.
    returns: shape (n_samples, n_classes).
    """
    return np.asarray(pair_expectations @ layout.signed)


def vote_counts(pair_expectations: FloatArray, layout: PairLayout) -> NDArray[np.intp]:
    """count the pair wins of every class.

    each pair gives one vote to its first class when its expectation is not
    negative and to its second class otherwise. every sample therefore holds
    exactly n_pairs votes.

    returns: shape (n_samples, n_classes).
    """
    first_hot = np.clip(layout.signed, 0.0, None)
    second_hot = np.clip(-layout.signed, 0.0, None)
    first_wins = (pair_expectations >= 0.0).astype(np.float64)
    counts = first_wins @ first_hot + (1.0 - first_wins) @ second_hot
    return np.rint(counts).astype(np.intp)


def vote_scores(votes: NDArray[np.intp], sums: FloatArray) -> FloatArray:
    """combine votes with expectation sums so that ties are broken by the sums.

    the sums are squeezed into an interval that is narrower than one vote, so
    they never change the order of different vote counts and only order the
    classes that have the same count. the squeeze is increasing, so the order
    among tied classes is the order of the sums.

    returns: shape (n_samples, n_classes), votes plus a part below one third.
    """
    squeezed = sums / (TIE_WEIGHT * (np.abs(sums) + 1.0))
    return np.asarray(votes + squeezed)


def _couple_block(probabilities: FloatArray, layout: PairLayout) -> FloatArray:
    """solve the coupling problem for a block of samples.

    algorithm: build the table of pairwise ratios, where the entry of class i
    against class j is the probability of i given that the sample is i or j.
    the quantity to minimise is the sum over ordered class pairs of the squared
    gap between two products: the ratio of j against i times the probability
    of i, and the ratio of i against j times the probability of j. with the
    constraint that the probabilities sum to one, the minimiser solves one
    bordered linear system per sample.

    params: shape (n_samples, n_pairs) and the pair layout.
    returns: shape (n_samples, n_classes), rows sum to one. entries may be
    slightly negative by rounding, which the caller removes.
    raises: numpy.linalg.LinAlgError when a system is singular.
    """
    n_samples = len(probabilities)
    n_classes = layout.n_classes
    clipped = clip_probabilities(probabilities)
    ratios = np.zeros((n_samples, n_classes, n_classes))
    ratios[:, layout.first, layout.second] = clipped
    ratios[:, layout.second, layout.first] = 1.0 - clipped
    quadratic = -ratios.swapaxes(1, 2) * ratios
    diagonal = (ratios**2).sum(axis=1)
    quadratic[:, np.arange(n_classes), np.arange(n_classes)] = diagonal
    system = np.zeros((n_samples, n_classes + 1, n_classes + 1))
    system[:, :n_classes, :n_classes] = quadratic
    system[:, :n_classes, n_classes] = 1.0
    system[:, n_classes, :n_classes] = 1.0
    right = np.zeros((n_samples, n_classes + 1, 1))
    right[:, n_classes, 0] = 1.0
    solution = np.linalg.solve(system, right)[:, :n_classes, 0]
    return np.asarray(solution)


def coupled_probabilities(probabilities: FloatArray, layout: PairLayout) -> FloatArray:
    """estimate class probabilities from pair probabilities by coupling.

    this is method two of Wu, Lin and Weng (2004). the solution of the
    equality constrained problem is already non negative in exact arithmetic,
    so the final clip only removes rounding noise before the result is
    renormalised to sum to one.

    invariants: with pair probabilities that are consistent, meaning pair
    (i, j) equals p_i over p_i plus p_j for some p, the coupling returns that
    p. a pair probability is clipped away from zero and one first.

    params: shape (n_samples, n_pairs) and the pair layout.
    returns: shape (n_samples, n_classes), rows sum to one.
    raises: numpy.linalg.LinAlgError when a system is singular, which cannot
    happen for clipped probabilities.
    """
    n_samples = len(probabilities)
    result = np.empty((n_samples, layout.n_classes))
    for start in range(0, n_samples, COUPLING_CHUNK):
        stop = min(start + COUPLING_CHUNK, n_samples)
        result[start:stop] = _couple_block(probabilities[start:stop], layout)
    result = np.clip(result, 0.0, None)
    totals = result.sum(axis=1, keepdims=True)
    assert (totals > 0.0).all(), "coupling produced an all zero row"
    return np.asarray(result / totals)


def dag_winners(
    layout: PairLayout, n_samples: int, evaluate: DagEvaluator
) -> NDArray[np.intp]:
    """walk the decision dag for every sample.

    algorithm: every sample keeps an interval of candidate classes that starts
    as all of them. at each step the lowest and the highest candidate meet in
    their pair model and the loser leaves the interval, so after n_classes
    minus one steps one class is left. dropping an end keeps the interval
    contiguous, so the state is two indices per sample. at each step samples
    are grouped by pair, and each pair model runs once on its group.

    params: the pair layout, the number of samples, and a function that gives
    the probability of the first class of a pair for the given sample rows.
    returns: the winning class index of every sample.
    """
    lower = np.zeros(n_samples, dtype=np.intp)
    upper = np.full(n_samples, layout.n_classes - 1, dtype=np.intp)
    for _ in range(layout.n_classes - 1):
        positions = layout.lookup[lower, upper]
        for position in np.unique(positions):
            rows = np.flatnonzero(positions == position)
            probability = evaluate(int(position), rows)
            first_wins = probability >= NEUTRAL_PROBABILITY
            upper[rows[first_wins]] -= 1
            lower[rows[~first_wins]] += 1
    assert (lower == upper).all(), "the dag must end with one candidate"
    return lower
