# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for the pure pairwise decoders, including hypothesis properties."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray

from sqqnn._typing import FloatArray
from sqqnn.multiclass import _decoding
from sqqnn.multiclass._decoding import (
    DagEvaluator,
    coupled_probabilities,
    dag_winners,
    expectation_sums,
    expectations,
    vote_counts,
    vote_scores,
)
from sqqnn.multiclass._pairwise import PairLayout, make_layout
from sqqnn.multiclass._validation import PROBABILITY_FLOOR

N_CLASSES = st.integers(min_value=2, max_value=8)


def consistent_pairs(weights: FloatArray, layout: PairLayout) -> FloatArray:
    """pair probabilities that come from one class distribution, one row."""
    first = weights[layout.first]
    second = weights[layout.second]
    return np.asarray((first / (first + second))[None, :])


def table_of_probabilities(n_classes: int, rows: int, seed: int) -> FloatArray:
    """random pair probabilities that include exact ties and extreme values."""
    generator = np.random.default_rng(seed)
    layout = make_layout(n_classes)
    table = generator.random((rows, layout.n_pairs))
    table[generator.random(table.shape) < 0.2] = 0.5
    table[generator.random(table.shape) < 0.1] = 0.0
    table[generator.random(table.shape) < 0.1] = 1.0
    return table


def test_expectation_maps_the_unit_interval_onto_minus_one_to_one() -> None:
    """zero, one half and one map to minus one, zero and one."""
    values = expectations(np.array([0.0, 0.5, 1.0]))
    assert_array_equal(values, [-1.0, 0.0, 1.0])


def test_sums_and_votes_on_a_hand_made_table() -> None:
    """three classes, with class one beating both others and class zero beating two."""
    layout = make_layout(3)
    pair_values = expectations(np.array([[0.25, 0.9, 0.75]]))
    assert_allclose(expectation_sums(pair_values, layout), [[0.3, 1.0, -1.3]])
    assert_array_equal(vote_counts(pair_values, layout), [[1, 2, 0]])


def test_a_cycle_of_votes_is_broken_by_the_expectation_sums() -> None:
    """each class wins one pair, so only the sums can tell the classes apart."""
    layout = make_layout(3)
    pair_values = expectations(np.array([[0.25, 0.5, 0.0]]))
    votes = vote_counts(pair_values, layout)
    assert_array_equal(votes, [[1, 1, 1]])
    sums = expectation_sums(pair_values, layout)
    assert_allclose(sums, [[-0.5, -0.5, 1.0]])
    assert vote_scores(votes, sums).argmax() == 2


@settings(deadline=None, max_examples=60)
@given(n_classes=N_CLASSES, rows=st.integers(1, 20), seed=st.integers(0, 10_000))
def test_property_vote_totals_equal_the_number_of_pairs(
    n_classes: int, rows: int, seed: int
) -> None:
    """every sample hands out exactly one vote per pair, whatever the outputs."""
    layout = make_layout(n_classes)
    pair_values = expectations(table_of_probabilities(n_classes, rows, seed))
    votes = vote_counts(pair_values, layout)
    assert votes.shape == (rows, n_classes)
    assert_array_equal(votes.sum(axis=1), np.full(rows, layout.n_pairs))
    assert votes.min() >= 0
    assert votes.max() <= n_classes - 1


@settings(deadline=None, max_examples=60)
@given(n_classes=N_CLASSES, rows=st.integers(1, 20), seed=st.integers(0, 10_000))
def test_property_expectation_sums_add_up_to_zero(
    n_classes: int, rows: int, seed: int
) -> None:
    """each pair moves score from one class to the other, so rows sum to zero."""
    layout = make_layout(n_classes)
    pair_values = expectations(table_of_probabilities(n_classes, rows, seed))
    sums = expectation_sums(pair_values, layout)
    assert_allclose(sums.sum(axis=1), 0.0, atol=1e-12)


@settings(deadline=None, max_examples=60)
@given(n_classes=N_CLASSES, rows=st.integers(1, 20), seed=st.integers(0, 10_000))
def test_property_vote_scores_keep_the_vote_order_and_break_ties_by_sums(
    n_classes: int, rows: int, seed: int
) -> None:
    """a class with more votes always outscores one with fewer."""
    layout = make_layout(n_classes)
    pair_values = expectations(table_of_probabilities(n_classes, rows, seed))
    votes = vote_counts(pair_values, layout)
    sums = expectation_sums(pair_values, layout)
    scores = vote_scores(votes, sums)
    assert_array_equal(np.floor(scores + 0.5).astype(int), votes)
    for row in range(rows):
        for left in range(n_classes):
            for right in range(n_classes):
                if votes[row, left] > votes[row, right]:
                    assert scores[row, left] > scores[row, right]
                if (
                    votes[row, left] == votes[row, right]
                    and sums[row, left] > sums[row, right]
                ):
                    assert scores[row, left] > scores[row, right]


@settings(deadline=None, max_examples=80)
@given(
    weights=st.lists(st.floats(min_value=0.02, max_value=1.0), min_size=2, max_size=8)
)
def test_property_coupling_recovers_consistent_probabilities(
    weights: list[float],
) -> None:
    """pair probabilities that come from a distribution give that distribution back."""
    distribution = np.array(weights) / np.sum(weights)
    layout = make_layout(len(weights))
    pairs = consistent_pairs(distribution, layout)
    recovered = coupled_probabilities(pairs, layout)
    assert_allclose(recovered[0], distribution, atol=1e-7)


@settings(deadline=None, max_examples=60)
@given(n_classes=N_CLASSES, rows=st.integers(1, 20), seed=st.integers(0, 10_000))
def test_property_coupling_gives_a_probability_vector(
    n_classes: int, rows: int, seed: int
) -> None:
    """for any pair outputs, including ties and extremes, rows are distributions."""
    layout = make_layout(n_classes)
    table = table_of_probabilities(n_classes, rows, seed)
    result = coupled_probabilities(table, layout)
    assert result.shape == (rows, n_classes)
    assert result.min() >= 0.0
    assert_allclose(result.sum(axis=1), 1.0, atol=1e-12)


def test_coupling_with_two_classes_returns_the_pair_probability() -> None:
    """a single pair needs no coupling."""
    layout = make_layout(2)
    result = coupled_probabilities(np.array([[0.8], [0.3]]), layout)
    assert_allclose(result, [[0.8, 0.2], [0.3, 0.7]])


def test_coupling_with_certain_pairs_picks_the_winner() -> None:
    """pair outputs of one and zero give the dominating class nearly all mass."""
    layout = make_layout(3)
    result = coupled_probabilities(np.array([[1.0, 1.0, 1.0]]), layout)
    assert result[0].argmax() == 0
    assert result[0, 0] > 0.99


def test_coupling_is_the_same_across_block_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """splitting samples into blocks does not change the answer."""
    layout = make_layout(4)
    table = table_of_probabilities(4, 25, seed=7)
    whole = coupled_probabilities(table, layout)
    monkeypatch.setattr(_decoding, "COUPLING_CHUNK", 4)
    assert_allclose(coupled_probabilities(table, layout), whole)


def test_coupling_clips_certain_pairs_away_from_zero_and_one() -> None:
    """a pair output of exactly one is treated as one minus the probability floor."""
    layout = make_layout(2)
    result = coupled_probabilities(np.array([[1.0], [0.0]]), layout)
    floor = PROBABILITY_FLOOR
    assert_allclose(result, [[1.0 - floor, floor], [floor, 1.0 - floor]], atol=1e-12)


def test_coupling_with_certain_pairs_keeps_every_class_possible() -> None:
    """no class gets exactly zero probability, so no log or ratio can break."""
    layout = make_layout(4)
    result = coupled_probabilities(np.ones((1, layout.n_pairs)), layout)
    assert (result > 0.0).all()


def test_coupling_of_no_samples_is_empty() -> None:
    """an empty batch gives an empty result with the right width."""
    layout = make_layout(3)
    result = coupled_probabilities(np.empty((0, 3)), layout)
    assert result.shape == (0, 3)


def rank_evaluator(
    ranks: FloatArray, layout: PairLayout, calls: list[int]
) -> DagEvaluator:
    """build a dag evaluator from a total order per sample, counting rows."""

    def evaluate(position: int, rows: NDArray[np.intp]) -> FloatArray:
        """the better ranked class of the pair wins with probability 0.9."""
        calls.append(len(rows))
        first = ranks[rows, layout.first[position]]
        second = ranks[rows, layout.second[position]]
        return np.where(first > second, 0.9, 0.1)

    return evaluate


@settings(deadline=None, max_examples=60)
@given(n_classes=N_CLASSES, rows=st.integers(1, 15), seed=st.integers(0, 10_000))
def test_property_dag_agrees_with_votes_when_outcomes_are_transitive(
    n_classes: int, rows: int, seed: int
) -> None:
    """a total order makes the dag winner the top class, which also wins the vote."""
    generator = np.random.default_rng(seed)
    ranks = np.array(
        [generator.permutation(n_classes) for _ in range(rows)], dtype=float
    )
    layout = make_layout(n_classes)
    calls: list[int] = []
    winners = dag_winners(layout, rows, rank_evaluator(ranks, layout, calls))
    assert_array_equal(winners, ranks.argmax(axis=1))
    first_wins = ranks[:, layout.first] > ranks[:, layout.second]
    votes = vote_counts(np.where(first_wins, 0.8, -0.8), layout)
    assert_array_equal(votes.argmax(axis=1), winners)
    assert sum(calls) == rows * (n_classes - 1)


def test_dag_without_samples_returns_nothing() -> None:
    """an empty batch never calls a pair model."""
    layout = make_layout(3)
    calls: list[int] = []
    ranks = np.empty((0, 3))
    winners = dag_winners(layout, 0, rank_evaluator(ranks, layout, calls))
    assert winners.shape == (0,)
    assert calls == []


def test_dag_sends_an_undecided_pair_to_the_lower_class() -> None:
    """with every pair at one half the first class always survives."""
    layout = make_layout(5)

    def undecided(position: int, rows: NDArray[np.intp]) -> FloatArray:
        """an output of exactly one half for every row."""
        return np.full(len(rows), 0.5)

    assert_array_equal(dag_winners(layout, 3, undecided), [0, 0, 0])


@pytest.mark.parametrize(
    ("n_classes", "table", "asked", "winner"),
    [
        (3, [0.9, 0.1, 0.9], [1, 2], 1),
        (4, [0.9, 0.9, 0.9, 0.9, 0.9, 0.9], [2, 1, 0], 0),
        (4, [0.1, 0.9, 0.9, 0.9, 0.9, 0.9], [2, 1, 0], 1),
        (4, [0.9, 0.1, 0.9, 0.1, 0.9, 0.9], [2, 1, 3], 2),
    ],
)
def test_dag_asks_first_against_last_and_drops_the_loser(
    n_classes: int, table: list[float], asked: list[int], winner: int
) -> None:
    """cyclic outcomes expose which pairs are asked, in which order, and who stays.

    the table gives the probability of the first class of each pair, in pair
    order, and the cycle in the first case makes the answer depend on the walk.
    """
    layout = make_layout(n_classes)
    sequence: list[int] = []

    def evaluate(position: int, rows: NDArray[np.intp]) -> FloatArray:
        """record the asked pair and answer from the table."""
        sequence.append(position)
        return np.full(len(rows), table[position])

    assert_array_equal(dag_winners(layout, 2, evaluate), [winner, winner])
    assert sequence == asked
