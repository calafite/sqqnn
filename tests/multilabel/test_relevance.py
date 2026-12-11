# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""tests for binary relevance and its threshold tuning."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from multilabel_data import (
    FixedProbability,
    correlated,
    features_for,
    indicator_matrices,
    separable,
)
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.datasets import make_multilabel_classification
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from sqqnn.multilabel import BinaryRelevance
from sqqnn.multilabel._constant import ConstantClassifier
from sqqnn.multilabel._validation import IndicatorArray
from sqqnn.multilabel.relevance import (
    MIN_VALIDATION_POSITIVES,
    best_threshold,
    tunable_labels,
    tune_thresholds,
)
from sqqnn.neuron import SqqnnClassifier


def score_f1(truth: IndicatorArray, flags: np.ndarray) -> float:
    """f1 of one label from its counts, zero when it is undefined."""
    hits = float(np.sum((truth == 1) & flags))
    total = float(truth.sum() + flags.sum())
    return 2.0 * hits / total if total > 0 else 0.0


def has_positive(column: np.ndarray) -> bool:
    """tell whether a truth column holds at least one positive."""
    return bool(column.sum() > 0)


def test_threshold_between_two_clean_groups_is_their_midpoint() -> None:
    """scores that split the truth perfectly give the middle of the gap."""
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    truth = np.array([0, 0, 1, 1])
    assert best_threshold(truth, scores) == pytest.approx(0.5)


def test_threshold_moves_away_from_one_half_when_scores_are_low() -> None:
    """a model that never exceeds one half still gets a useful cut."""
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    truth = np.array([0, 0, 1, 1])
    assert best_threshold(truth, scores) == pytest.approx(0.25)


def test_threshold_predicts_everything_when_every_sample_is_positive() -> None:
    """the lower end of the candidates means every sample is positive."""
    scores = np.array([0.1, 0.2, 0.3])
    truth = np.ones(3, dtype=np.int64)
    assert best_threshold(truth, scores) == 0.0


def test_threshold_ties_go_to_the_candidate_nearest_one_half() -> None:
    """cuts that give the same partition tie, and the one nearest the middle wins."""
    scores = np.array([0.0, 0.8])
    truth = np.array([0, 1])
    assert best_threshold(truth, scores) == pytest.approx(0.4)


def test_equally_good_cuts_pick_the_one_nearest_one_half_from_either_end() -> None:
    """the winner of a tie is the nearest cut, not the first or the last one."""
    first_scores = np.array([0.1, 0.9, 0.5, 0.5, 0.7])
    first_truth = np.array([0, 1, 0, 1, 0])
    assert best_threshold(first_truth, first_scores) == pytest.approx(0.3)
    last_scores = np.array([0.9, 0.8, 0.0])
    last_truth = np.array([0, 1, 1])
    assert best_threshold(last_truth, last_scores) == pytest.approx(0.4)


@settings(deadline=None, max_examples=120)
@given(
    scores=arrays(
        np.float64,
        st.integers(2, 40),
        elements=st.floats(0.0, 1.0),
    ),
    flags=st.data(),
)
def test_chosen_threshold_beats_every_other_cut(
    scores: np.ndarray, flags: st.DataObject
) -> None:
    """no cut on a fine grid or at any score gets a higher f1 than the choice."""
    truth = flags.draw(
        arrays(np.int64, len(scores), elements=st.integers(0, 1)).filter(has_positive)
    )
    chosen = best_threshold(truth, scores)
    assert 0.0 <= chosen <= 1.0
    best = score_f1(truth, scores > chosen)
    others = np.concatenate([np.linspace(0.0, 1.0, 101), np.unique(scores)])
    for other in others:
        assert score_f1(truth, scores > other) <= best + 1e-12


def test_labels_without_enough_data_are_not_tunable() -> None:
    """a label needs enough validation positives and both values in training."""
    enough = MIN_VALIDATION_POSITIVES
    train = np.array([[1, 1, 0, 1]] * 3 + [[0, 1, 0, 0]] * 3)
    valid = np.zeros((10, 4), dtype=np.int64)
    valid[:enough, 0] = 1
    valid[: enough - 1, 1] = 1
    valid[:enough, 2] = 1
    valid[:enough, 3] = 1
    flags = tunable_labels(train, valid)
    assert_array_equal(flags, [True, False, False, True])


def test_a_label_needs_exactly_five_validation_positives() -> None:
    """four positives are too few to tune on, five are enough."""
    train = np.array([[1], [0]] * 5)
    four = np.zeros((10, 1), dtype=np.int64)
    four[:4, 0] = 1
    five = np.zeros((10, 1), dtype=np.int64)
    five[:5, 0] = 1
    assert_array_equal(tunable_labels(train, four), [False])
    assert_array_equal(tunable_labels(train, five), [True])


@pytest.mark.parametrize(("size", "seed"), [(0.25, 0), (0.4, 3), (0.6, 11)])
def test_tuned_thresholds_equal_an_independent_computation(
    size: float, seed: int
) -> None:
    """the split share and seed decide which rows tune each label threshold."""
    features, targets = make_multilabel_classification(
        n_samples=400, n_features=10, n_classes=4, random_state=0
    )
    rows = np.arange(len(features))
    train_rows, valid_rows = train_test_split(rows, test_size=size, random_state=seed)
    expected = []
    for column in targets.T:
        model = LogisticRegression(max_iter=500)
        model.fit(features[train_rows], column[train_rows])
        scores = model.predict_proba(features[valid_rows])[:, 1]
        expected.append(best_threshold(column[valid_rows], scores))
    thresholds = tune_thresholds(
        LogisticRegression(max_iter=500), features, targets, size, seed
    )
    assert_allclose(thresholds, expected)
    assert (thresholds != 0.5).any()


@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.9])
def test_a_probability_equal_to_the_threshold_is_absent(threshold: float) -> None:
    """the cut is strict, so a probability on the threshold leaves the label out."""
    features, targets = separable(30, 2, seed=0)
    model = BinaryRelevance(FixedProbability(threshold), threshold=threshold)
    assert not model.fit(features, targets).predict(features).any()
    above = BinaryRelevance(FixedProbability(threshold), threshold=threshold - 0.1)
    assert above.fit(features, targets).predict(features).all()


def test_rare_labels_keep_the_default_threshold() -> None:
    """a label with fewer positives than the minimum is not tuned."""
    features, targets = make_multilabel_classification(
        n_samples=300, n_features=6, n_classes=3, random_state=0
    )
    rare = np.zeros(len(targets), dtype=np.int64)
    rare[: MIN_VALIDATION_POSITIVES - 1] = 1
    targets = np.column_stack([targets, rare])
    thresholds = tune_thresholds(
        LogisticRegression(), features, targets, size=0.25, seed=0
    )
    assert thresholds[-1] == 0.5
    assert thresholds.shape == (4,)


def test_tuning_with_too_few_samples_raises() -> None:
    """one sample cannot be split into a training and a validation part."""
    with pytest.raises(ValueError, match="n_samples=1"):
        BinaryRelevance(LogisticRegression(), threshold="tuned").fit(
            np.zeros((1, 2)), np.ones((1, 2))
        )


def test_shapes_dtypes_and_default_learner() -> None:
    """predictions are int64 matrices of the target shape from sqqnn models."""
    features, targets = correlated(120, seed=0)
    model = BinaryRelevance().fit(features, targets)
    predictions = model.predict(features)
    assert predictions.shape == targets.shape
    assert predictions.dtype == np.int64
    assert set(np.unique(predictions)) <= {0, 1}
    assert len(model.model_.estimators_) == targets.shape[1]
    member = model.model_.estimators_[0].model_
    assert isinstance(member, SqqnnClassifier)
    probabilities = model.predict_proba(features)
    assert probabilities.shape == targets.shape
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()
    assert_array_equal(model.thresholds_, np.full(targets.shape[1], 0.5))
    assert model.n_features_in_ == features.shape[1]


@pytest.mark.parametrize("learner", [None, LogisticRegression()])
def test_perfectly_predictable_labels_are_recovered(
    learner: LogisticRegression | None,
) -> None:
    """labels that a linear model can separate are predicted without error."""
    features, targets = separable(200, 4, seed=1)
    model = BinaryRelevance(learner).fit(features, targets)
    assert_array_equal(model.predict(features), targets)


def test_matches_independent_binary_models() -> None:
    """each label equals the prediction of its own logistic regression."""
    features, targets = correlated(150, seed=2)
    model = BinaryRelevance(LogisticRegression(max_iter=500)).fit(features, targets)
    columns = [
        LogisticRegression(max_iter=500).fit(features, column).predict(features)
        for column in targets.T
    ]
    assert_array_equal(model.predict(features), np.column_stack(columns))


def test_fixed_thresholds_are_applied_strictly_above() -> None:
    """a threshold of zero predicts nearly everything, one predicts nothing."""
    features, targets = correlated(100, seed=3)
    everything = BinaryRelevance(LogisticRegression(), threshold=0.0)
    nothing = BinaryRelevance(LogisticRegression(), threshold=1.0)
    assert everything.fit(features, targets).predict(features).all()
    assert not nothing.fit(features, targets).predict(features).any()
    strict = BinaryRelevance(LogisticRegression(), threshold=0.9)
    default = BinaryRelevance(LogisticRegression())
    strict_total = strict.fit(features, targets).predict(features).sum()
    default_total = default.fit(features, targets).predict(features).sum()
    assert strict_total < default_total


def test_constant_labels_do_not_crash() -> None:
    """all zero and all one columns are predicted as constants."""
    features, targets = separable(60, 2, seed=4)
    targets = np.column_stack([targets, np.zeros(60), np.ones(60)]).astype(np.int64)
    for learner in (None, LogisticRegression()):
        model = BinaryRelevance(learner).fit(features, targets)
        predictions = model.predict(features)
        assert_array_equal(predictions[:, 2], np.zeros(60))
        assert_array_equal(predictions[:, 3], np.ones(60))
        assert isinstance(model.model_.estimators_[2].model_, ConstantClassifier)
        assert_array_equal(
            model.predict_proba(features)[:, 2:], np.tile([0, 1], (60, 1))
        )


def test_single_label_matrix_works() -> None:
    """one column is a valid indicator matrix."""
    features, targets = separable(40, 1, seed=5)
    model = BinaryRelevance().fit(features, targets)
    assert model.predict(features).shape == (40, 1)


def tuned_scores(base: LogisticRegression | None) -> tuple[float, float, float, float]:
    """macro f1 and exact match on held out data for fixed and tuned thresholds."""
    features, targets = make_multilabel_classification(
        n_samples=1500, n_features=20, n_classes=10, n_labels=2, random_state=0
    )
    split = train_test_split(features, targets, test_size=0.3, random_state=0)
    train_x, test_x, train_y, test_y = split
    fixed = BinaryRelevance(base).fit(train_x, train_y).predict(test_x)
    tuned_model = BinaryRelevance(base, threshold="tuned", random_state=0)
    tuned = tuned_model.fit(train_x, train_y).predict(test_x)
    return (
        float(f1_score(test_y, fixed, average="macro", zero_division=0)),
        float(f1_score(test_y, tuned, average="macro", zero_division=0)),
        float((fixed == test_y).all(axis=1).mean()),
        float((tuned == test_y).all(axis=1).mean()),
    )


@pytest.mark.parametrize("base", [None, LogisticRegression(max_iter=1000)])
def test_tuning_raises_macro_f1_and_lowers_exact_match(
    base: LogisticRegression | None,
) -> None:
    """the documented trade off: better macro f1, fewer fully correct rows."""
    fixed_f1, tuned_f1, fixed_match, tuned_match = tuned_scores(base)
    assert tuned_f1 > fixed_f1 + 0.02
    assert tuned_match < fixed_match


def test_tuning_is_reproducible_and_depends_on_the_seed() -> None:
    """equal seeds give equal thresholds, and the split follows the seed."""
    features, targets = make_multilabel_classification(
        n_samples=400, n_features=10, n_classes=5, random_state=0
    )
    learner = LogisticRegression(max_iter=500)
    first = BinaryRelevance(learner, threshold="tuned", random_state=1).fit(
        features, targets
    )
    second = BinaryRelevance(learner, threshold="tuned", random_state=1).fit(
        features, targets
    )
    other = BinaryRelevance(learner, threshold="tuned", random_state=2).fit(
        features, targets
    )
    assert_array_equal(first.thresholds_, second.thresholds_)
    assert not np.array_equal(first.thresholds_, other.thresholds_)
    assert ((first.thresholds_ >= 0.0) & (first.thresholds_ <= 1.0)).all()


def test_estimator_is_cloned_and_the_model_can_be_cloned() -> None:
    """the given learner stays unfitted and parameters survive a clone."""
    features, targets = correlated(80, seed=6)
    learner = SqqnnClassifier(degree=2)
    model = BinaryRelevance(learner, threshold="tuned", validation_size=0.4)
    model.fit(features, targets)
    assert not hasattr(learner, "pipeline_")
    copy = clone(model)
    assert copy.get_params()["estimator__degree"] == 2
    assert copy.get_params()["validation_size"] == 0.4
    assert not hasattr(copy, "model_")


@pytest.mark.parametrize(
    ("threshold", "error", "message"),
    [
        ("best", ValueError, "threshold must be a number or 'tuned'"),
        (1.5, ValueError, r"threshold must lie in \[0, 1\]"),
        (-0.1, ValueError, r"threshold must lie in \[0, 1\]"),
        (None, TypeError, "threshold must be a number"),
        (True, TypeError, "threshold must be a number"),
    ],
)
def test_invalid_thresholds_are_rejected(
    threshold: object, error: type[Exception], message: str
) -> None:
    """a threshold must be a number in zero to one or the word tuned."""
    features, targets = separable(20, 2, seed=7)
    model = BinaryRelevance(threshold=threshold)  # type: ignore[arg-type]
    with pytest.raises(error, match=message):
        model.fit(features, targets)


@pytest.mark.parametrize(
    "threshold", [np.float32(0.4), np.float64(0.4), np.int64(1), np.int64(0)]
)
def test_numpy_scalars_are_accepted_as_numbers(threshold: object) -> None:
    """grid searches pass numpy scalars, which count as numbers like plain ones."""
    features, targets = separable(20, 2, seed=7)
    model = BinaryRelevance(
        LogisticRegression(),
        threshold=threshold,  # type: ignore[arg-type]
        validation_size=np.float32(0.3),  # type: ignore[arg-type]
    )
    thresholds = model.fit(features, targets).thresholds_
    assert_allclose(thresholds, float(threshold))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("size", "error"),
    [(0.0, ValueError), (1.0, ValueError), (-0.5, ValueError), ("x", TypeError)],
)
def test_invalid_validation_sizes_are_rejected(size: object, error: type) -> None:
    """the validation share must be a number strictly between zero and one."""
    features, targets = separable(20, 2, seed=8)
    model = BinaryRelevance(validation_size=size)  # type: ignore[arg-type]
    with pytest.raises(error, match="validation_size"):
        model.fit(features, targets)


def test_invalid_targets_and_learners_are_rejected() -> None:
    """targets must be indicator matrices and learners need probabilities."""
    features, targets = separable(20, 2, seed=9)
    with pytest.raises(ValueError, match="binary indicator matrix"):
        BinaryRelevance().fit(features, targets[:, 0])
    with pytest.raises(ValueError, match="only the values 0 and 1"):
        BinaryRelevance().fit(features, targets * 2)
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        BinaryRelevance().fit(features, targets[:10])
    with pytest.raises(TypeError, match="needs predict_proba"):
        BinaryRelevance(LinearSVC()).fit(features, targets)


def test_prediction_needs_a_fit_and_matching_features() -> None:
    """predicting early or with a wrong feature count raises."""
    features, targets = separable(20, 2, seed=10)
    with pytest.raises(NotFittedError):
        BinaryRelevance().predict(features)
    model = BinaryRelevance().fit(features, targets)
    with pytest.raises(ValueError, match="features"):
        model.predict(features[:, :1])


@settings(deadline=None, max_examples=25)
@given(targets=indicator_matrices(), seed=st.integers(0, 1000))
def test_random_indicator_matrices_give_valid_predictions(
    targets: IndicatorArray, seed: int
) -> None:
    """any indicator matrix, constant columns included, fits and predicts."""
    features = features_for(targets, seed)
    model = BinaryRelevance().fit(features, targets)
    predictions = model.predict(features)
    assert predictions.shape == targets.shape
    assert predictions.dtype == np.int64
    assert set(np.unique(predictions)) <= {0, 1}
    constant = targets.min(axis=0) == targets.max(axis=0)
    assert_array_equal(predictions[:, constant], targets[:, constant])
    again = BinaryRelevance().fit(features, targets).predict(features)
    assert_array_equal(predictions, again)


@settings(deadline=None, max_examples=15)
@given(targets=indicator_matrices(), seed=st.integers(0, 1000))
def test_tuned_thresholds_stay_valid_on_random_matrices(
    targets: IndicatorArray, seed: int
) -> None:
    """tuning never crashes and keeps thresholds in range for any matrix."""
    features = features_for(targets, seed)
    model = BinaryRelevance(threshold="tuned", random_state=seed)
    model.fit(features, targets)
    assert model.thresholds_.shape == (targets.shape[1],)
    assert ((model.thresholds_ >= 0.0) & (model.thresholds_ <= 1.0)).all()
    assert model.predict(features).shape == targets.shape
