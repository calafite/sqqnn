# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""binary relevance: one independent binary classifier per label.

references: Tsoumakas and Katakis, "multi-label classification: an overview",
international journal of data warehousing and mining 3(3), 2007,
https://doi.org/10.4018/jdwm.2007070101. for the threshold choice: Fan and Lin,
"a study on threshold selection for multi-label classification", 2007,
https://www.csie.ntu.edu.tw/~cjlin/papers/threshold.pdf.

how it works: label j is a binary problem on its own column of the indicator
matrix, and its classifier sees all samples. a label is predicted present when
its probability is above a threshold. the threshold is 0.5, or it is tuned per
label. tuning holds out a validation part of the samples, fits on the rest,
and for each label picks the threshold with the best F1 score on the held out
part. the final classifiers are then refitted on all samples. a label with too
few positives in the held out part keeps the threshold 0.5, because an F1
curve from a handful of positives is mostly noise.

cost: L models trained on all samples, plus L models on the training part when
the thresholds are tuned. a prediction evaluates one model per label.

compatibility with the closed form sqqnn: every label is the paper classifier
on its own binary target, so the weights are the same closed form least
squares fit as in a binary problem. only the threshold on the probability of
the first basis state is chosen differently, which is classical post
processing. labels that are constant in the training data get a constant
predictor instead of a fit, see the constant module.

the probability returned for a label is the probability of the label being
present, which for sqqnn is the probability of measuring the first basis
state.
"""

from numbers import Real
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.utils.validation import check_is_fitted, validate_data

from sqqnn._random import SEED_LIMIT, RandomState, make_rng
from sqqnn._typing import FloatArray
from sqqnn.multiclass._validation import positive_probability
from sqqnn.multilabel._constant import ConstantFallback
from sqqnn.multilabel._validation import (
    IndicatorArray,
    check_indicator,
    multilabel_tags,
    resolve_learner,
)

__all__ = ["BinaryRelevance"]

TUNED = "tuned"
DEFAULT_THRESHOLD = 0.5
MIN_VALIDATION_POSITIVES = 5


def check_threshold(threshold: object) -> None:
    """validate the threshold parameter.

    raises: TypeError when it is neither a number nor the word tuned, and a
    value error when it is another word or a number outside zero to one.
    """
    if isinstance(threshold, str):
        if threshold != TUNED:
            raise ValueError(
                f"threshold must be a number or '{TUNED}', got {threshold!r}"
            )
        return
    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise TypeError(
            f"threshold must be a number or '{TUNED}', got {type(threshold).__name__}"
        )
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f"threshold must lie in [0, 1], got {threshold}")


def check_validation_size(size: object) -> float:
    """validate the share of samples held out to tune thresholds.

    returns: the share as a float.
    raises: TypeError for a non number, ValueError outside the open interval
    from zero to one.
    """
    if isinstance(size, bool) or not isinstance(size, Real):
        raise TypeError(f"validation_size must be a number, got {type(size).__name__}")
    value = float(size)
    if not 0.0 < value < 1.0:
        raise ValueError(f"validation_size must lie in (0, 1), got {size}")
    return value


def fit_relevance(
    learner: BaseEstimator, features: FloatArray, targets: IndicatorArray
) -> MultiOutputClassifier:
    """fit one classifier per label column.

    the scikit-learn meta-estimator clones the learner for every label, and
    the wrapper turns constant labels into constant predictors.

    params: an unfitted binary learner, features and the indicator matrix.
    returns: the fitted meta-estimator, whose members are in label order.
    """
    model = MultiOutputClassifier(ConstantFallback(learner))
    return model.fit(features, targets)


def positive_matrix(model: MultiOutputClassifier, features: FloatArray) -> FloatArray:
    """collect the probability of each label being present.

    returns: shape (n_samples, n_labels).
    """
    columns = [positive_probability(member, features) for member in model.estimators_]
    return np.column_stack(columns)


def best_threshold(truth: NDArray[np.int64], scores: FloatArray) -> float:
    """pick the threshold with the best F1 score for one label.

    purpose: choose where to cut a probability so the label is predicted when
    its probability is above the cut.
    invariants: the label has at least one positive. the rule is strictly
    above, so a candidate equal to a score leaves that sample negative.
    algorithm: the candidates are the midpoints between neighbouring distinct
    scores, plus zero and one for predicting everything or nothing. samples are
    sorted by score once, and a suffix sum of the truth gives the true
    positives for every candidate, so the cost is n log n. among equally good
    candidates the one nearest to 0.5 wins, which keeps the threshold stable.

    params: zero and one truth values and scores of the same length.
    returns: the threshold, in zero to one.
    """
    order = np.argsort(scores, kind="stable")
    ordered_scores = scores[order]
    ordered_truth = truth[order]
    suffix = np.concatenate([np.cumsum(ordered_truth[::-1])[::-1], [0]])
    levels = np.unique(scores)
    middles = (levels[:-1] + levels[1:]) / 2.0
    candidates = np.concatenate([[0.0], middles, [1.0]])
    start = np.searchsorted(ordered_scores, candidates, side="right")
    predicted = len(scores) - start
    hits = suffix[start]
    quality = 2.0 * hits / (predicted + truth.sum())
    best = candidates[quality == quality.max()]
    return float(best[np.argmin(np.abs(best - DEFAULT_THRESHOLD))])


def tunable_labels(train: IndicatorArray, valid: IndicatorArray) -> NDArray[np.bool_]:
    """tell which labels have enough data to tune a threshold.

    a label qualifies when the validation part holds at least the minimum
    number of positives and the training part holds both values. without both
    values the validation model would be a constant predictor, and its
    thresholds would say nothing about the refitted model.

    returns: one flag per label.
    """
    enough = valid.sum(axis=0) >= MIN_VALIDATION_POSITIVES
    positives = train.sum(axis=0)
    mixed = (positives > 0) & (positives < len(train))
    return np.asarray(enough & mixed)


def tune_thresholds(
    learner: BaseEstimator,
    features: FloatArray,
    targets: IndicatorArray,
    size: float,
    seed: int,
) -> FloatArray:
    """choose one threshold per label on an internal validation split.

    purpose: pick thresholds on samples that the tuning models did not see, so
    the F1 scores they are chosen by are not inflated by memorised samples.
    algorithm: split the rows once, fit on the training part, score the
    validation part, and pick the best threshold for each qualifying label.
    other labels keep the default threshold.

    params: unfitted learner, data, share of rows to hold out, and a seed.
    returns: shape (n_labels,).
    raises: ValueError when the split cannot leave both parts non empty.
    """
    rows = np.arange(len(features))
    train_rows, valid_rows = train_test_split(rows, test_size=size, random_state=seed)
    model = fit_relevance(learner, features[train_rows], targets[train_rows])
    scores = positive_matrix(model, features[valid_rows])
    truth = targets[valid_rows]
    flags = tunable_labels(targets[train_rows], truth)
    thresholds = np.full(targets.shape[1], DEFAULT_THRESHOLD)
    for label in np.flatnonzero(flags):
        thresholds[label] = best_threshold(truth[:, label], scores[:, label])
    return thresholds


class BinaryRelevance(ClassifierMixin, BaseEstimator):
    """multilabel classifier with one independent binary model per label.

    params: estimator is any binary classifier with predict_proba and defaults
    to the sqqnn classifier. threshold is a number in zero to one, or the word
    tuned for per label F1 thresholds. validation_size is the share of rows
    held out when tuning. random_state fixes the split.
    fitted attributes: model_, the fitted per label models, thresholds_ with
    one value per label, and n_features_in_.
    """

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        threshold: float | str = DEFAULT_THRESHOLD,
        validation_size: float = 0.25,
        random_state: RandomState = None,
    ) -> None:
        self.estimator = estimator
        self.threshold = threshold
        self.validation_size = validation_size
        self.random_state = random_state

    def __sklearn_tags__(self) -> Any:
        """declare the estimator as multilabel for the estimator checks."""
        return multilabel_tags(super().__sklearn_tags__())

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """fit one model per label and choose the thresholds.

        params: features and a binary indicator matrix of shape
        (n_samples, n_labels).
        returns: the fitted estimator.
        raises: ValueError for a target that is not an indicator matrix or for
        invalid parameters, TypeError for a learner without predict_proba.
        """
        features, raw = validate_data(self, X, y, multi_output=True)
        targets = check_indicator(raw)
        learner = resolve_learner(self.estimator)
        check_threshold(self.threshold)
        size = check_validation_size(self.validation_size)
        if isinstance(self.threshold, str):
            seed = int(make_rng(self.random_state).integers(SEED_LIMIT))
            thresholds = tune_thresholds(learner, features, targets, size, seed)
        else:
            thresholds = np.full(targets.shape[1], float(self.threshold))
        self.thresholds_ = thresholds
        self.model_ = fit_relevance(learner, features, targets)
        return self

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """give the probability that each label is present.

        returns: shape (n_samples, n_labels). this differs from the usual
        classifier layout of one column per class, because each label is its
        own binary problem.
        """
        check_is_fitted(self)
        features = validate_data(self, X, reset=False)
        return positive_matrix(self.model_, features)

    def predict(self, X: ArrayLike) -> IndicatorArray:
        """predict the indicator matrix.

        a label is present when its probability is strictly above its
        threshold.

        returns: shape (n_samples, n_labels) with dtype int64.
        """
        probabilities = self.predict_proba(X)
        return np.asarray(probabilities > self.thresholds_, dtype=np.int64)
