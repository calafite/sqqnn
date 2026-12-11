# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""pairwise reductions: one versus one, pairwise coupling and decision dag.

references:

- one versus one: Hsu and Lin, "a comparison of methods for multiclass support
  vector machines", IEEE transactions on neural networks 13(2), 2002, 415-425.
  https://www.csie.ntu.edu.tw/~cjlin/papers/multisvm.pdf
- the vote and the coupling idea: Friedman, "another approach to polychotomous
  classification", technical report, Stanford university, 1996, and Hastie
  and Tibshirani, "classification by pairwise coupling", annals of statistics
  26(2), 1998, 451-471.
- the coupling solver: Wu, Lin and Weng, "probability estimates for
  multi-class classification by pairwise coupling", journal of machine
  learning research 5, 2004, 975-1005. https://www.jmlr.org/papers/v5/wu04a.html
- decision dag: Platt, Cristianini and Shawe-Taylor, "large margin DAGs for
  multiclass classification", advances in neural information processing
  systems 12, 2000, 547-553.

how it works: for K classes, one binary classifier is trained per pair of
classes, on the samples of those two classes only. the three reductions share
this fitted structure and differ in how a sample is decoded.

- one versus one combines all pair outputs. a vote counts which class wins each
  pair. the expectation sum adds the pair expectations, two times the pair
  probability minus one, and is the better measured rule, because it keeps the
  confidence that a vote throws away.
- pairwise coupling estimates class probabilities that best explain the pair
  probabilities, by solving a small linear system, and predicts the most
  probable class.
- the decision dag keeps a list of candidate classes and lets the first and
  the last candidate meet in their pair model. the loser leaves the list, so
  one class remains after K minus one steps.

cost: all three train K times K minus one over two models, each on the samples
of two classes only, so with balanced classes the total number of training
samples is K minus one times the data size. a prediction evaluates K times K
minus one over two models for the vote, the expectation sum and the coupling
(the coupling also solves one system of K plus one equations per sample), and
only K minus one models for the decision dag.

compatibility with the closed form sqqnn: every pair model is the paper
classifier on a plus and minus one target of two classes, so its weights are
still the closed form least squares solution. the reductions only choose which
samples each model sees and combine the model outputs classically. the
probability of the first basis state is the pair probability, and two times it
minus one is the expectation value of the qubit.

a learner that does not report probabilities is refused with a type error, and
a single class in the labels raises a value error before any fitting.
"""

import enum
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator

from sqqnn._typing import FloatArray
from sqqnn.multiclass._decoding import (
    coupled_probabilities,
    dag_winners,
    expectation_sums,
    expectations,
    vote_counts,
    vote_scores,
)
from sqqnn.multiclass._pairwise import PairwiseClassifier
from sqqnn.multiclass._validation import positive_probability

__all__ = [
    "Aggregation",
    "DecisionDag",
    "OneVsOne",
    "PairwiseCoupling",
    "resolve_aggregation",
]

BINARY_CLASSES = 2


class Aggregation(enum.StrEnum):
    """closed set of ways to combine pair outputs in one versus one.

    the values are plain lowercase names, so the string and the member are
    interchangeable as estimator parameters.
    """

    VOTES = "votes"
    EXPECTATION_SUM = "expectation_sum"


def resolve_aggregation(aggregation: Aggregation | str) -> Aggregation:
    """turn a name or a member into an aggregation member.

    raises: ValueError listing the valid names when the name is unknown.
    """
    try:
        return Aggregation(aggregation)
    except ValueError:
        valid = ", ".join(member.value for member in Aggregation)
        raise ValueError(
            f"unknown aggregation {aggregation!r}, expected one of: {valid}"
        ) from None


class OneVsOne(PairwiseClassifier):
    """one versus one classifier that combines every pair model.

    params: a binary classifier with predict_proba or none for the default
    sqqnn classifier, and the aggregation, either majority votes or the sum of
    pair expectations. votes break ties by the larger expectation sum and then
    by the lowest class index.
    fitted attributes: classes_, layout_ and estimators_.
    cost: K times K minus one over two models trained and evaluated.
    """

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        aggregation: Aggregation | str = "expectation_sum",
    ) -> None:
        """store the learner and the aggregation as given.

        scikit-learn requires parameters to be kept verbatim, so the
        aggregation is only checked when fitting.
        """
        super().__init__(estimator)
        self.aggregation = aggregation

    def _validate_parameters(self) -> None:
        """check the aggregation name.

        raises: ValueError for an unknown aggregation.
        """
        resolve_aggregation(self.aggregation)

    def _pair_expectations(self, features: FloatArray) -> FloatArray:
        """evaluate every pair model and map the output onto expectations."""
        return expectations(self._pair_probabilities(features))

    def _class_scores(self, features: FloatArray) -> FloatArray:
        """score every class with the chosen aggregation.

        the class with the largest score is the prediction. for votes the
        score is the vote count plus a part below one that orders ties.

        returns: shape (n_samples, n_classes).
        """
        pair_values = self._pair_expectations(features)
        sums = expectation_sums(pair_values, self.layout_)
        if resolve_aggregation(self.aggregation) is Aggregation.EXPECTATION_SUM:
            return sums
        return vote_scores(vote_counts(pair_values, self.layout_), sums)

    def _decode(self, features: FloatArray) -> NDArray[np.intp]:
        """pick the class with the largest score, lowest index on a tie."""
        return np.argmax(self._class_scores(features), axis=1).astype(np.intp)

    def votes(self, X: Any) -> NDArray[np.intp]:
        """count the pair wins of every class.

        returns: shape (n_samples, n_classes), each row sums to the number of
        pairs.
        raises: NotFittedError before fit, ValueError for the wrong shape.
        """
        features = self._check_features(X)
        return vote_counts(self._pair_expectations(features), self.layout_)

    def decision_function(self, X: Any) -> FloatArray:
        """score every class, following the scikit-learn convention.

        returns: shape (n_samples, n_classes), and shape (n_samples,) for two
        classes, where a positive value means the second class.
        raises: NotFittedError before fit, ValueError for the wrong shape.
        """
        scores = self._class_scores(self._check_features(X))
        if self.layout_.n_classes == BINARY_CLASSES:
            return np.asarray(scores[:, 1] - scores[:, 0])
        return scores


class PairwiseCoupling(PairwiseClassifier):
    """class probabilities by pairwise coupling of the pair probabilities.

    the pair probabilities are clipped away from zero and one, then coupled by
    method two of Wu, Lin and Weng, and the prediction is the most probable
    class, lowest index on a tie.

    params: a binary classifier with predict_proba or none for the default
    sqqnn classifier.
    fitted attributes: classes_, layout_ and estimators_.
    cost: K times K minus one over two models trained and evaluated, plus one
    linear system of K plus one equations per sample.
    """

    def _decode(self, features: FloatArray) -> NDArray[np.intp]:
        """pick the most probable class."""
        return np.argmax(self._coupled(features), axis=1).astype(np.intp)

    def _coupled(self, features: FloatArray) -> FloatArray:
        """couple the pair probabilities of checked features."""
        return coupled_probabilities(self._pair_probabilities(features), self.layout_)

    def predict_proba(self, X: Any) -> FloatArray:
        """estimate the probability of every class.

        returns: shape (n_samples, n_classes), rows are non negative and sum to
        one, with columns ordered as classes_.
        raises: NotFittedError before fit, ValueError for the wrong shape.
        """
        return self._coupled(self._check_features(X))


class DecisionDag(PairwiseClassifier):
    """decision directed acyclic graph over the pair models.

    a sample starts with every class as a candidate. the lowest and the highest
    candidate meet in their pair model, the loser leaves, and after K minus
    one evaluations one class is left. the answer depends on the class order
    only through which pairs are asked, and a pair that is undecided goes to
    the lower class index.

    params: a binary classifier with predict_proba or none for the default
    sqqnn classifier.
    fitted attributes: classes_, layout_ and estimators_.
    cost: K times K minus one over two models trained, and only K minus one
    evaluated per sample.
    """

    def _probability(
        self, features: FloatArray, position: int, rows: NDArray[np.intp]
    ) -> FloatArray:
        """evaluate one pair model on the chosen rows of the features."""
        return positive_probability(self.estimators_[position], features[rows])

    def _decode(self, features: FloatArray) -> NDArray[np.intp]:
        """walk the graph for every sample."""
        evaluate = partial(self._probability, features)
        return dag_winners(self.layout_, len(features), evaluate)
