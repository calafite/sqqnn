# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""classifier chains and their ensemble for multilabel problems.

reference: Read, Pfahringer, Holmes and Frank, "classifier chains for
multi-label classification", machine learning 85(3), 2011,
https://doi.org/10.1007/s10994-011-5256-5.

how it works: the labels are put in an order. the classifier of each label
sees the features plus the labels that come before it in the order. in
training those earlier labels are the true values, in prediction they are the
earlier predictions. this lets a label depend on the labels before it, which
binary relevance cannot do. one chain depends on its order, so an ensemble of
chains with random orders is the usual remedy: every chain predicts a
probability for every label, the probabilities are averaged, and a label is
present when the average is above 0.5.

cost: L models per chain, so n_chains times L models trained on all samples,
and as many evaluations per prediction, for L labels. the models of a chain
depend on each other, so a chain cannot be fitted in parallel.

compatibility with the closed form sqqnn: each link is the paper classifier on
a binary target with extra input columns, which are plain features for the
least squares fit. the sqqnn classifier scales and expands them like any
other feature. the chain only changes the inputs of each binary model and how
the outputs are combined.

labels that are constant in the training data get a constant predictor, see
the constant module. the chain itself is the scikit-learn implementation.
"""

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.multioutput import ClassifierChain
from sklearn.utils.validation import check_is_fitted, validate_data

from sqqnn._random import SEED_LIMIT, RandomState, make_rng
from sqqnn._typing import FloatArray
from sqqnn.multilabel._constant import ConstantFallback
from sqqnn.multilabel._validation import (
    IndicatorArray,
    check_count,
    check_indicator,
    multilabel_tags,
    resolve_learner,
)

__all__ = ["ClassifierChains"]

RANDOM_ORDER = "random"
NATURAL_ORDER = "natural"
PRESENCE_THRESHOLD = 0.5


def check_order(
    order: str | Sequence[int], n_labels: int, n_chains: int
) -> str | list[int] | None:
    """validate the order parameter and translate it for scikit-learn.

    purpose: an ensemble of chains with one fixed order is the same chain
    repeated, so more than one chain needs random orders.

    params: the order, the number of labels and the number of chains.
    returns: the string random, none for the natural order, or the order as a
    list of integers.
    raises: ValueError for an unknown word, a list that is not a permutation
    of the labels, or a fixed order with several chains.
    """
    if isinstance(order, str):
        if order not in (RANDOM_ORDER, NATURAL_ORDER):
            raise ValueError(
                f"order must be '{RANDOM_ORDER}', '{NATURAL_ORDER}' or a list "
                f"of label indices, got {order!r}"
            )
        translated: str | list[int] | None = (
            RANDOM_ORDER if order == RANDOM_ORDER else None
        )
    else:
        translated = [int(position) for position in order]
        if sorted(translated) != list(range(n_labels)):
            raise ValueError(
                f"order must be a permutation of range({n_labels}), got {translated}"
            )
    if n_chains > 1 and translated != RANDOM_ORDER:
        raise ValueError(
            f"an ensemble of {n_chains} chains needs order='{RANDOM_ORDER}', "
            "because chains with one fixed order are identical"
        )
    return translated


def chain_seeds(random_state: RandomState, count: int) -> list[int]:
    """draw one integer seed per chain from the random state.

    returns: a list of count seeds, equal for equal random states.
    """
    rng = make_rng(random_state)
    return [int(seed) for seed in rng.integers(SEED_LIMIT, size=count)]


def fit_chain(
    learner: BaseEstimator,
    features: FloatArray,
    targets: IndicatorArray,
    order: str | list[int] | None,
    seed: int,
) -> ClassifierChain:
    """fit one chain with the scikit-learn implementation.

    params: unfitted learner, data, translated order and the seed for a
    random order.
    returns: the fitted chain.
    """
    chain = ClassifierChain(ConstantFallback(learner), order=order, random_state=seed)
    return chain.fit(features, targets)


class ClassifierChains(ClassifierMixin, BaseEstimator):
    """classifier chain, or an ensemble of chains when n_chains is above one.

    params: estimator is any binary classifier with predict_proba and defaults
    to the sqqnn classifier. n_chains is the number of chains. order is
    random, natural, or a permutation of the label indices, and only random
    is allowed for several chains. random_state fixes the orders.
    fitted attributes: chains_, the fitted scikit-learn chains, and
    n_features_in_.
    """

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        n_chains: int = 1,
        order: str | Sequence[int] = RANDOM_ORDER,
        random_state: RandomState = None,
    ) -> None:
        self.estimator = estimator
        self.n_chains = n_chains
        self.order = order
        self.random_state = random_state

    def __sklearn_tags__(self) -> Any:
        """declare the estimator as multilabel for the estimator checks."""
        return multilabel_tags(super().__sklearn_tags__())

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """fit the chains.

        params: features and a binary indicator matrix of shape
        (n_samples, n_labels).
        returns: the fitted estimator.
        raises: ValueError for a target that is not an indicator matrix or for
        invalid parameters, TypeError for a learner without predict_proba or a
        chain count that is not an integer.
        """
        features, raw = validate_data(self, X, y, multi_output=True)
        targets = check_indicator(raw)
        learner = resolve_learner(self.estimator)
        count = check_count(self.n_chains, "n_chains", 1)
        order = check_order(self.order, targets.shape[1], count)
        seeds = chain_seeds(self.random_state, count)
        self.chains_ = [
            fit_chain(learner, features, targets, order, seed) for seed in seeds
        ]
        return self

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """average the probability of each label over the chains.

        returns: shape (n_samples, n_labels). this differs from the usual
        classifier layout of one column per class, because each label is its
        own binary problem.
        """
        check_is_fitted(self)
        features = validate_data(self, X, reset=False)
        members = [chain.predict_proba(features) for chain in self.chains_]
        return np.asarray(np.mean(members, axis=0), dtype=np.float64)

    def predict(self, X: ArrayLike) -> IndicatorArray:
        """predict the indicator matrix.

        a label is present when its averaged probability is strictly above
        one half. for one chain this equals the prediction of the chain.

        returns: shape (n_samples, n_labels) with dtype int64.
        """
        probabilities = self.predict_proba(X)
        return np.asarray(probabilities > PRESENCE_THRESHOLD, dtype=np.int64)
