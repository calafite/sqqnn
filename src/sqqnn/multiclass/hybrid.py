# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""hybrid all-and-one reduction: one versus rest ranks, one versus one decides.

reference: Garcia-Pedrajas and Ortiz-Boyer, "improving multiclass pattern
recognition by the combination of two strategies", IEEE transactions on
pattern analysis and machine intelligence 28(6), 2006, 1001-1006.

how it works: a one versus rest model per class ranks the classes of a sample
by raw score. only the best top_k classes stay in play, and the pair models of
those classes alone decide between them, by the sum of pair expectations. a
sample whose true class is among the top_k of the ranking is then decided by
pair models that were trained for exactly the competitors it faces. with top_k
equal to the number of classes the ranking decides nothing, and the result is
the one versus one expectation sum.

cost: K ranking models and K times K minus one over two pair models are
trained. a prediction evaluates K ranking models and only k times k minus one
over two pair models, for k equal to top_k, instead of all of them.

compatibility with the closed form sqqnn: the ranking models and the pair
models are all the paper classifier on plus and minus one targets, so every
weight is a closed form least squares solution. the ranking reads the raw
pre-activation, which never saturates. the pair models are combined classically.

a top_k below two is refused, because one candidate is plain one versus rest.
when top_k is not below the number of classes the ranking models are not
trained, because they could not change the answer.
"""

import numbers
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator

from sqqnn._typing import FloatArray
from sqqnn.multiclass._decoding import expectation_sums, expectations
from sqqnn.multiclass._pairwise import PairwiseClassifier
from sqqnn.multiclass.ovr import OneVsRest, one_vs_rest

__all__ = ["HybridOvaOvo", "top_candidates"]

MIN_TOP_K = 2


def top_candidates(scores: FloatArray, top_k: int) -> NDArray[np.bool_]:
    """mark the best classes of every sample.

    ties are broken towards the lowest class index, by a stable sort.

    params: shape (n_samples, n_classes) and the number of classes to keep,
    which is clipped to the number of classes.
    returns: a boolean table of the same shape with top_k true entries per row.
    """
    order = np.argsort(-scores, axis=1, kind="stable")
    marked = np.zeros(scores.shape, dtype=np.bool_)
    np.put_along_axis(marked, order[:, :top_k], True, axis=1)
    return marked


class HybridOvaOvo(PairwiseClassifier):
    """one versus rest ranking followed by one versus one among the best.

    params: a binary classifier with predict_proba or none for the default
    sqqnn classifier, and top_k, the number of ranked classes that the pair
    models decide between, at least two.
    fitted attributes: classes_, layout_, estimators_, and ranker_, the
    one versus rest model, which is none when top_k is not below the number of
    classes.
    cost: see the module description.
    """

    def __init__(self, estimator: BaseEstimator | None = None, top_k: int = 2) -> None:
        """store the learner and the number of candidates as given.

        scikit-learn requires parameters to be kept verbatim, so the number
        of candidates is only checked when fitting.
        """
        super().__init__(estimator)
        self.top_k = top_k

    def _validate_parameters(self) -> None:
        """check the number of candidates.

        raises: TypeError when top_k is not an integer, ValueError when it is
        below two.
        """
        is_integer = isinstance(self.top_k, numbers.Integral)
        if not is_integer or isinstance(self.top_k, bool):
            raise TypeError(f"top_k must be an integer, got {self.top_k!r}")
        if self.top_k < MIN_TOP_K:
            raise ValueError(
                f"top_k must be at least {MIN_TOP_K}, got {self.top_k}; "
                "use one_vs_rest for a single candidate"
            )

    def _fit_extra(
        self, learner: BaseEstimator, features: FloatArray, indices: NDArray[np.intp]
    ) -> None:
        """train the ranking models when they can matter."""
        ranker: OneVsRest | None = None
        if self.top_k < self.layout_.n_classes:
            ranker = one_vs_rest(learner).fit(features, indices)
        self.ranker_ = ranker

    def _candidates(self, features: FloatArray) -> NDArray[np.bool_] | None:
        """rank the classes and mark the candidates of every sample.

        returns: a boolean table, or none when every class is a candidate.
        """
        if self.ranker_ is None:
            return None
        return top_candidates(self.ranker_.decision_function(features), self.top_k)

    def _decode(self, features: FloatArray) -> NDArray[np.intp]:
        """decide among the candidates by the expectation sum of their pairs.

        only the pairs whose two classes are both candidates are evaluated.
        classes that are not candidates can never win.
        """
        candidates = self._candidates(features)
        active = None
        if candidates is not None:
            active = (
                candidates[:, self.layout_.first] & candidates[:, self.layout_.second]
            )
        pair_values = expectations(self._pair_probabilities(features, active))
        sums = expectation_sums(pair_values, self.layout_)
        if candidates is not None:
            sums = np.where(candidates, sums, -np.inf)
        return np.argmax(sums, axis=1).astype(np.intp)

    def candidates(self, X: Any) -> NDArray[np.bool_]:
        """mark the classes that the ranking passes to the pair models.

        returns: shape (n_samples, n_classes), with min(top_k, n_classes) true
        entries per row.
        raises: NotFittedError before fit, ValueError for the wrong shape.
        """
        features = self._check_features(X)
        marked = self._candidates(features)
        if marked is None:
            return np.ones((len(features), self.layout_.n_classes), dtype=np.bool_)
        return marked
