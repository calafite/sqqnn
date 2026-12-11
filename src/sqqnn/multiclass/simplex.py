# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""simplex coding reduction.

reference: Mroueh, Poggio, Rosasco and Slotine, "multiclass learning with
simplex coding", advances in neural information processing systems 25 (2012),
https://arxiv.org/abs/1209.1360.

how it works: every class is given a vertex of a regular simplex in K - 1
dimensions, where K is the number of classes. the vertices have unit length,
sum to zero and have the same angle to each other, so no class is closer to
the others than any other class. a regressor with K - 1 outputs is fitted to
map each sample to the vertex of its class. a sample gets the class whose
vertex has the largest inner product with the predicted output.

the margin shrinks the vertices before they are used as targets. the closed
form neuron inverts a tanh, which blows up at the border of its range, so
targets well inside the range give a better conditioned fit. the decoding
does not depend on the shrink factor.

cost: one regression model with K - 1 outputs trained once on all samples, and
one model evaluation per prediction. this is the cheapest reduction of the
package, but a single linear model per output has no more room than the models
of one-versus-rest, so it only softens and does not remove the masking of
middle classes.

compatibility with the closed form sqqnn: the default regressor is the paper
neuron with several output columns, which the closed form solves as
independent least squares problems on the inverse activation of the targets.
only the targets change, from indicators to simplex vertices, and the outputs
are combined by a classical inner product. any regressor of scikit-learn with
several outputs can be used instead.

a single class in the labels raises a value error before any fitting.
"""

from typing import Any, Self

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import helmert
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from sqqnn._typing import FloatArray, LabelArray
from sqqnn.features.basis import BasisType
from sqqnn.features.design import design_pipeline
from sqqnn.multiclass._validation import check_labels
from sqqnn.neuron.closed_form import LlsNeuron

__all__ = ["SimplexCode", "simplex_regressor", "simplex_vertices"]

NEURON_STEP = "neuron"
MIN_CLASSES = 2
DEFAULT_MARGIN = 0.5


def simplex_vertices(n_classes: int) -> FloatArray:
    """compute the vertices of a regular simplex centred at the origin.

    invariants: every vertex has unit length, the inner product of two
    different vertices is minus one over (n_classes - 1), and the vertices sum
    to zero. every coordinate lies in minus one to one.

    algorithm: the rows of the helmert matrix after the constant first row
    form an orthonormal basis of the space orthogonal to the all ones vector.
    their columns are the centred corners of a simplex, and a scale factor
    brings them to unit length. rounding is clipped so that coordinates never
    leave minus one to one.

    params: the number of classes, at least two.
    returns: array of shape (n_classes, n_classes - 1), one vertex per row.
    raises: ValueError when there are fewer than two classes.
    """
    if n_classes < MIN_CLASSES:
        raise ValueError(f"a simplex needs at least 2 classes, got {n_classes}")
    contrasts = helmert(n_classes, full=True)[1:]
    scale = np.sqrt(n_classes / (n_classes - 1))
    return np.asarray(np.clip(scale * contrasts.T, -1.0, 1.0))


def simplex_regressor(
    degree: int = 1,
    basis: BasisType | str = "standard",
    l2_penalty: float = 0.0,
    scale: bool = True,
) -> Pipeline:
    """build the default multi-output regressor of the simplex reduction.

    it has the same input handling as the binary classifier: optional scaling
    onto minus one to one, then the basis expansion, then the closed form
    neuron with one output per column of the target matrix.

    params: degree and basis of the expansion, ridge penalty of the neuron and
    whether to scale first.
    returns: an unfitted pipeline that predicts the expectation values.
    raises: ValueError at fit time on invalid parameters.
    """
    steps = design_pipeline(degree, basis, scale=scale).steps
    neuron = LlsNeuron(l2_penalty=l2_penalty)
    return Pipeline([*steps, (NEURON_STEP, neuron)])


def _check_margin(margin: float) -> None:
    """require a shrink factor in the half open interval zero to one.

    raises: ValueError otherwise.
    """
    if not 0.0 < margin <= 1.0:
        raise ValueError(f"margin must be in (0, 1], got {margin}")


def _check_regressor(regressor: object) -> None:
    """require a scikit-learn style regressor.

    raises: TypeError when the object cannot be fitted or cannot predict.
    """
    is_usable = hasattr(regressor, "fit") and hasattr(regressor, "predict")
    if not is_usable or not hasattr(regressor, "get_params"):
        name = type(regressor).__name__
        raise TypeError(f"regressor must be a scikit-learn regressor, got {name}")


def _targets(
    vertices: FloatArray, indices: NDArray[np.intp], margin: float
) -> FloatArray:
    """pick the shrunk vertex of the class of every sample.

    invariants: every target lies in minus one to one, which the closed form
    neuron needs.

    params: vertices, class index per sample and the shrink factor.
    returns: array of shape (n_samples, n_classes - 1).
    """
    targets = np.asarray(margin * vertices[indices])
    assert np.abs(targets).max() <= 1.0, "simplex targets left the unit range"
    return targets


def _outputs(regressor: Any, features: FloatArray, width: int) -> FloatArray:
    """predict the simplex outputs and give them a matrix shape.

    a regressor with a single output may return a vector, which is turned into
    one column.

    returns: array of shape (n_samples, width).
    raises: ValueError when the regressor returns another number of outputs.
    """
    predicted = np.asarray(regressor.predict(features), dtype=np.float64)
    outputs = predicted.reshape(len(features), -1)
    if outputs.shape[1] != width:
        raise ValueError(
            f"the regressor predicts {outputs.shape[1]} outputs, expected {width}"
        )
    return outputs


class SimplexCode(ClassifierMixin, BaseEstimator):
    """multiclass classifier that regresses simplex vertices.

    params: regressor with several outputs, or none for the closed form sqqnn
    pipeline with degree one. margin is the factor in (0, 1] that shrinks the
    vertices before they are used as targets.
    fitted attributes: classes_ with the original labels, vertices_ with one
    unit vertex per class, regressor_ as the fitted copy and n_features_in_.
    thread safety: fitted models are read only, so prediction may run in
    several threads. fitting is not thread safe.
    """

    def __init__(
        self, regressor: BaseEstimator | None = None, margin: float = DEFAULT_MARGIN
    ) -> None:
        self.regressor = regressor
        self.margin = margin

    def fit(self, X: FloatArray, y: LabelArray) -> Self:
        """fit one regressor on the shrunk vertices of the classes.

        params: feature matrix and class labels of any sortable type.
        returns: the fitted estimator.
        raises: ValueError on invalid data, a single class or an invalid
        margin, TypeError when the regressor cannot be used.
        """
        _check_margin(self.margin)
        template = simplex_regressor() if self.regressor is None else self.regressor
        _check_regressor(template)
        features, labels = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(labels)
        classes, indices = check_labels(labels)
        vertices = simplex_vertices(len(classes))
        fitted = clone(template).fit(features, _targets(vertices, indices, self.margin))
        self.classes_ = classes
        self.vertices_ = vertices
        self.regressor_ = fitted
        return self

    def _scores(self, X: FloatArray) -> FloatArray:
        """compute the inner product of the outputs with every vertex.

        returns: shape (n_samples, n_classes), columns ordered as classes_.
        raises: NotFittedError before fit, ValueError on invalid data.
        """
        check_is_fitted(self)
        features = validate_data(self, X, reset=False, dtype=np.float64)
        width = self.vertices_.shape[1]
        outputs = _outputs(self.regressor_, features, width)
        return np.asarray(outputs @ self.vertices_.T)

    def decision_function(self, X: FloatArray) -> FloatArray:
        """compute the vertex scores, with one score for two classes.

        for more than two classes this is the inner product of the outputs
        with every vertex. for two classes it is the score of classes_[1] minus
        the score of classes_[0], which is positive exactly when classes_[1]
        wins, as the scikit-learn convention for binary problems asks.

        returns: shape (n_samples, n_classes), or (n_samples,) for two classes.
        """
        scores = self._scores(X)
        if scores.shape[1] == MIN_CLASSES:
            return np.asarray(scores[:, 1] - scores[:, 0])
        return scores

    def predict(self, X: FloatArray) -> LabelArray:
        """predict the class of the closest vertex, lowest index on ties."""
        winners = np.argmax(self._scores(X), axis=1)
        labels: LabelArray = self.classes_[winners]
        return labels
