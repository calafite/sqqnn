# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""single-qubit neurons: the closed form classifier and the variational regressor."""

from sqqnn.neuron.classifier import SqqnnClassifier
from sqqnn.neuron.closed_form import LlsNeuron
from sqqnn.neuron.optimisers import Adam, GradientDescent, Optimiser, OptimiserKind
from sqqnn.neuron.variational import SqqnnRegressor, VariationalParams

__all__ = [
    "Adam",
    "GradientDescent",
    "LlsNeuron",
    "Optimiser",
    "OptimiserKind",
    "SqqnnClassifier",
    "SqqnnRegressor",
    "VariationalParams",
]
