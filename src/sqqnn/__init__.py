# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""single-qubit quantum neural network (SQQNN) estimators for scikit-learn.

the package implements the model of the paper regression and classification
with single-qubit quantum neural networks (arXiv 2412.09486). a single qubit
circuit reduces to one rotation, so the classifier is a closed form least
squares fit followed by a tanh activation. see the architecture document for
the layout of the package.

the names below are the stable public api. everything else lives in the
subpackages and may change.
"""

from importlib.metadata import version

from sqqnn.features import BasisExpansion, BasisType
from sqqnn.multiclass import one_vs_rest
from sqqnn.neuron import LlsNeuron, OptimiserKind, SqqnnClassifier, SqqnnRegressor

__all__ = [
    "BasisExpansion",
    "BasisType",
    "LlsNeuron",
    "OptimiserKind",
    "SqqnnClassifier",
    "SqqnnRegressor",
    "__version__",
    "one_vs_rest",
]

__version__ = version("sqqnn")
