# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""single-qubit quantum neural network (SQQNN) estimators for scikit-learn.

the package implements the model of the paper regression and classification
with single-qubit quantum neural networks (arXiv 2412.09486). a single qubit
circuit reduces to one rotation, so the classifier is a closed form least
squares fit followed by a tanh activation. see the architecture document for
the layout of the package.
"""

from importlib.metadata import version

__all__ = ["__version__"]

__version__ = version("sqqnn")
