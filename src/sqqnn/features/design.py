# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""the input side of every sqqnn model: optional scaling, then the basis.

a design pipeline turns raw features into the design matrix that the neuron
multiplies with its weights. keeping this in one place makes every estimator
and every reduction scale and expand the data the same way.
"""

from sklearn.pipeline import Pipeline

from sqqnn.features.basis import BasisExpansion, BasisType
from sqqnn.features.scaling import symmetric_scaler

__all__ = ["design_pipeline"]

SCALE_STEP = "scale"
BASIS_STEP = "basis"


def design_pipeline(degree: int, basis: BasisType | str, *, scale: bool) -> Pipeline:
    """build the unfitted pipeline from raw features to the design matrix.

    invariants: the last step is always the basis expansion, and the scaling
    step exists only when scaling is requested.

    params: degree and basis of the expansion, and whether to scale first.
    returns: a new pipeline that can be extended with a neuron step.
    """
    steps: list[tuple[str, object]] = []
    if scale:
        steps.append((SCALE_STEP, symmetric_scaler()))
    steps.append((BASIS_STEP, BasisExpansion(degree=degree, basis=basis)))
    return Pipeline(steps)
