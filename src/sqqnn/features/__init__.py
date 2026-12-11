# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""feature side of the models: scaling and basis expansion."""

from sqqnn.features.basis import (
    BasisExpansion,
    BasisType,
    expand_basis,
    feature_names,
)
from sqqnn.features.design import design_pipeline
from sqqnn.features.scaling import symmetric_scaler

__all__ = [
    "BasisExpansion",
    "BasisType",
    "design_pipeline",
    "expand_basis",
    "feature_names",
    "symmetric_scaler",
]
