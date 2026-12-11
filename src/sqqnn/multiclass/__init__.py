# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""reductions of multiclass problems to binary sqqnn classifiers."""

from sqqnn.multiclass.ovr import OneVsRest, one_vs_rest

__all__ = ["OneVsRest", "one_vs_rest"]
