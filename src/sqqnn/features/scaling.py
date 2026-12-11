# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""scaling of features and targets into the interval minus one to one.

the closed form neuron and the fourier basis both expect inputs of order one,
and the neuron output lives in the open interval minus one to one. the
scaling itself is the library min-max scaler. it reproduces the legacy scaler
of this project exactly, including its treatment of constant columns, which
all map to minus one.
"""

from sklearn.preprocessing import MinMaxScaler

__all__ = ["symmetric_scaler"]

LOWER_BOUND = -1.0
UPPER_BOUND = 1.0


def symmetric_scaler() -> MinMaxScaler:
    """build an unfitted scaler that maps each column onto minus one to one.

    each column is scaled by its own minimum and maximum seen in fit. values
    outside the fitted range are mapped outside the interval and not clipped.

    returns: a new scaler, so callers never share fitted state.
    """
    return MinMaxScaler(feature_range=(LOWER_BOUND, UPPER_BOUND))
