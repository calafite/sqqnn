# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""shared type aliases for the sqqnn package.

float arrays always hold 64 bit floats. label arrays hold the original class
labels of any dtype, so integers and strings both work.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["FloatArray", "LabelArray"]

FloatArray = NDArray[np.float64]
LabelArray = NDArray[Any]
