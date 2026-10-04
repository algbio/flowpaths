"""
Experimental research prototypes. Nothing in this sub-package is part of the stable flowpaths API.

- [`GivenWeightsSafety`](given-weights-safety.md): safe paths for k-path models with integer weights
  (k-LeastAbsErrors, exact k-FlowDecomposition), via a power-of-two class-flow relaxation and
  excess-flow group testing.
- `mpcsc`: minimum path cover with subpath constraints without merging (item poset / overlap-arc network), and the
  maximal safe paths of the covers with at most ell paths satisfying subpath constraints (polynomial; notes/23).
"""

from .givenweightssafety import GivenWeightsSafety
from .givenweightssafety import XSafetyReferenceLAE
from .givenweightssafety import path_excess
from .givenweightssafety import lae_objective
from .givenweightssafety import is_subpath
from .givenweightssafety import enforce_positive_weight_subpath_coverage
from . import mpcsc

__all__ = [
    "GivenWeightsSafety",
    "XSafetyReferenceLAE",
    "path_excess",
    "lae_objective",
    "is_subpath",
    "enforce_positive_weight_subpath_coverage",
    "mpcsc",
]
