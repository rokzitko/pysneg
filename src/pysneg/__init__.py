# SPDX-License-Identifier: GPL-2.0-or-later
"""pysneg: symbolic calculations with second-quantization operators.

A Python implementation of the core of the Mathematica package SNEG
(R. Zitko, Comput. Phys. Commun. 182, 2259 (2011)).
"""

from . import basistools, core, exactdiag, fock, latex, matrices, ops, vev as _vev
from .basistools import *  # noqa: F401,F403
from .core import *  # noqa: F401,F403
from .exactdiag import *  # noqa: F401,F403
from .fock import *  # noqa: F401,F403
from .latex import *  # noqa: F401,F403
from .matrices import *  # noqa: F401,F403
from .ops import *  # noqa: F401,F403
from .vev import *  # noqa: F401,F403

__version__ = "0.2.0"

__all__ = (core.__all__ + _vev.__all__ + ops.__all__ + fock.__all__
           + matrices.__all__ + latex.__all__ + basistools.__all__
           + exactdiag.__all__)
