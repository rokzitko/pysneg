# SPDX-License-Identifier: GPL-2.0-or-later
"""pysneg: symbolic calculations with second-quantization operators.

A Python implementation of the core of the Mathematica package SNEG
(R. Zitko, Comput. Phys. Commun. 182, 2259 (2011)).
"""

from . import (basistools, core, eom, exactdiag, fock, grassmann, kets, latex, matrices,
               momentum, ops, quadratic, simplify, spin, sums, sw, vev as _vev)
from .basistools import *  # noqa: F401,F403
from .core import *  # noqa: F401,F403
from .eom import *  # noqa: F401,F403
from .exactdiag import *  # noqa: F401,F403
from .fock import *  # noqa: F401,F403
from .grassmann import *  # noqa: F401,F403
from .kets import *  # noqa: F401,F403
from .latex import *  # noqa: F401,F403
from .matrices import *  # noqa: F401,F403
from .momentum import *  # noqa: F401,F403
from .ops import *  # noqa: F401,F403
from .quadratic import *  # noqa: F401,F403
from .simplify import *  # noqa: F401,F403
from .spin import *  # noqa: F401,F403
from .sums import *  # noqa: F401,F403
from .sw import *  # noqa: F401,F403
from .vev import *  # noqa: F401,F403

__version__ = "0.9.1"

__all__ = (core.__all__ + _vev.__all__ + ops.__all__ + fock.__all__
           + matrices.__all__ + latex.__all__ + basistools.__all__
           + exactdiag.__all__ + quadratic.__all__ + eom.__all__
           + spin.__all__ + kets.__all__ + sums.__all__
           + momentum.__all__ + sw.__all__ + grassmann.__all__
           + simplify.__all__)
