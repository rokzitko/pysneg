import numpy as np
import pytest
import sympy as sp

import pysneg
from pysneg import (SEA, fermion, snegbosonoperators, snegcomplexconstants,
                    snegfermionoperators, snegfreeindexes, snegrealconstants,
                    snegspinlessfermionoperators, hop, hubbard, number)


def make_namespace():
    """Declarations shared by the tests; mirrors preamble_wl in oracle/cases.json."""
    ns = {name: getattr(pysneg, name) for name in pysneg.__all__}
    ns["Rational"] = sp.Rational
    ns["I"] = sp.I
    ns["sp"] = sp
    ns["np"] = np
    c, d = snegfermionoperators("c d")
    g = fermion("g", spin=sp.Rational(3, 2))
    f = snegspinlessfermionoperators("f")
    a, b = snegbosonoperators("a b")
    cs = fermion("cs", ordering=SEA)
    t, U, eps, x, y = snegrealconstants("t U eps x y")
    z, w = snegcomplexconstants("z w")
    k, q, k1, k2, k3, k4 = snegfreeindexes("k q k1 k2 k3 k4")
    HH = (-t * hop(c(1), c(2)) + U * (hubbard(c(1)) + hubbard(c(2)))
          + eps * (number(c(1)) + number(c(2))))
    ns.update(c=c, d=d, g=g, f=f, a=a, b=b, cs=cs, t=t, U=U, eps=eps, x=x, y=y,
              z=z, w=w, k=k, q=q, k1=k1, k2=k2, k3=k3, k4=k4, HH=HH)
    return ns


@pytest.fixture
def ns():
    return make_namespace()
