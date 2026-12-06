import numpy as np
import pytest
import sympy as sp

import pysneg
from pysneg import (NONE, SEA, boson, fermion, majorana, snegbosonoperators,
                    snegcomplexconstants, snegfermionoperators, snegfreeindexes,
                    sneggrassmanconstants, snegrealconstants, spinless_fermion,
                    sneglatticeindexes, sneglatticevectors, snegmomentumindexes,
                    snegspincomponentindexes, snegspinlessfermionoperators, snegxoperators,
                    spinoperator,
                    hop, hubbard, number)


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
    # Spin operators: G without a size, S, T, F of spin 1/2, 1, 3/2, and M of
    # the symbolic size ss; Majorana fermions mj; X-operators X (Hubbard
    # atom) and Y (three bosonic states).
    J, ss = snegrealconstants("J ss")
    ns.update(J=J, ss=ss, G=spinoperator("G"), S=spinoperator("S", size=sp.Rational(1, 2)),
              T=spinoperator("T", size=1), F=spinoperator("F", size=sp.Rational(3, 2)),
              M=spinoperator("M", size=ss), mj=majorana("mj"), X=snegxoperators("X"),
              Y=snegxoperators("Y", [1, 2, 3], [0, 0, 0]))
    ns.update(sx=pysneg.SPININDEXx, sy=pysneg.SPININDEXy, sz=pysneg.SPININDEXz,
              sp_=pysneg.SPININDEXp, sm=pysneg.SPININDEXm)
    # Operators without automatic ordering and Grassmann numbers.
    gz, gw, gu = sneggrassmanconstants("gz gw gu")
    ns.update(cn=fermion("cn", ordering=NONE), fn=spinless_fermion("fn", ordering=NONE),
              bn=boson("bn", ordering=NONE), gz=gz, gw=gw, gu=gu)
    # symbolic spin components
    spa, spb, spc = snegspincomponentindexes("spa spb spc")
    ns.update(spa=spa, spb=spb, spc=spc)
    # Lattices: site operators c, f, a and momentum operators ck, fk, bk; Ns
    # unit cells R, R2; crystal momenta kk, pp, qq; lattice vectors a1, a2.
    Ns = sp.Symbol("Ns", positive=True)
    R, R2 = sneglatticeindexes("R R2", Ns)
    kk, pp, qq = snegmomentumindexes("kk pp qq", Ns)
    a1, a2 = sneglatticevectors("a1", "a2")
    # real functions of an index: band energies and hybridisations
    ns.update(epsf=sp.Function("epsf", real=True), vf=sp.Function("vf", real=True))
    ns.update(ck=fermion("ck"), fk=snegspinlessfermionoperators("fk"),
              bk=snegbosonoperators("bk"), Ns=Ns, R=R, R2=R2, kk=kk, pp=pp, qq=qq,
              a1=a1, a2=a2)
    return ns


@pytest.fixture
def ns():
    return make_namespace()


@pytest.fixture(autouse=True)
def _default_braket_rules():
    """Scalar products of bras and kets defined by a test (addbraketrule)
    are global; remove them after the test."""
    yield
    pysneg.clearbraketrules()
