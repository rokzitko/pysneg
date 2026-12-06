# SPDX-License-Identifier: GPL-2.0-or-later
"""Constructors of common second-quantized operators.

The orbital arguments are orbital labels such as ``c(1)`` or ``d()``; a bare
family ``d`` stands for ``d()``. For spin-1/2 fermions the spin index is the
last index of the operators, ``c(CR, 1, UP)``.
"""

from __future__ import annotations

import sympy as sp
from sympy import I, Rational

from .core import (AN, CR, DO, SPININDEXm, SPININDEXp, SPININDEXx, SPININDEXy,
                   SPININDEXz, UP, Expr, Orbital, Species, _orbital, as_expr)

__all__ = [
    "number", "hubbard", "chargecharge", "isozsq",
    "hop", "genhop", "twohop", "spinfliphop", "holehop", "anomaloushop", "anhop", "bcs",
    "PauliX", "PauliY", "PauliZ", "PauliPlus", "PauliMinus",
    "spinmatrixX", "spinmatrixY", "spinmatrixZ", "spinmatrixP", "spinmatrixM",
    "spinxyzgen", "spinxyz", "spinall", "spinss", "spinx", "spiny", "spinz",
    "spinplus", "spinminus", "spinspin", "spinspinpm", "spinspinmp",
    "spinspinxy", "spinspinz", "manyspin",
    "nambu", "isospinxyz", "isospin", "isospinx", "isospiny", "isospinz",
    "isospinplus", "isospinminus", "manyisospin",
    "projector", "projector0", "projectorUP", "projectorDO", "projector1",
    "projector2", "projector02",
    "projectorE", "projectorO", "projectorEphi", "projectorOphi",
    "genanhop", "hopphi", "spinfliphopphi", "currentphi", "current",
    "PROJ0", "PROJUP", "PROJDO", "PROJ2", "PROJ1", "PROJ02",
    "inner", "outer", "VMV", "hamiltonian_hubbard",
    "matrixhop", "invertspin", "spinspinsymmetric", "mcross",
]

_HALF = Rational(1, 2)

PauliX = sp.Matrix([[0, 1], [1, 0]])
PauliY = sp.Matrix([[0, -I], [I, 0]])
PauliZ = sp.Matrix([[1, 0], [0, -1]])
PauliPlus = PauliX + I * PauliY
PauliMinus = PauliX - I * PauliY


def _fermion_orbital(x, what):
    orb = _orbital(x)
    if not orb.species.is_fermion:
        raise TypeError(f"{what} requires fermionic operators, got {orb!r}")
    return orb


def _spins(species):
    """Spin projections of a family, from +S down to -S (UP, DO for S = 1/2)."""
    if species.spinless:
        return [None]
    if species.spin == _HALF:
        return [UP, DO]
    n = int(2 * species.spin)
    return [species.spin - k for k in range(n + 1)]


def _op(orb, t, sigma=None):
    return orb(t) if sigma is None else orb(t, sigma)


# --- inner products of lists of operators ---------------------------------

def inner(a, b):
    """sum_i a_i b_i with the non-commutative product."""
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("inner: lists of unequal length")
    return sum((as_expr(x) * as_expr(y) for x, y in zip(a, b)), Expr(0))


def outer(a, b):
    """Matrix (list of lists) of the products a_i b_j."""
    return [[as_expr(x) * as_expr(y) for y in b] for x in a]


def VMV(v1, m, v2):
    """sum_ij v1_i m_ij v2_j for lists of operators v1, v2 and a matrix m."""
    v1, v2 = list(v1), list(v2)
    m = sp.Matrix(m)
    res = Expr(0)
    for i, x in enumerate(v1):
        for j, y in enumerate(v2):
            if m[i, j] != 0:
                res = res + m[i, j] * (as_expr(x) * as_expr(y))
    return res


# --- density-like operators -------------------------------------------------

def number(x, sigma=None):
    """Occupation number operator.

    ``number(c(j), sigma)`` is :math:`c^\\dagger_{j\\sigma} c_{j\\sigma}`;
    without ``sigma`` the sum over the spin projections is returned. For
    bosons and spinless fermions ``number(a(j))`` is :math:`a^\\dagger_j a_j`.

    >>> c = snegfermionoperators("c")
    >>> number(c(1))
    c(CR, 1, DO)*c(AN, 1, DO) + c(CR, 1, UP)*c(AN, 1, UP)
    >>> number(c(1), UP)
    c(CR, 1, UP)*c(AN, 1, UP)
    """
    orb = _orbital(x)
    sp_ = orb.species
    if sigma is not None:
        if sp_.is_boson or sp_.spinless:
            raise TypeError(f"{sp_.name} has no spin index")
        return orb(CR, sigma) * orb(AN, sigma)
    if sp_.is_boson:
        return orb(CR) * orb(AN)
    return sum((_op(orb, CR, s) * _op(orb, AN, s) for s in _spins(sp_)), Expr(0))


def hubbard(x):
    """Local repulsion :math:`n_\\uparrow n_\\downarrow` (sum over pairs of
    spin projections for S > 1/2).

    >>> c = snegfermionoperators("c")
    >>> hubbard(c(1))
    -c(CR, 1, DO)*c(CR, 1, UP)*c(AN, 1, DO)*c(AN, 1, UP)
    >>> hubbard(c(1)) == number(c(1), UP) * number(c(1), DO)
    True
    """
    orb = _fermion_orbital(x, "hubbard")
    if orb.species.spinless:
        raise TypeError("hubbard requires fermions with spin")
    spins = _spins(orb.species)
    res = Expr(0)
    for i, s1 in enumerate(spins):
        for s2 in spins[i + 1:]:
            res = res + number(orb, s1) * number(orb, s2)
    return res


def chargecharge(x1, x2):
    """Inter-orbital density-density product n_1 n_2.

    >>> c = snegfermionoperators("c")
    >>> chargecharge(c(1), c(2)) == number(c(1)) * number(c(2))
    True
    """
    return number(x1) * number(x2)


def isozsq(x):
    """(n - 1)^2, four times the square of the z component of the isospin."""
    return (number(_fermion_orbital(x, "isozsq")) - 1) ** 2


# --- hopping -----------------------------------------------------------------

def _pair(x1, x2, what):
    o1, o2 = _fermion_orbital(x1, what), _fermion_orbital(x2, what)
    if (o1.species.spinless != o2.species.spinless
            or o1.species.spin != o2.species.spin):
        raise TypeError(f"{what}: the two orbitals must have the same spin")
    return o1, o2


def hop(x1, x2, sigma=None):
    """Hopping :math:`\\sum_\\sigma (c^\\dagger_{1\\sigma} c_{2\\sigma} + \\mathrm{h.c.})`;
    with ``sigma`` only that spin projection.

    >>> c = snegfermionoperators("c")
    >>> hop(c(1), c(2), UP)
    c(CR, 1, UP)*c(AN, 2, UP) + c(CR, 2, UP)*c(AN, 1, UP)
    >>> len(hop(c(1), c(2)).terms)
    4
    """
    o1, o2 = _pair(x1, x2, "hop")
    spins = _spins(o1.species) if sigma is None else [sigma]
    return sum((_op(o1, CR, s) * _op(o2, AN, s) + _op(o2, CR, s) * _op(o1, AN, s)
                for s in spins), Expr(0))


def genhop(t, x1, x2, sigma=None):
    """Hopping with a complex amplitude,
    :math:`t\\, c^\\dagger_1 c_2 + t^* c^\\dagger_2 c_1` (summed over spin).

    >>> c = snegfermionoperators("c")
    >>> z = snegcomplexconstants("z")
    >>> genhop(z, c(1), c(2), UP)
    z*c(CR, 1, UP)*c(AN, 2, UP) + conjugate(z)*c(CR, 2, UP)*c(AN, 1, UP)
    """
    o1, o2 = _pair(x1, x2, "genhop")
    t = sp.sympify(t)
    spins = _spins(o1.species) if sigma is None else [sigma]
    return sum((t * (_op(o1, CR, s) * _op(o2, AN, s))
                + sp.conjugate(t) * (_op(o2, CR, s) * _op(o1, AN, s))
                for s in spins), Expr(0))


def _require_half(o, what):
    if o.species.spinless or o.species.spin != _HALF:
        raise TypeError(f"{what} requires spin-1/2 fermions")


def twohop(x1, x2):
    """Pair hopping :math:`c^\\dagger_{1\\downarrow} c^\\dagger_{1\\uparrow}
    c_{2\\downarrow} c_{2\\uparrow} + (1 \\leftrightarrow 2)`."""
    o1, o2 = _pair(x1, x2, "twohop")
    _require_half(o1, "twohop")
    return (o1(CR, DO) * o1(CR, UP) * o2(AN, DO) * o2(AN, UP)
            + o2(CR, DO) * o2(CR, UP) * o1(AN, DO) * o1(AN, UP))


def spinfliphop(x1, x2):
    """Hopping with a spin flip,
    :math:`\\sum_\\sigma (c^\\dagger_{1\\sigma} c_{2\\bar\\sigma} + c^\\dagger_{2\\sigma} c_{1\\bar\\sigma})`."""
    o1, o2 = _pair(x1, x2, "spinfliphop")
    _require_half(o1, "spinfliphop")
    return sum((o1(CR, s) * o2(AN, 1 - s) + o2(CR, s) * o1(AN, 1 - s)
                for s in (DO, UP)), Expr(0))


def holehop(xh, xf, sigma=None):
    """Hopping written with hole operators,
    :math:`h_{\\bar\\sigma} f_\\sigma + f^\\dagger_\\sigma h^\\dagger_{\\bar\\sigma}`."""
    oh, of = _pair(xh, xf, "holehop")
    _require_half(oh, "holehop")
    spins = (DO, UP) if sigma is None else [sigma]
    return sum((oh(AN, 1 - s) * of(AN, s) + of(CR, s) * oh(CR, 1 - s)
                for s in spins), Expr(0))


def _anomalous(o1, o2, s):
    return o1(CR, s) * o2(CR, 1 - s) + o2(AN, 1 - s) * o1(AN, s)


def anomaloushop(x1, x2, sigma=None):
    """Anomalous hopping :math:`c^\\dagger_{1\\sigma} c^\\dagger_{2\\bar\\sigma} +
    \\mathrm{h.c.}`, summed over sigma with equal signs (not SU(2) invariant)."""
    o1, o2 = _pair(x1, x2, "anomaloushop")
    _require_half(o1, "anomaloushop")
    if sigma is not None:
        return _anomalous(o1, o2, sigma)
    return _anomalous(o1, o2, UP) + _anomalous(o1, o2, DO)


def anhop(x1, x2, sigma=None):
    """Anomalous hopping with the relative sign that makes it a spin singlet,
    ``anhop(.., UP) - anhop(.., DO)``."""
    o1, o2 = _pair(x1, x2, "anhop")
    _require_half(o1, "anhop")
    if sigma is not None:
        return _anomalous(o1, o2, sigma)
    return _anomalous(o1, o2, UP) - _anomalous(o1, o2, DO)


def genanhop(t, x1, x2, sigma=None):
    """Anomalous hopping with a complex amplitude,
    :math:`t\\, c^\\dagger_{1\\sigma} c^\\dagger_{2\\bar\\sigma} + t^*
    c_{2\\bar\\sigma} c_{1\\sigma}`; without ``sigma`` the singlet combination
    ``genanhop(.., UP) - genanhop(.., DO)``."""
    o1, o2 = _pair(x1, x2, "genanhop")
    _require_half(o1, "genanhop")
    t = sp.sympify(t)

    def term(s):
        return t * (o1(CR, s) * o2(CR, 1 - s)) + sp.conjugate(t) * (o2(AN, 1 - s) * o1(AN, s))
    if sigma is not None:
        return term(sigma)
    return term(UP) - term(DO)


def hopphi(x1, x2, phi, sigma=None):
    """Hopping with a phase,
    :math:`\\sum_\\sigma (e^{i\\phi} c^\\dagger_{1\\sigma} c_{2\\sigma} +
    e^{-i\\phi} c^\\dagger_{2\\sigma} c_{1\\sigma})`; with ``sigma`` only that
    spin projection."""
    o1, o2 = _pair(x1, x2, "hopphi")
    phi = sp.sympify(phi)
    spins = _spins(o1.species) if sigma is None else [sigma]
    return sum((sp.exp(I * phi) * (_op(o1, CR, s) * _op(o2, AN, s))
                + sp.exp(-I * phi) * (_op(o2, CR, s) * _op(o1, AN, s))
                for s in spins), Expr(0))


def spinfliphopphi(x1, x2, phi):
    """Hopping with a spin flip and a phase,
    :math:`\\sum_\\sigma (e^{i\\phi} c^\\dagger_{1\\sigma} c_{2\\bar\\sigma} +
    e^{-i\\phi} c^\\dagger_{2\\sigma} c_{1\\bar\\sigma})`."""
    o1, o2 = _pair(x1, x2, "spinfliphopphi")
    _require_half(o1, "spinfliphopphi")
    phi = sp.sympify(phi)
    return sum((sp.exp(I * phi) * (o1(CR, s) * o2(AN, 1 - s))
                + sp.exp(-I * phi) * (o2(CR, s) * o1(AN, 1 - s))
                for s in (DO, UP)), Expr(0))


def currentphi(x1, x2, phi, sigma=None):
    """Particle current into orbital 1 for the hopping ``hopphi(x1, x2, phi)``,
    :math:`j = dN_1/dt = i[H, N_1] = \\sum_\\sigma (-i e^{i\\phi}
    c^\\dagger_{1\\sigma} c_{2\\sigma} + i e^{-i\\phi} c^\\dagger_{2\\sigma}
    c_{1\\sigma})`, equal to ``hopphi(x1, x2, phi - pi/2)``."""
    o1, o2 = _pair(x1, x2, "currentphi")
    phi = sp.sympify(phi)
    spins = _spins(o1.species) if sigma is None else [sigma]
    return sum((-I * sp.exp(I * phi) * (_op(o1, CR, s) * _op(o2, AN, s))
                + I * sp.exp(-I * phi) * (_op(o2, CR, s) * _op(o1, AN, s))
                for s in spins), Expr(0))


def current(x1, x2, sigma=None):
    """Particle current :math:`\\sum_\\sigma (-i c^\\dagger_{1\\sigma}
    c_{2\\sigma} + i c^\\dagger_{2\\sigma} c_{1\\sigma})` from orbital 2 to
    orbital 1; see :func:`currentphi`."""
    return currentphi(x1, x2, 0, sigma)


def bcs(x, phi=0):
    """Pairing operator :math:`e^{i\\phi} c^\\dagger_\\uparrow c^\\dagger_\\downarrow
    + e^{-i\\phi} c_\\downarrow c_\\uparrow`.

    >>> c = snegfermionoperators("c")
    >>> bcs(c(1))
    -c(CR, 1, DO)*c(CR, 1, UP) + c(AN, 1, DO)*c(AN, 1, UP)
    """
    o = _fermion_orbital(x, "bcs")
    _require_half(o, "bcs")
    phi = sp.sympify(phi)
    return (sp.exp(I * phi) * (o(CR, UP) * o(CR, DO))
            + sp.exp(-I * phi) * (o(AN, DO) * o(AN, UP)))


def hamiltonian_hubbard(x, nn, U, t, eps):
    """Hubbard chain of nn sites on the orbitals ``c(i, j...)``, i = 1..nn:
    :math:`\\sum_i (\\epsilon n_i + U n_{i\\uparrow} n_{i\\downarrow}) +
    t \\sum_i (c^\\dagger_i c_{i+1} + \\mathrm{h.c.})`.

    >>> c = snegfermionoperators("c")
    >>> t, U = snegrealconstants("t U")
    >>> hamiltonian_hubbard(c(), 2, U, t, 0) == t * hop(c(1), c(2)) + U * (hubbard(c(1)) + hubbard(c(2)))
    True
    """
    orb = _fermion_orbital(x, "hamiltonian_hubbard")
    site = lambda i: orb.species(i, *orb.idx)
    h = sum((eps * number(site(i)) + U * hubbard(site(i)) for i in range(1, nn + 1)), Expr(0))
    return h + sum((t * hop(site(i), site(i + 1)) for i in range(1, nn)), Expr(0))


# --- spin ------------------------------------------------------------------------

def _halfinteger(S_):
    S_ = sp.nsimplify(sp.sympify(S_))
    if not (2 * S_).is_Integer or S_ < 0:
        raise ValueError("the spin must be a non-negative integer or half-integer")
    return S_


def _szvalues(S_):
    return [S_ - k for k in range(int(2 * S_) + 1)]


def spinmatrixZ(S_):
    """Matrix of S^z for spin S in the basis S_z = S, S-1, ..., -S."""
    return sp.diag(*_szvalues(_halfinteger(S_)))


def spinmatrixP(S_):
    """Matrix of S^+ for spin S.

    >>> print(spinmatrixP(1))
    Matrix([[0, sqrt(2), 0], [0, 0, sqrt(2)], [0, 0, 0]])
    """
    S_ = _halfinteger(S_)
    sz = _szvalues(S_)
    return sp.Matrix(len(sz), len(sz), lambda i, j: (
        sp.sqrt(S_ * (S_ + 1) - sz[j] * (sz[j] + 1)) if sz[i] == sz[j] + 1 else 0))


def spinmatrixM(S_):
    """Matrix of S^- for spin S."""
    S_ = _halfinteger(S_)
    sz = _szvalues(S_)
    return sp.Matrix(len(sz), len(sz), lambda i, j: (
        sp.sqrt(S_ * (S_ + 1) - sz[j] * (sz[j] - 1)) if sz[i] == sz[j] - 1 else 0))


def spinmatrixX(S_):
    """Matrix of S^x for spin S in the basis S_z = S, S-1, ..., -S.

    >>> print(spinmatrixX(Rational(1, 2)))
    Matrix([[0, 1/2], [1/2, 0]])
    """
    return (spinmatrixP(S_) + spinmatrixM(S_)) / 2


def spinmatrixY(S_):
    """Matrix of S^y for spin S in the basis S_z = S, S-1, ..., -S.

    >>> print(spinmatrixY(Rational(1, 2)))
    Matrix([[0, -I/2], [I/2, 0]])
    """
    return (spinmatrixP(S_) - spinmatrixM(S_)) / (2 * I)


def spinxyzgen(g, spin=_HALF):
    """Spin operators (S^x, S^y, S^z) built from creation operators g(sigma).

    ``g`` maps a spin projection to a creation-type operator expression; the
    result is :math:`S^a = \\sum_{\\sigma\\sigma'} g(\\sigma)\\, S^a_{\\sigma\\sigma'}\\,
    g(\\sigma')^\\dagger`.
    """
    spin = _halfinteger(spin)
    if spin == _HALF:
        cr = [as_expr(g(UP)), as_expr(g(DO))]
        mats = [PauliX / 2, PauliY / 2, PauliZ / 2]
    else:
        cr = [as_expr(g(s)) for s in _szvalues(spin)]
        mats = [spinmatrixX(spin), spinmatrixY(spin), spinmatrixZ(spin)]
    an = [c.conj() for c in cr]
    return tuple(VMV(cr, m, an) for m in mats)


def _spinsite(x):
    return isinstance(x, Orbital) and x.species.is_spin


def spinxyz(x):
    """Spin operators (S^x, S^y, S^z) of a fermionic orbital or of a site
    ``S(j...)`` of spin operators.

    >>> c = snegfermionoperators("c")
    >>> sx, sy, sz = spinxyz(c(1))
    >>> komutator(sx, sy) == sp.I * sz
    True
    """
    if _spinsite(x):
        return tuple(x(t) for t in (SPININDEXx, SPININDEXy, SPININDEXz))
    if callable(x) and not isinstance(x, (Species, Orbital)):
        # Abstract orbital: a function (type, sigma) -> operator expression.
        return spinxyzgen(lambda s: x(CR, s))
    orb = _fermion_orbital(x, "spinxyz")
    if orb.species.spinless:
        raise TypeError("spinxyz requires fermions with spin")
    return spinxyzgen(lambda s: orb(CR, s), orb.species.spin)


def spinall(x):
    """(S^x, S^y, S^z, S^2) of a fermionic orbital."""
    sxyz = spinxyz(x)
    return sxyz + (inner(sxyz, sxyz),)


def spinss(x):
    """Square of the spin :math:`\\mathbf{S}^2` of a fermionic orbital. For spin
    1/2 it is 3/4 times the projector on the singly occupied states.

    >>> c = snegfermionoperators("c")
    >>> spinss(c(1)) == Rational(3, 4) * projector1(c(1))
    True
    """
    return spinall(x)[3]


def spinx(x):
    """Spin operator :math:`S^x` of a fermionic orbital,
    :math:`(c^\\dagger_\\uparrow c_\\downarrow + c^\\dagger_\\downarrow
    c_\\uparrow)/2` for spin 1/2, or of a site ``S(j...)`` of spin operators.

    >>> c = snegfermionoperators("c")
    >>> spinx(c(1))
    1/2*c(CR, 1, DO)*c(AN, 1, UP) + 1/2*c(CR, 1, UP)*c(AN, 1, DO)
    """
    return spinxyz(x)[0]


def spiny(x):
    """Spin operator :math:`S^y` of a fermionic orbital,
    :math:`(c^\\dagger_\\uparrow c_\\downarrow - c^\\dagger_\\downarrow
    c_\\uparrow)/2i` for spin 1/2, or of a site ``S(j...)`` of spin operators.

    >>> c = snegfermionoperators("c")
    >>> spiny(c(1))
    I/2*c(CR, 1, DO)*c(AN, 1, UP) - I/2*c(CR, 1, UP)*c(AN, 1, DO)
    """
    return spinxyz(x)[1]


def spinz(x):
    """Spin operator :math:`S^z` of a fermionic orbital,
    :math:`(n_\\uparrow - n_\\downarrow)/2` for spin 1/2, or of a site
    ``S(j...)`` of spin operators.

    >>> c = snegfermionoperators("c")
    >>> spinz(c(1))
    -1/2*c(CR, 1, DO)*c(AN, 1, DO) + 1/2*c(CR, 1, UP)*c(AN, 1, UP)
    >>> S = snegspinoperators("S")
    >>> spinz(S(1))
    S(1, SPININDEXz)
    """
    return spinxyz(x)[2]


def spinplus(x):
    """Spin raising operator :math:`S^+ = S^x + i S^y` of a fermionic orbital,
    :math:`c^\\dagger_\\uparrow c_\\downarrow` for spin 1/2, or of a site
    ``S(j...)`` of spin operators.

    >>> c = snegfermionoperators("c")
    >>> spinplus(c(1))
    c(CR, 1, UP)*c(AN, 1, DO)
    """
    if _spinsite(x):
        return x(SPININDEXp)
    s = spinxyz(x)
    return (s[0] + I * s[1]).expand()


def spinminus(x):
    """Spin lowering operator :math:`S^- = S^x - i S^y` of a fermionic orbital,
    :math:`c^\\dagger_\\downarrow c_\\uparrow` for spin 1/2, or of a site
    ``S(j...)`` of spin operators.

    >>> c = snegfermionoperators("c")
    >>> spinminus(c(1))
    c(CR, 1, DO)*c(AN, 1, UP)
    """
    if _spinsite(x):
        return x(SPININDEXm)
    s = spinxyz(x)
    return (s[0] - I * s[1]).expand()


def spinspin(x1, x2):
    """Scalar product S_1 . S_2 of the spin operators of two orbitals.

    >>> c = snegfermionoperators("c")
    >>> spinspin(c(1), c(2)) == spinspinz(c(1), c(2)) + spinspinxy(c(1), c(2))
    True
    >>> S = snegspinoperators("S", size=Rational(1, 2))
    >>> spinspin(S(1), S(1))
    3/4
    """
    return inner(spinxyz(x1), spinxyz(x2)).expand()


def spinspinpm(x1, x2):
    """The product :math:`S^+_1 S^-_2` of the spin operators of two orbitals."""
    return spinplus(x1) * spinminus(x2)


def spinspinmp(x1, x2):
    """The product :math:`S^-_1 S^+_2` of the spin operators of two orbitals."""
    return spinminus(x1) * spinplus(x2)


def spinspinxy(x1, x2):
    """Transverse part (S^+_1 S^-_2 + S^-_1 S^+_2)/2, so that
    spinspin = spinspinz + spinspinxy."""
    return (spinspinpm(x1, x2) + spinspinmp(x1, x2)) / 2


def spinspinz(x1, x2):
    """The product :math:`S^z_1 S^z_2` of the spin operators of two orbitals."""
    return spinz(x1) * spinz(x2)


def manyspin(orbitals):
    """Total spin (S^x, S^y, S^z, S^2) of a list of orbitals."""
    comps = [spinxyz(o) for o in orbitals]
    sxyz = tuple(sum((c[a] for c in comps), Expr(0)) for a in range(3))
    return sxyz + (inner(sxyz, sxyz),)


# --- isospin (charge SU(2)) ----------------------------------------------------------

def nambu(x, n=0):
    """Nambu spinor :math:`(c^\\dagger_\\uparrow, (-1)^n c_\\downarrow)`."""
    orb = _fermion_orbital(x, "nambu")
    _require_half(orb, "nambu")
    return [orb(CR, UP), (-1) ** n * orb(AN, DO)]


def isospinxyz(x, n=0):
    """Isospin operators (I^x, I^y, I^z) of an orbital; n selects the sign
    (-1)^n of the pairing terms (sublattice parity).

    >>> c = snegfermionoperators("c")
    >>> ix, iy, iz = isospinxyz(c(1))
    >>> komutator(ix, iy) == sp.I * iz, iz == (number(c(1)) - 1) / 2
    (True, True)
    """
    nam = nambu(x, n)
    nbar = [a.conj() for a in nam]
    return tuple(VMV(nam, m / 2, nbar) for m in (PauliX, PauliY, PauliZ))


isospin = isospinxyz


def isospinx(x, n=0):
    """Isospin operator :math:`I^x = (I^+ + I^-)/2` of a spin-1/2 orbital; see
    :func:`isospinxyz`."""
    return isospinxyz(x, n)[0]


def isospiny(x, n=0):
    """Isospin operator :math:`I^y = (I^+ - I^-)/2i` of a spin-1/2 orbital; see
    :func:`isospinxyz`."""
    return isospinxyz(x, n)[1]


def isospinz(x, n=0):
    """Isospin operator :math:`I^z = (n - 1)/2` of a spin-1/2 orbital; see
    :func:`isospinxyz`.

    >>> c = snegfermionoperators("c")
    >>> isospinz(c(1))
    -1/2 + 1/2*c(CR, 1, DO)*c(AN, 1, DO) + 1/2*c(CR, 1, UP)*c(AN, 1, UP)
    """
    return isospinxyz(x, n)[2]


def isospinplus(x, n=0):
    """Isospin raising operator :math:`I^+ = (-1)^n c^\\dagger_\\uparrow
    c^\\dagger_\\downarrow` of a spin-1/2 orbital; see :func:`isospinxyz`.

    >>> c = snegfermionoperators("c")
    >>> isospinplus(c(1)), isospinplus(c(1), 1)
    (-c(CR, 1, DO)*c(CR, 1, UP), c(CR, 1, DO)*c(CR, 1, UP))
    """
    i = isospinxyz(x, n)
    return (i[0] + I * i[1]).expand()


def isospinminus(x, n=0):
    """Isospin lowering operator :math:`I^- = (-1)^n c_\\downarrow c_\\uparrow`
    of a spin-1/2 orbital; see :func:`isospinxyz`.

    >>> c = snegfermionoperators("c")
    >>> isospinminus(c(1)) == conj(isospinplus(c(1)))
    True
    """
    i = isospinxyz(x, n)
    return (i[0] - I * i[1]).expand()


def manyisospin(orbitals, ns=None):
    """Total isospin (I^x, I^y, I^z, I^2) of a list of orbitals with signs ns."""
    orbitals = list(orbitals)
    if ns is None:
        ns = [0] * len(orbitals)
    if len(ns) != len(orbitals):
        raise ValueError("manyisospin: orbitals and ns have different lengths")
    comps = [isospinxyz(o, n) for o, n in zip(orbitals, ns)]
    ixyz = tuple(sum((c[a] for c in comps), Expr(0)).expand() for a in range(3))
    return ixyz + (inner(ixyz, ixyz).expand(),)


# --- projectors on the states of a spin-1/2 orbital ---------------------------------------

PROJ0, PROJUP, PROJDO, PROJ2, PROJ1, PROJ02 = 1, 2, 3, 4, 5, 6


def projector(x, which):
    """Projector on a subspace of a spin-1/2 orbital: empty (PROJ0), spin up
    (PROJUP), spin down (PROJDO), doubly occupied (PROJ2), singly occupied
    (PROJ1), empty or doubly occupied (PROJ02).

    >>> c = snegfermionoperators("c")
    >>> projector(c(1), PROJ1) == number(c(1)) - 2 * hubbard(c(1))
    True
    """
    orb = _fermion_orbital(x, "projector")
    _require_half(orb, "projector")
    nu, nd = number(orb, UP), number(orb, DO)
    if which == PROJ0:
        return (1 - nu) * (1 - nd)
    if which == PROJUP:
        return nu * (1 - nd)
    if which == PROJDO:
        return nd * (1 - nu)
    if which == PROJ2:
        return nu * nd
    if which == PROJ1:
        return projector(orb, PROJUP) + projector(orb, PROJDO)
    if which == PROJ02:
        return projector(orb, PROJ0) + projector(orb, PROJ2)
    raise ValueError(f"unknown projector {which!r}")


def projector0(x):
    """Projector on the empty state of a spin-1/2 orbital,
    :math:`(1 - n_\\uparrow)(1 - n_\\downarrow)`.

    >>> c = snegfermionoperators("c")
    >>> projector0(c(1)) + projector1(c(1)) + projector2(c(1))
    1
    """
    return projector(x, PROJ0)


def projectorUP(x):
    """Projector on the state with one spin-up electron of a spin-1/2 orbital,
    :math:`n_\\uparrow (1 - n_\\downarrow)`."""
    return projector(x, PROJUP)


def projectorDO(x):
    """Projector on the state with one spin-down electron of a spin-1/2
    orbital, :math:`n_\\downarrow (1 - n_\\uparrow)`."""
    return projector(x, PROJDO)


def projector1(x):
    """Projector on the singly occupied states of a spin-1/2 orbital,
    :math:`n - 2 n_\\uparrow n_\\downarrow`.

    >>> c = snegfermionoperators("c")
    >>> projector1(c(1)) == projectorUP(c(1)) + projectorDO(c(1))
    True
    """
    return projector(x, PROJ1)


def projector2(x):
    """Projector on the doubly occupied state of a spin-1/2 orbital,
    :math:`n_\\uparrow n_\\downarrow`."""
    return projector(x, PROJ2)


def projector02(x):
    """Projector on the empty and the doubly occupied state of a spin-1/2
    orbital, the complement of :func:`projector1`."""
    return projector(x, PROJ02)


def projectorEphi(x, phi):
    """Projector on the state :math:`(|0\\rangle + e^{-i\\phi}|2\\rangle)/\\sqrt2`
    of a spin-1/2 orbital, with :math:`|2\\rangle = c^\\dagger_\\uparrow
    c^\\dagger_\\downarrow |0\\rangle`."""
    orb = _fermion_orbital(x, "projectorEphi")
    _require_half(orb, "projectorEphi")
    phi = sp.sympify(phi)
    return (projector(orb, PROJ0) + projector(orb, PROJ2)
            + sp.exp(I * phi) * (orb(AN, DO) * orb(AN, UP))
            + sp.exp(-I * phi) * (orb(CR, UP) * orb(CR, DO))) / 2


def projectorOphi(x, phi):
    """Projector on the state :math:`(|0\\rangle - e^{-i\\phi}|2\\rangle)/\\sqrt2`."""
    orb = _fermion_orbital(x, "projectorOphi")
    return projector(orb, PROJ02) - projectorEphi(orb, phi)


def projectorE(x):
    """Projector on the state :math:`(|0\\rangle + |2\\rangle)/\\sqrt2` of a
    spin-1/2 orbital."""
    return projectorEphi(x, 0)


def projectorO(x):
    """Projector on the state :math:`(|0\\rangle - |2\\rangle)/\\sqrt2`."""
    return projectorOphi(x, 0)


# --- further constructors and transformations ---------------------------------

def matrixhop(T, x1, x2):
    """Hopping with a matrix in spin space,
    :math:`\\sum_{\\sigma\\sigma'} T_{\\sigma\\sigma'} c^\\dagger_{1\\sigma}
    c_{2\\sigma'} + \\mathrm{h.c.}`

    ``T`` is a 2 by 2 matrix with rows and columns ordered as (UP, DO); the
    orbitals must be spin-1/2 fermions. Spin-orbit coupling and hopping in
    a rotated spin frame are of this form.
    """
    T = sp.Matrix(T)
    if T.shape != (2, 2):
        raise ValueError(f"matrixhop: expected a 2 by 2 matrix, got shape {T.shape}")
    o1, o2 = _pair(x1, x2, "matrixhop")
    _require_half(o1, "matrixhop")
    _require_half(o2, "matrixhop")
    res = Expr(0)
    for i, s1 in enumerate((UP, DO)):
        for j, s2 in enumerate((UP, DO)):
            if T[i, j] != 0:
                term = o1(CR, s1) * o2(AN, s2)
                res = res + T[i, j] * term + sp.conjugate(T[i, j]) * term.conj()
    return res


def invertspin(x):
    """Reverse the spin projection of all operators, :math:`\\sigma \\to -\\sigma`
    (UP and DO are exchanged for spin 1/2). The spin index is the last
    index of each operator; spinless operators are not changed.

    SNEG defines ``invertspin`` for spin 1/2 only.
    """
    if isinstance(x, (list, tuple)):
        return type(x)(invertspin(y) for y in x)
    from .core import Op
    x = as_expr(x)
    res = Expr(0)
    for s, c in x.terms.items():
        ops = []
        for o in s:
            if not o.sp.is_fermion or o.sp.spinless:
                ops.append(o)
            elif o.sp.spin == _HALF:
                ops.append(Op(o.sp, o.t, o.idx[:-1] + (1 - o.idx[-1],)))
            else:
                ops.append(Op(o.sp, o.t, o.idx[:-1] + (-o.idx[-1],)))
        res = res + Expr._from_string(tuple(ops), c)
    return res


def spinspinsymmetric(orbitals):
    """Average of :math:`\\mathbf{S}_a \\cdot \\mathbf{S}_b` over all pairs of
    the given orbitals."""
    import itertools
    pairs = list(itertools.combinations(list(orbitals), 2))
    if not pairs:
        raise ValueError("spinspinsymmetric needs at least two orbitals")
    return (sum((spinspin(a, b) for a, b in pairs), Expr(0)) / len(pairs)).simplify()


def mcross(a, b):
    """Vector product of two triples of operators, with the
    non-commutative product: (a x b)_i = eps_ijk a_j b_k."""
    a, b = [as_expr(x) for x in a], [as_expr(x) for x in b]
    if len(a) != 3 or len(b) != 3:
        raise ValueError("mcross: both arguments must have three components")
    return [a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]
