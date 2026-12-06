# SPDX-License-Identifier: GPL-2.0-or-later
"""Spin algebras and Hubbard X-operators.

A spin operator ``S(j..., t)`` carries the site indices ``j...`` and the
component ``t`` (``SPININDEXx``, ``SPININDEXy``, ``SPININDEXz``,
``SPININDEXp``, ``SPININDEXm``); ``S(j...)`` denotes the site. Operators on
different sites commute, and on the same site

.. math:: [S^a, S^b] = i \\varepsilon_{abc} S^c, \\qquad
          [S^z, S^\\pm] = \\pm S^\\pm, \\qquad [S^+, S^-] = 2 S^z .

The component can also be a symbol declared with
``snegspincomponentindexes``, with the values 1, 2, 3 (x, y, z); products
of such operators on a common site are kept in the given order, and
``komutator`` writes their commutators with the Levi-Civita symbol.

The ordering and the reduction of products are part of the algebra core
(:mod:`pysneg.core`); this module holds the functions that work with spin
operators: changes of the component set, representations in terms of
fermions and bosons, exact diagonalisation of spin clusters, tensor
operators, and the Hubbard X-operators :math:`X^{ab} = |a\\rangle\\langle b|`.
"""

from __future__ import annotations

import functools
import itertools
import warnings

import sympy as sp
from sympy import I, Rational, S

from .core import (AN, CR, DO, SPIN, UP, XOP, Expr, Op, Orbital, Species, SpinComponentIndex,
                   _HUBBARDATOM, _orbital, as_expr, komutator, spinoperator)
from .ops import (number, spinmatrixM, spinmatrixP, spinmatrixX, spinmatrixY, spinmatrixZ,
                  spinxyz)
from .sums import ScalarSum, _split, sum as symsum

__all__ = [
    "spincomponents", "spinclustermatrices", "jordanwigner", "holsteinprimakoff",
    "schwingerbosons", "abrikosov", "spintensor", "stevens", "rotatespin",
    "xoperator", "xtofermions", "fermionstox", "xtospin", "mapoperators",
]

_HALF = Rational(1, 2)
_SPINMATRIX = {1: spinmatrixX, 2: spinmatrixY, 3: spinmatrixZ, 4: spinmatrixP, 5: spinmatrixM}


def mapoperators(expr, fn):
    """Replace single operators in an expression.

    ``fn`` is called with every operator (an :class:`~pysneg.core.Op`) and
    returns its replacement, an operator expression, or None to keep the
    operator. The products are formed again with the replacements.
    """
    if isinstance(expr, (list, tuple)):
        return type(expr)(mapoperators(x, fn) for x in expr)
    cache = {}
    res = Expr(0)
    for s, c in as_expr(expr).terms.items():
        bound, ops = _split(s)
        term = Expr(1)
        for o in ops:
            if o not in cache:
                r = fn(o)
                cache[o] = Expr._raw({(o,): S.One}) if r is None else as_expr(r)
            term = term * cache[o]
        # The summation indices of the term are restored after the product
        # is formed.
        res = res + (symsum(term * c, bound) if bound else term * c)
    return res


def _spinfamily(x, what):
    if not (isinstance(x, Species) and x.kind == SPIN):
        raise TypeError(f"{what}: {x!r} is not a family of spin operators")
    return x


def _spinsite(x, what):
    if not (isinstance(x, Orbital) and x.species.kind == SPIN):
        raise TypeError(f"{what}: {x!r} is not a spin site such as S(1)")
    return x


def _spinop(sp_, site, c):
    return Expr._raw({(Op(sp_, 0, tuple(site) + (c,)),): S.One})


def _component(o, what):
    """The component 1, ..., 5 of a spin operator; symbolic components are
    rejected."""
    t = o.idx[-1]
    if not isinstance(t, int):
        raise ValueError(f"{what}: the operator {o!r} has a symbolic component; write out "
                         "the sums over components with spincomponents, or substitute the "
                         "component, first")
    return t


def _spinmap(expr, family, f):
    """Replace S(j, t) of a family using f(j, t) for t = 3, 4, 5 (z, +, -)."""
    def fn(o):
        if o.sp != family:
            return None
        j, t = o.idx[:-1], _component(o, "representation of spin operators")
        if t == 1:
            return (f(j, 4) + f(j, 5)) / 2
        if t == 2:
            return (f(j, 4) - f(j, 5)) / (2 * I)
        return f(j, t)
    return mapoperators(expr, fn)


def _component_sums(c):
    """Write out the sums over spin components in a scalar."""
    def explicit(e):
        ci = [b for b in e.bound if isinstance(b, SpinComponentIndex)]
        rest = [b for b in e.bound if not isinstance(b, SpinComponentIndex)]
        tot = sp.Add(*[e.summand.subs(dict(zip(ci, v)))
                       for v in itertools.product((1, 2, 3), repeat=len(ci))])
        return ScalarSum(tot, *rest) if rest else tot
    for _ in range(10):  # nested sums
        if not c.has(ScalarSum):
            break
        new = c.replace(
            lambda e: isinstance(e, ScalarSum) and any(isinstance(b, SpinComponentIndex)
                                                       for b in e.bound), explicit)
        if new == c:
            break
        c = new
    return c


def _expand_component_sums(expr):
    """Write out the sums over the symbolic spin components (1, 2, 3)."""
    res = Expr(0)
    for s, c in as_expr(expr).terms.items():
        bound, ops = _split(s)
        c = _component_sums(c)
        ci = [b for b in bound if isinstance(b, SpinComponentIndex)]
        if not ci:
            res = res + Expr._raw({s: c})
            continue
        rest = [b for b in bound if not isinstance(b, SpinComponentIndex)]
        body = Expr._raw({ops: c})
        tot = Expr(0)
        for v in itertools.product((1, 2, 3), repeat=len(ci)):
            tot = tot + body.subs(dict(zip(ci, v)))
        res = res + (symsum(tot, rest) if rest else tot)
    return res


def spincomponents(expr, basis="ZPM"):
    """Rewrite all spin operators in terms of :math:`S^z, S^\\pm`
    (``basis="ZPM"``) or of :math:`S^x, S^y, S^z` (``"XYZ"``).

    Together with the automatic ordering this gives a unique form, also for
    spins without a declared size. For sizes above 1/2, products of
    Cartesian components on one site are reduced back to
    :math:`S^z, S^\\pm`, so that the ``"XYZ"`` form is stable only for spin
    1/2 and for spins without a size.

    Sums over symbolic components declared with
    :func:`~pysneg.core.snegspincomponentindexes` are written out as the
    three terms x, y, z; other summation indices and free symbolic
    components are kept.

    >>> S = snegspinoperators("S")
    >>> spincomponents(S(1, SPININDEXx), "ZPM")
    1/2*S(1, SPININDEXp) + 1/2*S(1, SPININDEXm)
    >>> spincomponents(S(1, SPININDEXp) * S(2, SPININDEXm), "XYZ")
    S(1, SPININDEXx)*S(2, SPININDEXx) - I*S(1, SPININDEXx)*S(2, SPININDEXy) + I*S(1, SPININDEXy)*S(2, SPININDEXx) + S(1, SPININDEXy)*S(2, SPININDEXy)
    """
    if basis not in ("ZPM", "XYZ"):
        raise ValueError('the component set must be "ZPM" or "XYZ"')
    if isinstance(expr, (list, tuple)):
        return type(expr)(spincomponents(x, basis) for x in expr)
    expr = _expand_component_sums(expr)

    def fn(o):
        if o.sp.kind != SPIN:
            return None
        j, t = o.idx[:-1], o.idx[-1]
        if basis == "ZPM":
            if t == 1:
                return (_spinop(o.sp, j, 4) + _spinop(o.sp, j, 5)) / 2
            if t == 2:
                return (_spinop(o.sp, j, 4) - _spinop(o.sp, j, 5)) / (2 * I)
        else:
            if t == 4:
                return _spinop(o.sp, j, 1) + I * _spinop(o.sp, j, 2)
            if t == 5:
                return _spinop(o.sp, j, 1) - I * _spinop(o.sp, j, 2)
        return None
    return mapoperators(expr, fn)


def spinclustermatrices(h, sites, blocks=True, sparse=False):
    """Matrices of a spin Hamiltonian on a finite cluster.

    ``sites`` lists the spin sites, ``[S(1), S(2), ...]``; their families
    need a numerical size. The product basis is :math:`|m_1, \\ldots,
    m_N\\rangle` with each m from +s to -s and the first site varying
    slowest. With ``blocks=True`` the result is a list of pairs
    ``((Sz,), matrix)`` for the subspaces of the total :math:`S^z`;
    otherwise the full matrix is returned. The matrices are SymPy matrices
    (sparse ones with ``sparse=True``).

    >>> S = snegspinoperators("S", size=Rational(1, 2))
    >>> [(qn, sorted(m.eigenvals())) for qn, m in spinclustermatrices(spinspin(S(1), S(2)), [S(1), S(2)])]
    [((-1,), [1/4]), ((0,), [-3/4, 1/4]), ((1,), [1/4])]
    """
    sites = [_spinsite(x, "spinclustermatrices") for x in sites]
    for x in sites:
        if x.species.size is None or not x.species.size.is_number:
            raise ValueError(f"the spin {x.species.name} needs a declared numerical size, "
                             f'e.g. spinoperator("{x.species.name}", size=1)')
    sizes = [x.species.size for x in sites]
    dims = [int(2 * s) + 1 for s in sizes]
    dim = 1
    for d in dims:
        dim *= d
    index = {(x.species, x.idx): k for k, x in enumerate(sites)}
    if len(index) != len(sites):
        raise ValueError("the list of sites contains duplicates")

    @functools.lru_cache(maxsize=None)
    def embed(k, t):
        before = 1
        for d in dims[:k]:
            before *= d
        after = dim // (before * dims[k])
        m = sp.SparseMatrix(_SPINMATRIX[t](sizes[k]))
        entries = {}
        for (r, c), v in m.todok().items():
            for a in range(before):
                for b in range(after):
                    entries[((a * dims[k] + r) * after + b, (a * dims[k] + c) * after + b)] = v
        return sp.SparseMatrix(dim, dim, entries)

    mat = sp.SparseMatrix(dim, dim, {})
    for s, c in as_expr(h).terms.items():
        term = sp.SparseMatrix.eye(dim) * c
        for o in s:
            k = index.get((o.sp, o.idx[:-1])) if o.sp.kind == SPIN else None
            if k is None:
                raise ValueError(f"{o!r} is not an operator of the listed spin sites")
            term = term * embed(k, _component(o, "spinclustermatrices"))
        mat = mat + term
    form = (lambda m: sp.ImmutableSparseMatrix(m)) if sparse else (lambda m: sp.Matrix(m))
    if not blocks:
        return form(mat)
    sz = [S.Zero]
    for s in sizes:
        sz = [a + s - n for a in sz for n in range(int(2 * s) + 1)]
    if any(sz[r] != sz[c] for (r, c), v in mat.todok().items() if v != 0):
        raise ValueError("the operator does not conserve the total S^z; use blocks=False")
    out = []
    for value in sorted(set(sz)):
        pos = [i for i, v in enumerate(sz) if v == value]
        out.append(((value,), form(mat.extract(pos, pos))))
    return out


# --- representations in terms of fermions and bosons --------------------------------

def jordanwigner(expr, family, f, sites):
    """Jordan-Wigner transformation of spin-1/2 operators,

    .. math:: S^+_k = f^\\dagger_k \\prod_{l<k} (1 - 2 n_l), \\qquad
              S^z_k = n_k - \\tfrac12,

    for the sites with the index tuples ``sites`` (in this order); ``f`` is
    a family of spinless fermions.

    >>> S = snegspinoperators("S", size=Rational(1, 2))
    >>> f = snegspinlessfermionoperators("f")
    >>> jordanwigner(S(1, SPININDEXz), S, f, [(1,), (2,)])
    -1/2 + f(CR, 1)*f(AN, 1)
    >>> jordanwigner(S(1, SPININDEXp) * S(2, SPININDEXm), S, f, [(1,), (2,)])
    f(CR, 1)*f(AN, 2)
    """
    _spinfamily(family, "jordanwigner")
    if family.size != _HALF:
        raise ValueError("the Jordan-Wigner transformation requires spin-1/2 operators")
    if not (isinstance(f, Species) and f.is_fermion and f.spinless):
        raise TypeError(f"{f!r} must be a family of spinless fermions")
    sites = [tuple(Orbital(family, j if isinstance(j, (list, tuple)) else (j,)).idx)
             for j in sites]
    images = {}
    string = Expr(1)
    for j in sites:
        images[j] = {4: (f(CR, *j) * string).expand(), 5: (string * f(AN, *j)).expand(),
                     3: number(f(*j)) - _HALF}
        string = string * (1 - 2 * number(f(*j)))

    def image(j, t):
        if j not in images:
            raise ValueError(f"the site {j} is not in the list of sites")
        return images[j][t]
    return _spinmap(expr, family, image).expand()


def holsteinprimakoff(expr, family, b, n):
    """Holstein-Primakoff transformation :math:`S^z = s - b^\\dagger b`,
    :math:`S^+ = \\sqrt{2s - b^\\dagger b}\\, b`, keeping the terms with at
    most ``n`` boson operators.

    Each same-site product :math:`(S^z)^m (S^\\pm)^a` is expanded exactly in
    normal-ordered boson operators, using the Newton series
    :math:`h(b^\\dagger b) = \\sum_m \\Delta^m h(0)/m!\\, (b^\\dagger)^m b^m`.
    The coefficients are exact in s. The spin family needs a declared size.
    """
    _spinfamily(family, "holsteinprimakoff")
    if family.size is None:
        raise ValueError(f"the spin {family.name} needs a declared size")
    if not (isinstance(b, Species) and b.is_boson):
        raise TypeError(f"{b!r} must be a family of bosonic operators")
    s = family.size

    def newton(h, m):
        return sp.Add(*[(-1) ** (m - l) * sp.binomial(m, l) * h(l)
                        for l in range(m + 1)]) / sp.factorial(m)

    def run(site, comps):
        nz = comps.count(3)
        a = len(comps) - nz
        cr, an = b(CR, *site), b(AN, *site)
        res = Expr(0)
        if 5 in comps:
            if 4 in comps:
                raise ValueError("a product of S^+ and S^- on one site is not in normal form")

            def h(x):
                return (s - a - x) ** nz * sp.Mul(*[sp.sqrt(2 * s - x - k) for k in range(a)])
            for m in range((n - a) // 2 + 1):
                res = res + newton(h, m) * cr ** (m + a) * an ** m
        else:
            def h(x):
                return (s - x) ** nz * sp.Mul(*[sp.sqrt(2 * s - x - k) for k in range(a)])
            for m in range((n - a) // 2 + 1):
                res = res + newton(h, m) * cr ** m * an ** (m + a)
        return res

    res = Expr(0)
    for string, c in spincomponents(expr).terms.items():
        bound, string = _split(string)
        term = Expr(1)
        k = 0
        while k < len(string):
            o = string[k]
            if o.sp != family:
                term = term * Expr._raw({(o,): S.One})
                k += 1
                continue
            site = o.idx[:-1]
            comps = []
            while k < len(string) and string[k].sp == family and string[k].idx[:-1] == site:
                comps.append(_component(string[k], "holsteinprimakoff"))
                k += 1
            term = term * run(site, comps)
        term = Expr._raw({t: x for t, x in term.terms.items()
                          if sum(1 for o in t if o.sp == b) <= n})
        res = res + (symsum(term * c, bound) if bound else term * c)
    return res


def schwingerbosons(expr, family, bosons):
    """Schwinger-boson representation :math:`S^+ = a^\\dagger b`,
    :math:`S^- = b^\\dagger a`, :math:`S^z = (a^\\dagger a - b^\\dagger b)/2`
    (with the constraint :math:`a^\\dagger a + b^\\dagger b = 2s`);
    ``bosons`` is the pair ``(a, b)``."""
    _spinfamily(family, "schwingerbosons")
    a, b = bosons
    if not (isinstance(a, Species) and a.is_boson and isinstance(b, Species) and b.is_boson):
        raise TypeError(f"{a!r} and {b!r} must be families of bosonic operators")

    def image(j, t):
        if t == 3:
            return (a(CR, *j) * a(AN, *j) - b(CR, *j) * b(AN, *j)) / 2
        if t == 4:
            return a(CR, *j) * b(AN, *j)
        return b(CR, *j) * a(AN, *j)
    return _spinmap(expr, family, image).expand()


def abrikosov(expr, family, f):
    """Abrikosov pseudofermion representation :math:`\\mathbf{S} =
    f^\\dagger \\mathbf{S} f` with fermions ``f`` of the same spin as the spin
    operators (faithful in the subspace with one fermion per site)."""
    _spinfamily(family, "abrikosov")
    if not (isinstance(f, Species) and f.is_fermion and not f.spinless):
        raise TypeError(f"{f!r} must be a family of fermions with spin")
    if family.size is None or f.spin != family.size:
        raise ValueError(f"the fermion {f.name} must have the spin {family.size} "
                         "of the spin operators")

    @functools.lru_cache(maxsize=None)
    def image(j, t):
        v = spinxyz(f(*j))
        if t == 3:
            return v[2]
        return (v[0] + I * v[1]).expand() if t == 4 else (v[0] - I * v[1]).expand()
    return _spinmap(expr, family, image).expand()


# --- tensor operators and rotations ---------------------------------------------------

def _tensor(family, site, k, q):
    """T_k^q of the spin at the given site."""
    res = (-1 / sp.sqrt(2)) ** k * _spinop(family, site, 4) ** k
    for p in range(k - 1, q - 1, -1):
        res = (komutator(_spinop(family, site, 5), res)
               / sp.sqrt((k + p + 1) * (k - p))).expand()
    return res


def spintensor(k, q, site):
    """Spherical tensor operator :math:`T_k^q` of the spin ``site``, with
    :math:`T_k^k = (-S^+/\\sqrt2)^k` and :math:`T_k^{q-1} = [S^-, T_k^q]/
    \\sqrt{(k+q)(k-q+1)}`, so that :math:`T_1^0 = S^z` and :math:`T_2^0 =
    (3 (S^z)^2 - \\mathbf{S}^2)/\\sqrt6`."""
    site = _spinsite(site, "spintensor")
    if k < 0 or abs(q) > k:
        raise ValueError("the rank must satisfy k >= 0 and -k <= q <= k")
    return _tensor(site.species, site.idx, k, q)


_stevens_s = sp.Symbol("_stevens_s", positive=True)
_stevens_S = spinoperator("_stevensS", size=_stevens_s)


@functools.lru_cache(maxsize=None)
def _stevens(k, q):
    """O_k^q for a spin of symbolic size. For q > 0, O_k^(+-q) is
    proportional to (-1)^q T_k^q +- T_k^-q, normalised such that the
    coefficient of (S^z)^(k-q) (S^+)^q is L/2 (L/(2i) for -q), where L is
    the leading coefficient of the primitive integer polynomial proportional
    to d^q P_k(z)/dz^q; for q = 0 the coefficient of (S^z)^k is L."""
    if k == 0:
        return Expr(1)
    p = abs(q)
    z = sp.Dummy("z")
    coeffs = sp.Poly(sp.diff(sp.legendre(k, z), z, p), z).all_coeffs()
    lcm = functools.reduce(sp.ilcm, [c.q for c in coeffs], 1)
    coeffs = [c * lcm for c in coeffs]
    L = coeffs[0] / functools.reduce(sp.igcd, coeffs, 0)
    tp = (-1) ** p * _tensor(_stevens_S, (), k, p)
    tm = _tensor(_stevens_S, (), k, -p)
    mono = (Op(_stevens_S, 0, (3,)),) * (k - p) + (Op(_stevens_S, 0, (4,)),) * p
    alpha = tp.terms[mono]
    if p == 0:
        res = tp * (L / alpha)
    elif q > 0:
        res = (tp + tm) * (L / (2 * alpha))
    else:
        res = (tp - tm) * (L / (2 * I * alpha))
    return res.expand()


def stevens(k, q, site):
    """Stevens operator :math:`O_k^q` (normalisation of Abragam and
    Bleaney) of the spin ``site``, e.g. :math:`O_2^0 = 3 (S^z)^2 - s(s+1)`
    and :math:`O_2^2 = (S^x)^2 - (S^y)^2`. The spin family needs a declared
    size; the operators vanish for k > 2s.

    >>> T = snegspinoperators("T", size=1)
    >>> stevens(2, 0, T(1))
    -2 + 3*T(1, SPININDEXz)*T(1, SPININDEXz)
    """
    site = _spinsite(site, "stevens")
    if k < 0 or abs(q) > k:
        raise ValueError("the rank must satisfy k >= 0 and -k <= q <= k")
    if site.species.size is None:
        raise ValueError(f"the spin {site.species.name} needs a declared size")
    generic = _stevens(k, q)
    res = Expr(0)
    for s, c in generic.terms.items():
        term = Expr(c.subs(_stevens_s, site.species.size))
        for o in s:
            term = term * _spinop(site.species, site.idx, o.idx[-1])
        res = res + term
    return res.expand()


def rotatespin(expr, family, r):
    """Rotate the spin vectors, :math:`\\mathbf{S}_j \\to R\\, \\mathbf{S}_j`,
    with a 3 by 3 matrix ``r`` or a function of the site indices that
    returns it. The result is in Cartesian components."""
    _spinfamily(family, "rotatespin")

    def fn(o):
        if o.sp != family:
            return None
        j, t = o.idx[:-1], _component(o, "rotatespin")
        m = sp.Matrix(r(*j) if callable(r) else r)
        if m.shape != (3, 3):
            raise ValueError(f"the rotation {m} must be a 3 by 3 matrix")
        v = [sum((m[a, c] * _spinop(family, j, c + 1) for c in range(3)), Expr(0))
             for a in range(3)]
        if t <= 3:
            return v[t - 1]
        return v[0] + I * v[1] if t == 4 else v[0] - I * v[1]
    return mapoperators(expr, fn).expand()


# --- Hubbard X-operators ------------------------------------------------------------

def _xfamily(x, what, hubbard=True):
    if not (isinstance(x, Species) and x.kind == XOP):
        raise TypeError(f"{what}: {x!r} is not a family of X-operators")
    if hubbard and (set(x.states) != set(_HUBBARDATOM[0])
                    or [x.parities[x.states.index(a)] for a in _HUBBARDATOM[0]]
                    != list(_HUBBARDATOM[1])):
        raise ValueError(f"{x.name} must be declared with the states of the Hubbard atom, "
                         f'snegxoperators("{x.name}")')
    return x


def _halffermion(c, what):
    if not (isinstance(c, Species) and c.is_fermion and not c.spinless and c.spin == _HALF):
        raise TypeError(f"{what}: {c!r} must be a family of spin-1/2 fermions")
    return c


def xoperator(orbital, a, b):
    """The X-operator :math:`|a\\rangle\\langle b|` of the Hubbard atom in
    terms of the fermion operators of an orbital. The states are ``"0"``,
    ``"UP"`` :math:`= c^\\dagger_\\uparrow|0\\rangle`, ``"DO"`` and ``"2"``
    :math:`= c^\\dagger_\\uparrow c^\\dagger_\\downarrow|0\\rangle`.

    >>> c = snegfermionoperators("c")
    >>> xoperator(c(1), "UP", "0"), xoperator(c(1), "2", "2") == hubbard(c(1))
    (c(CR, 1, UP) + c(CR, 1, DO)*c(CR, 1, UP)*c(AN, 1, DO), True)
    """
    orb = _orbital(orbital)
    _halffermion(orb.species, "xoperator")
    for x in (a, b):
        if x not in _HUBBARDATOM[0]:
            raise ValueError(f'{x!r} is not one of the states "0", "UP", "DO", "2"')
    cr = {"0": Expr(1), "UP": orb(CR, UP), "DO": orb(CR, DO), "2": orb(CR, UP) * orb(CR, DO)}
    p0 = (1 - number(orb, UP)) * (1 - number(orb, DO))
    return (cr[a] * p0 * cr[b].conj()).expand()


def xtofermions(expr, x, c):
    """Replace the X-operators of the Hubbard atom by fermion operators,
    ``X(j, a, b)`` by ``xoperator(c(j), a, b)``."""
    _xfamily(x, "xtofermions")
    _halffermion(c, "xtofermions")

    def fn(o):
        if o.sp != x:
            return None
        return xoperator(c(*o.idx[:-2]), x.states[o.idx[-2]], x.states[o.idx[-1]])
    return mapoperators(expr, fn).expand()


def fermionstox(expr, c, x):
    """Replace spin-1/2 fermion operators by X-operators of the Hubbard
    atom, :math:`c^\\dagger_\\uparrow = X^{\\uparrow 0} + X^{2\\downarrow}`,
    :math:`c^\\dagger_\\downarrow = X^{\\downarrow 0} - X^{2\\uparrow}`."""
    _halffermion(c, "fermionstox")
    _xfamily(x, "fermionstox")

    def fn(o):
        if o.sp != c:
            return None
        j, sigma = o.idx[:-1], o.idx[-1]
        if sigma == UP:
            res = x(*j, "UP", "0") + x(*j, "2", "DO")
        elif sigma == DO:
            res = x(*j, "DO", "0") - x(*j, "2", "UP")
        else:
            raise ValueError(f"the spin index of {o!r} must be UP or DO")
        return res if o.t == 0 else res.conj()
    return mapoperators(expr, fn).expand()


def xtospin(expr, x, family):
    """X-operators of singly occupied sites as spin-1/2 operators:
    :math:`X^{\\uparrow\\uparrow} = 1/2 + S^z`, :math:`X^{\\downarrow\\downarrow}
    = 1/2 - S^z`, :math:`X^{\\uparrow\\downarrow} = S^+`. Terms with
    X-operators that involve the empty or doubly occupied state are dropped
    (with a warning)."""
    _xfamily(x, "xtospin")
    _spinfamily(family, "xtospin")
    up, do = x.states.index("UP"), x.states.index("DO")
    e = as_expr(expr)
    kept = Expr._raw({s: c for s, c in e.terms.items()
                      if all(o.sp != x or {o.idx[-2], o.idx[-1]} <= {up, do} for o in s)})
    dropped = (e - kept).simplify()
    if not dropped.is_zero:
        warnings.warn("terms with X-operators outside the singly occupied subspace "
                      f"were dropped: {dropped!r}", stacklevel=2)

    def fn(o):
        if o.sp != x:
            return None
        j, a, b = o.idx[:-2], o.idx[-2], o.idx[-1]
        if a == b:
            return _HALF + (1 if a == up else -1) * _spinop(family, j, 3)
        return _spinop(family, j, 4 if a == up else 5)
    return mapoperators(kept, fn).expand()
