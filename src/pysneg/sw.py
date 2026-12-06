# SPDX-License-Identifier: GPL-2.0-or-later
"""Schrieffer-Wolff transformation of operator expressions.

The Hamiltonian :math:`H = H_0 + V` is block-diagonalised with respect to a
projector P (:math:`Q = 1 - P`) by

.. math:: H_\\mathrm{eff} = e^{S} H e^{-S}, \\qquad S = S_1 + S_2 + \\ldots,

with the anti-Hermitian, block-off-diagonal generator S, :math:`S_n` of
order :math:`V^n`. With :math:`R_n` the part of order n of
:math:`e^{S'} H e^{-S'}`, :math:`S' = S_1 + \\ldots + S_{n-1}`,

.. math:: [H_0, S_n] = P R_n Q + Q R_n P, \\qquad
          H_\\mathrm{eff}^{(n)} = P R_n P .

:math:`H_0` must be diagonal in the occupation numbers of the *local* modes:
the fermion modes and X-operator sites that appear in products of number
operators in :math:`H_0` or in P. Every other operator must be an
eigenoperator of the rest of :math:`H_0`, :math:`[H_0, o] = \\lambda o` (band
energies, linear bosons, Zeeman terms).

Method. For a normal-ordered monomial M and a polynomial f of occupation
numbers, :math:`f(n) M = M f(n + \\Delta)`. The local modes contained in M
have fixed occupations before and after M acts, so :math:`[H_0, M] = M g(n)`
with a polynomial g in the occupations of the other local modes, and M is
split into eigenoperators with projectors onto their values; likewise
:math:`P M = M P(\\text{final})` and :math:`M P = M P(\\text{initial})`.
Internally an operator is a sum of terms *monomial times product of
occupation indicators*, in which the monomial contains every local fermion
mode at most once and no diagonal X-operator, and the indicators (which
stand to the right of the monomial) refer to modes that it does not contain.
"""

from __future__ import annotations

import itertools
import math

import sympy as sp
from sympy import S

from .core import (EMPTY, FERMION, SUM, XOP, Expr, Op, Species, _accumulate, _index_key,
                   _norm_index, _normal_order, _product, _require_auto, as_expr, komutator)
from .sums import (LatticeIndex, LatticeVector, _add_sum_term, _marker, _mul_terms, _rename,
                   _split, sum as symsum, sumCollect, sumSimplifyKD)

__all__ = ["schriefferwolff", "eigenoperators"]


# --- polynomials of occupation indicators ---------------------------------------------
#
# An indicator is a tuple (family, indices, value): the projector on the
# occupied state of a fermion mode (value 1) or on the state ``value`` of an
# X-operator site. A polynomial is a dict {frozenset of indicators: coefficient};
# indicators are idempotent, and two different states of one site exclude
# each other.

_EMPTYSET = frozenset()
_ONE = {_EMPTYSET: S.One}


def _union(i1, i2):
    if not i1:
        return i2
    if not i2:
        return i1
    u = i1 | i2
    seen = {}
    for f, idx, v in u:
        if f.kind == XOP and seen.setdefault((f, idx), v) != v:
            return None
    return u


def _pmul(p, q):
    res = {}
    for i1, c1 in p.items():
        for i2, c2 in q.items():
            u = _union(i1, i2)
            if u is not None:
                _accumulate(res, u, c1 * c2)
    return res


def _padd(p, q, scale=1):
    res = dict(p)
    for i, c in q.items():
        _accumulate(res, i, scale * c)
    return res


def _iset(ind, occ):
    """Indicators with the occupations ``occ`` {mode: value} inserted; None
    if the product vanishes."""
    if not ind or not occ:
        return ind
    out = []
    for i in ind:
        k = (i[0], i[1])
        if k in occ:
            if occ[k] != i[2]:
                return None
        else:
            out.append(i)
    return ind if len(out) == len(ind) else frozenset(out)


def _pset(p, occ):
    res = {}
    for i, c in p.items():
        j = _iset(i, occ)
        if j is not None:
            _accumulate(res, j, c)
    return res


def _modes(p):
    return {(i[0], i[1]) for ind in p for i in ind}


def _modekey(o):
    return (o.sp, o.idx[:-2]) if o.sp.kind == XOP else (o.sp, o.idx)


def _sortkey(k):
    return (k[0].name, tuple(_index_key(i) for i in k[1]))


def _keyop(i):
    """The operator of an indicator: a number operator or a diagonal X-operator."""
    f, idx, v = i
    if f.kind == XOP:
        return Expr._raw({(Op(f, 0, idx + (v, v)),): S.One})
    return Expr._from_string((Op(f, 0, idx), Op(f, 1, idx)))


def _lattice_zero(d):
    """True if d is a non-zero lattice displacement: an integer combination
    of lattice vectors plus an integer."""
    d = sp.expand(d)
    vecs = [s for s in d.free_symbols if isinstance(s, LatticeVector)]
    if d.is_Integer:
        return d != 0
    if not vecs or len(vecs) != len(d.free_symbols):
        return False
    try:
        poly = sp.Poly(d, *vecs)
    except sp.PolynomialError:
        return False
    return poly.total_degree() == 1 and all(c.is_Integer for c in poly.coeffs())


def _kd(c):
    """Kronecker deltas of sites that differ by a lattice displacement vanish."""
    if not c.has(sp.KroneckerDelta):
        return c
    return c.replace(lambda u: isinstance(u, sp.KroneckerDelta)
                     and _lattice_zero(u.args[0] - u.args[1]), lambda u: S.Zero)


def _skeleton(e, reps):
    """The expression with every subexpression that is not rational in
    symbols replaced by a dummy symbol."""
    if e.is_Symbol or e.is_Rational:
        return e
    if e.is_Add or e.is_Mul:
        return e.func(*[_skeleton(a, reps) for a in e.args])
    if e.is_Pow and e.exp.is_Integer:
        return sp.Pow(_skeleton(e.base, reps), e.exp)
    if e not in reps:
        reps[e] = sp.Dummy()
    return reps[e]


def _fieldsum(c):
    """Sum of fractions, added term by term in the field of rational
    functions. This is much faster than sympy.cancel, which expands the
    numerator over the common denominator of all terms at once."""
    reps = {}
    terms = [_skeleton(a, reps) for a in sp.Add.make_args(c)]
    gens = sorted(set().union(*[a.free_symbols for a in terms]), key=sp.default_sort_key)
    if not gens:
        return sp.Add(*terms)
    K = sp.QQ.frac_field(*gens)
    tot = K.zero
    for a in terms:
        tot += K.from_sympy(a)
    return K.to_sympy(tot).xreplace({v: k for k, v in reps.items()})


def _cancel(c):
    """A single fraction with cancelled common factors."""
    c = _kd(sp.sympify(c))
    if c.is_number or c == 0:
        return c
    try:
        if c.has(sp.I, sp.Float):
            return sp.cancel(c)
        return _fieldsum(c)
    except (sp.PolynomialError, sp.CoercionFailed, NotImplementedError):
        return sp.together(c)


def _clean(c):
    """Intermediate form of a coefficient: a sum of terms divided by
    products of energy denominators. Only products are distributed over
    sums (sympy.expand would also expand powers of the denominators and
    split exponentials), and no common denominator is formed, which would
    be very slow in high orders; the fractions are combined in the final
    result."""
    c = _kd(sp.sympify(c))
    if c.is_number or c == 0:
        return c
    return sp.expand_mul(c)


def _divide(c, w):
    """c/w with the sign of the denominator fixed, so that the fractions of
    a process and of its reverse combine."""
    if w.could_extract_minus_sign():
        return -c / (-w)
    return c / w


def _polyterm(ops):
    """Polynomial of a product of fermion number operators and diagonal
    X-operators (a canonically ordered string), or None."""
    cr, an, ind = [], [], []
    for o in ops:
        if o.sp.kind == XOP:
            if o.idx[-1] != o.idx[-2]:
                return None
            ind.append((o.sp, o.idx[:-2], o.idx[-1]))
        elif o.sp.kind == FERMION:
            (cr if o.t == 0 else an).append((o.sp, o.idx))
        else:
            return None
    if sorted(cr, key=_sortkey) != sorted(an, key=_sortkey) or len(set(cr)) != len(cr):
        return None
    sign = S.One
    if cr:
        prod = _normal_order(tuple(x for k in cr for x in (Op(k[0], 0, k[1]), Op(k[0], 1, k[1]))))
        prod = {s: d for s, d in ((s, _kd(d)) for s, d in prod.items()) if d != 0}
        fermions = tuple(o for o in ops if o.sp.kind == FERMION)
        if len(prod) != 1 or prod.get(fermions) not in (1, -1):
            return None
        sign = prod[fermions]
    return {frozenset(ind + [(f, idx, 1) for f, idx in cr]): sign}


def _poly(expr):
    """Polynomial of an expression in number operators, or None."""
    res = {}
    for s, c in as_expr(expr).expand().terms.items():
        bound, ops = _split(s)
        p = None if bound else _polyterm(ops)
        if p is None:
            return None
        res = _padd(res, p, c)
    return res


def _idempotent(p):
    d = _padd(_pmul(p, p), p, -1)
    return all(sp.simplify(c) == 0 for c in d.values())


# --- context ---------------------------------------------------------------------------

class _Context:
    """The local polynomial of H0, the projector, and the energies of the
    operators that are not local."""

    def __init__(self, H0, P):
        self.memo = {}
        self.cache = {}
        self.lattice = None
        H0 = as_expr(H0).expand()
        if isinstance(P, (tuple, list)):
            self._init_lattice(H0, P)
        else:
            self._init_explicit(H0, P)

    # explicit modes
    def _init_explicit(self, H0, P):
        loc, lin = {}, {}
        for s, c in H0.terms.items():
            bound, ops = _split(s)
            p = None if bound else _polyterm(ops)
            if p is None:
                _accumulate(lin, s, c)
            else:
                loc = _padd(loc, p, c)
        self.lin = Expr._raw(lin)
        pp = _ONE if P is None else _poly(P)
        if pp is None or not _idempotent(pp):
            raise ValueError(f"the projector {P!r} must be a polynomial in fermion number "
                             "operators or diagonal X-operators with P^2 = P")
        keys = _modes(loc) | _modes(pp)
        self.is_local = lambda o: (o.sp.kind in (FERMION, XOP)) and _modekey(o) in keys
        self.f = lambda ks: loc
        self.P = lambda ks, sites: pp

    # projector rule on a lattice
    def _init_lattice(self, H0, P):
        family, fn = P
        if not (isinstance(family, Species) and family.kind == FERMION and callable(fn)):
            raise TypeError("a projector rule is a pair (c, f) of a fermion family and a "
                            "function of an orbital, e.g. (c, projector1)")
        R0 = None
        for s in H0.terms:
            bound, _ = _split(s)
            if len(bound) == 1 and isinstance(bound[0], LatticeIndex) \
                    and bound[0].indextype == "Lattice":
                R0 = bound[0]
                break
        if R0 is None:
            raise ValueError("with a projector rule, H0 must contain a sum over a declared "
                             "lattice index")
        self.lattice = R0
        tmpl, lin = {}, Expr(0)
        for s, c in H0.terms.items():
            bound, ops = _split(s)
            if not bound:
                if any(o.sp == family for o in ops):
                    raise ValueError(_lattice_msg(Expr._raw({s: c})))
                lin = lin + Expr._raw({s: c})
                continue
            for ops2, d in self._at_R0(bound, ops).items():
                p = _polyterm(ops2)
                heads = set() if p is None else {k[0] for k in _modes(p)}
                if not heads:
                    lin = lin + symsum(Expr._raw({ops2: c * d}), R0)
                elif heads == {family}:
                    tmpl = _padd(tmpl, p, c * d)
                else:
                    raise ValueError(_lattice_msg(Expr._raw({ops2: c * d})))
        self.lin = lin
        self.is_local = lambda o: o.sp == family
        toff = sorted({self.offset(k[1][0]) for k in _modes(tmpl)}, key=sp.default_sort_key)
        sitepoly = {}

        def ppoly(site):
            if site not in sitepoly:
                q = _poly(fn(family(site)))
                if q is None or not _idempotent(q):
                    raise ValueError(f"the projector {fn(family(site))!r} must be a polynomial "
                                     "in fermion number operators with P^2 = P")
                sitepoly[site] = q
            return sitepoly[site]

        def f(ks):
            off = {self.offset(k[1][0]) for k in ks}
            shifts = sorted({sp.expand(a - b) for a in off for b in toff},
                            key=sp.default_sort_key)
            res = {}
            for d in shifts:
                res = _padd(res, self.shift_poly(tmpl, d))
            return res

        def proj(ks, sites):
            res = _ONE
            for site in sorted({k[1][0] for k in ks} | set(sites), key=sp.default_sort_key):
                res = _pmul(res, ppoly(site))
            return res
        self.f, self.P = f, proj

    def _at_R0(self, bound, ops):
        """Summand of a sum over one lattice index, written with the index R0."""
        R0 = self.lattice
        if len(bound) != 1 or not (isinstance(bound[0], LatticeIndex)
                                   and bound[0].indextype == "Lattice"):
            raise ValueError(_lattice_msg(Expr._raw({(_marker(bound),) + tuple(ops): S.One})))
        if bound[0] == R0:
            return {tuple(ops): S.One}
        return _normal_order(_rename(ops, {bound[0]: R0}))

    def offset(self, site):
        d = sp.expand(sp.sympify(site) - self.lattice)
        if self.lattice in d.free_symbols or not (d.is_Integer or _lattice_zero(d)):
            raise ValueError("with a projector rule, the sites must be of the form "
                             f"{self.lattice} + n: {site}")
        return d

    def shift_index(self, i, d):
        if isinstance(i, int) or i is None:
            return i
        return _norm_index(sp.expand(i.subs(self.lattice, self.lattice + d)))

    def shift_ind(self, ind, d):
        return frozenset((f, tuple(self.shift_index(i, d) for i in idx), v) for f, idx, v in ind)

    def shift_poly(self, p, d):
        if d == 0:
            return p
        R0 = self.lattice
        return {self.shift_ind(i, d): sp.sympify(c).subs(R0, R0 + d) for i, c in p.items()}

    # analysis of operator strings
    def energy(self, o):
        """lambda with [H0, o] = lambda o for an operator that is not local."""
        if o not in self.memo:
            k = sumSimplifyKD(komutator(self.lin, Expr._raw({(o,): S.One})).expand())
            k = k.map_coeffs(_clean)
            if k.is_zero:
                self.memo[o] = S.Zero
            elif set(k.terms) == {(o,)}:
                self.memo[o] = k.terms[(o,)]
            else:
                raise ValueError("H0 is not diagonal in the occupation numbers: "
                                 f"[H0, {o!r}] is not proportional to {o!r}")
        return self.memo[o]

    def analyze(self, ops):
        """Occupations of the local modes of a string before (init) and after
        (fin) it acts, and the sum of the energies of its other operators."""
        if ops not in self.cache:
            init, fin, lam = {}, {}, S.Zero
            for o in ops:
                if not self.is_local(o):
                    lam += self.energy(o)
                    continue
                if o.sp.kind == FERMION and o.sp.ordering != EMPTY:
                    raise ValueError(f"the local fermion operators {o.sp.name} must have the "
                                     "default ordering (EMPTY)")
                if self.energy(o) != 0:
                    raise ValueError("H0 is not diagonal in the occupation numbers: "
                                     f"[H0, {o!r}] is not proportional to {o!r}")
                k = _modekey(o)
                if o.sp.kind == XOP:
                    init[k], fin[k] = o.idx[-1], o.idx[-2]
                else:
                    init.setdefault(k, 0)
                    fin.setdefault(k, 0)
                    (fin if o.t == 0 else init)[k] = 1
            self.cache[ops] = (init, fin, lam)
        return self.cache[ops]


def _lattice_msg(x):
    return ("with a projector rule, the operators of H0 and V must be in sums over one "
            f"declared lattice index with sites R + n: {x!r}")


# --- terms -----------------------------------------------------------------------------
#
# An operator is a dict {(string, indicators): coefficient}; the string can
# start with the marker of a symbolic sum. In lattice mode the strings are
# summands at the lattice index R0 and the sum over R0 is implicit.

def _normalize(ctx, out, s, ind, c):
    """Add c * string * indicators (a canonically ordered string, the
    indicators to its right) to the terms ``out``."""
    c = _kd(sp.sympify(c))
    if c == 0:
        return
    bound, ops = _split(s)
    init, fin, _ = ctx.analyze(ops)
    ind = _iset(ind, init)
    if ind is None:
        return
    both = [k for k in init if k[0].kind == FERMION and init[k] == 1 and fin[k] == 1]
    xd = [o for o in ops if o.sp.kind == XOP and o.idx[-1] == o.idx[-2] and ctx.is_local(o)]
    if not both and not xd:
        _accumulate(out, (s, ind), c)
        return
    bs = set(both)
    bare = tuple(o for o in ops if not (o in xd or (o.sp.kind == FERMION and ctx.is_local(o)
                                                    and (o.sp, o.idx) in bs)))
    if both:
        both.sort(key=_sortkey)
        pairs = tuple(x for k in both for x in (Op(k[0], 0, k[1]), Op(k[0], 1, k[1])))
        prod = {t: d for t, d in ((t, _kd(d)) for t, d in _product(bare, pairs).items()) if d != 0}
        strip = tuple(o for o in ops if o not in xd)
        if len(prod) != 1 or prod.get(strip) not in (1, -1):
            raise ValueError(f"the term {Expr._raw({ops: S.One})!r} is not a product of operators "
                             "that can be separated into number operators and a remainder")
        c = c * prod[strip]
    new = _union(ind, frozenset([(k[0], k[1], 1) for k in both]
                                + [(o.sp, o.idx[:-2], o.idx[-1]) for o in xd]))
    if new is None:
        return
    if bound:
        tmp = {}
        _add_sum_term(tmp, bound, bare, c)
        for s2, c2 in tmp.items():
            _accumulate(out, (s2, new), c2)
    else:
        _accumulate(out, (bare, new), c)


def _terms(ctx, expr):
    out = {}
    for s, c in as_expr(expr).expand().terms.items():
        _normalize(ctx, out, s, _EMPTYSET, c)
    return out


def _lattice_terms(ctx, expr):
    """Summand terms at R0 and the constant of a lattice expression."""
    out, const = {}, S.Zero
    for s, c in as_expr(expr).expand().terms.items():
        bound, ops = _split(s)
        if not bound:
            if ops:
                raise ValueError(_lattice_msg(Expr._raw({s: c})))
            const += c
            continue
        for ops2, d in ctx._at_R0(bound, ops).items():
            _normalize(ctx, out, ops2, _EMPTYSET, c * d)
    return out, const


def _tidy(terms):
    res = {}
    for k, c in terms.items():
        c = _clean(c)
        if c != 0:
            res[k] = c
    return res


def _expr(ctx, terms):
    """Terms as an operator expression."""
    res = Expr(0)
    ops = {}
    for (s, ind), c in terms.items():
        if ind not in ops:
            e = Expr(1)
            for i in sorted(ind, key=lambda i: _sortkey(i) + (i[2],)):
                e = e * _keyop(i)
            ops[ind] = e
        res = res + Expr._raw({s: c}) * ops[ind]
    if ctx.lattice is not None and not res.is_zero:
        res = symsum(res, ctx.lattice)
    return res


def _prod(ctx, out, t1, c1, t2, c2):
    """M1 p1 M2 p2 = (M1 M2) p1(final occupations of M2) p2."""
    (s1, i1), (s2, i2) = t1, t2
    _, ops2 = _split(s2)
    i1 = _iset(i1, ctx.analyze(ops2)[1])
    if i1 is None:
        return
    ind = _union(i1, i2)
    if ind is None:
        return
    if (s1 and s1[0].sp.kind == SUM) or (s2 and s2[0].sp.kind == SUM):
        res = {}
        _mul_terms(res, s1, c1, s2, c2)
        for s, c in res.items():
            _normalize(ctx, out, s, ind, c)
    else:
        c12 = c1 * c2
        for s, d in _product(s1, s2).items():
            _normalize(ctx, out, s, ind, c12 * d)


def _sites(term):
    s, ind = term
    _, ops = _split(s)
    return {o.idx[0] for o in ops if o.idx} | {i[1][0] for i in ind if i[1]}


def _shift(ctx, term, c, d):
    """The term with R0 -> R0 + d: a list of (term, coefficient)."""
    if d == 0:
        return [(term, c)]
    s, ind = term
    R0 = ctx.lattice
    ind = ctx.shift_ind(ind, d)
    c = sp.sympify(c).subs(R0, R0 + d)
    return [((s2, ind), c * e) for s2, e in
            _normal_order(_rename(s, {R0: R0 + d}, "subs")).items()]


def _kom(ctx, a, b):
    """Commutator of two operators. In lattice mode only the relative
    offsets of overlapping supports contribute, since terms of even fermion
    parity on disjoint sites commute."""
    out = {}
    if ctx.lattice is None:
        for t1, c1 in a.items():
            for t2, c2 in b.items():
                _prod(ctx, out, t1, c1, t2, c2)
                _prod(ctx, out, t2, -c2, t1, c1)
        return _tidy(out)
    for t1, c1 in a.items():
        o1 = {ctx.offset(x) for x in _sites(t1)}
        for t2, c2 in b.items():
            o2 = {ctx.offset(x) for x in _sites(t2)}
            for d in sorted({sp.expand(x - y) for x in o1 for y in o2}, key=sp.default_sort_key):
                for t3, c3 in _shift(ctx, t2, c2, d):
                    _prod(ctx, out, t1, c1, t3, c3)
                    _prod(ctx, out, t3, -c3, t1, c1)
    return _tidy(out)


def _scale(terms, x):
    return {k: c * x for k, c in terms.items()}


def _sum(lists):
    out = {}
    for terms in lists:
        for k, c in terms.items():
            _accumulate(out, k, c)
    return _tidy(out)


def _values(k):
    """Values of the occupation of a mode and the projectors on them."""
    f, idx = k
    if f.kind == XOP:
        return [(v, {frozenset([(f, idx, v)]): S.One}) for v in range(len(f.states))]
    n = frozenset([(f, idx, 1)])
    return [(1, {n: S.One}), (0, {_EMPTYSET: S.One, n: S.NegativeOne})]


def _components(ctx, term, c):
    """Eigenoperator components [(omega, term, coefficient), ...] of a term."""
    s, ind = term
    _, ops = _split(s)
    init, fin, lam = ctx.analyze(ops)
    f = ctx.f(list(init))
    g = _padd(_pset(f, fin), _pset(f, init), -1)
    g = {i: d for i, d in g.items() if d != 0}
    spect = sorted(_modes(g), key=_sortkey)
    out = []
    for choice in itertools.product(*[_values(k) for k in spect]):
        occ = {k: v for k, (v, _) in zip(spect, choice)}
        w = lam + builtin_total(_pset(g, occ).values())
        p = {ind: c}
        for _, proj in choice:
            p = _pmul(p, proj)
        w = _cancel(w)
        for i, d in p.items():
            if d != 0:
                out.append((w, (s, i), d))
    return out


def builtin_total(values):
    res = S.Zero
    for v in values:
        res += v
    return res


def _block(ctx, terms, which):
    """P X P (which="P") or P X Q + Q X P (which="O")."""
    out = {}
    for term, c in terms.items():
        s, ind = term
        _, ops = _split(s)
        init, fin, _ = ctx.analyze(ops)
        pp = ctx.P(list(init), _sites(term) if ctx.lattice is not None else ())
        pi, pf = _pset(pp, init), _pset(pp, fin)
        if which == "P":
            factor = _pmul(pf, pi)
        else:
            factor = _padd(_padd(pf, pi), _pmul(pf, pi), -2)
        for i, d in _pmul({ind: c}, factor).items():
            _accumulate(out, (s, i), d)
    return _tidy(out)


def _iszero(w):
    return w == 0 or sp.simplify(w) == 0


def _solve(ctx, terms):
    """L(X) with [H0, L(X)] = X for a block-off-diagonal X."""
    out, zero = {}, {}
    for term, c in terms.items():
        for w, t, d in _components(ctx, term, c):
            if _iszero(w):
                _accumulate(zero, t, d)
            else:
                _accumulate(out, t, _divide(d, w))
    zero = _tidy(zero)
    if zero:
        raise ValueError("resonance: the block-off-diagonal component "
                         f"{_expr(ctx, zero)!r} has a vanishing energy denominator, "
                         "so P and Q are degenerate")
    return _tidy(out)


def _compositions(n):
    """Ordered lists of positive integers with the sum n."""
    if n == 0:
        return [()]
    return [(k,) + rest for k in range(1, n + 1) for rest in _compositions(n - k)]


def _final(x, simplify):
    x = sumCollect(sumSimplifyKD(as_expr(x).map_coeffs(_cancel)))
    return x.map_coeffs(simplify) if simplify is not None else x


def schriefferwolff(H0, V, P, n, generator=False, simplify=sp.factor):
    """Schrieffer-Wolff transformation of :math:`H = H_0 + V` to order n.

    Returns the list :math:`[P H_0 P, P V P, P H_\\mathrm{eff}^{(2)} P,
    \\ldots, P H_\\mathrm{eff}^{(n)} P]` of operator expressions; with
    ``generator=True`` the pair ``(list, [S1, ..., Sn])``. In particular
    :math:`H_\\mathrm{eff}^{(2)} = \\tfrac12 P [S_1, V] P` with
    :math:`[H_0, S_1] = P V Q + Q V P`.

    ``P`` is the projector, written with number operators of the local
    modes (or diagonal X-operators), e.g. ``projector1(d())``; it must
    satisfy :math:`P^2 = P`. :math:`H_0` must be diagonal in the occupation
    numbers of the local modes, and all other operators of V must be
    eigenoperators of the rest of :math:`H_0` (see the module
    documentation). A ``ValueError`` is raised for a resonance: an
    off-diagonal component with a vanishing energy denominator. The
    generator of the highest order is computed only with
    ``generator=True``.

    For translation-invariant Hamiltonians written as sums over a declared
    lattice index, ``P`` can be a rule ``(c, f)``: the local projector
    ``f(c(R))`` on every site. This is supported to second order.

    The coefficients of the result are combined into single fractions and
    then simplified with the function ``simplify`` (default
    ``sympy.factor``; None: no further simplification). ``sympy.simplify``
    can be very slow for the large rational functions of high orders.

    >>> c = snegfermionoperators("c")
    >>> t, U = snegrealconstants("t U")
    >>> H0 = U * (hubbard(c(1)) + hubbard(c(2)))
    >>> P = projector1(c(1)) * projector1(c(2))
    >>> h = schriefferwolff(H0, -t * hop(c(1), c(2)), P, 2)
    >>> (h[2] - 4 * t**2 / U * P * (spinspin(c(1), c(2)) - Rational(1, 4))).simplify()
    0
    """
    _require_auto("schriefferwolff", H0, V)
    n = int(n)
    if n < 0:
        raise ValueError("the order must be a non-negative integer")
    lat = isinstance(P, (tuple, list))
    if lat and n > 2:
        raise ValueError("projector rules (c, f) for lattice sums are supported up to "
                         "second order")
    ctx = _Context(H0, P)
    if lat:
        v, vc = _lattice_terms(ctx, V)
        h0, h0c = _lattice_terms(ctx, H0)
        for (s, _), _c in v.items():
            if builtin_total(o.parity for o in s) % 2:
                raise ValueError("with a projector rule, the terms of V must contain an even "
                                 f"number of fermion operators: {Expr._raw({s: S.One})!r}")
    else:
        v, vc = _terms(ctx, V), S.Zero
        h0, h0c = _terms(ctx, H0), S.Zero
    v, h0 = _tidy(v), _tidy(h0)
    Sg, C, R, memo = {}, {}, {}, {}

    def nested(c, base):
        """[S_c1, [S_c2, ... [S_ck, base]]]; base is "v" or the order m of C_m."""
        if not c:
            return v if base == "v" else C[base]
        if (c, base) not in memo:
            memo[(c, base)] = _kom(ctx, Sg[c[0]], nested(c[1:], base))
        return memo[(c, base)]

    heff = [_block(ctx, h0, "P")]
    for m in range(1, n + 1):
        if m == 2 and n == 2 and not generator:
            # P R_2 P = 1/2 P [S_1, V] P, since S_1 is block-off-diagonal
            heff.append(_block(ctx, _scale(_kom(ctx, Sg[1], v), sp.Rational(1, 2)), "P"))
            continue
        if m == 1:
            R[m] = v
        else:
            parts = [_scale(nested(c[:-1], c[-1]), sp.Rational(1, math.factorial(len(c))))
                     for c in _compositions(m) if len(c) > 1]
            parts += [_scale(nested(c, "v"), sp.Rational(1, math.factorial(len(c))))
                      for c in _compositions(m - 1)]
            R[m] = _sum(parts)
        heff.append(_block(ctx, R[m], "P"))
        if m < n or generator:
            od = _block(ctx, R[m], "O")
            C[m] = _scale(od, -1)
            Sg[m] = _solve(ctx, od)
    out = []
    for j, h in enumerate(heff):
        e = _expr(ctx, h) + (h0c if j == 0 else vc if j == 1 else 0)
        out.append(_final(e, simplify))
    if generator:
        return out, [_final(_expr(ctx, Sg[m]), simplify) for m in range(1, n + 1)]
    return out


def eigenoperators(O, H0):
    """Decomposition :math:`O = \\sum_\\omega O_\\omega` into eigenoperators of
    :math:`H_0`, :math:`[H_0, O_\\omega] = \\omega O_\\omega`: a list of pairs
    ``(omega, O_omega)``. :math:`H_0` must be diagonal in the occupation
    numbers of the local modes (see :func:`schriefferwolff`); O must not
    contain symbolic sums.

    >>> c = snegfermionoperators("c")
    >>> eps, U = snegrealconstants("epsilon U")
    >>> eigenoperators(c(CR, UP), eps * number(c()) + U * hubbard(c()))
    [(U + epsilon, -c(CR, DO)*c(CR, UP)*c(AN, DO)), (epsilon, c(CR, UP) + c(CR, DO)*c(CR, UP)*c(AN, DO))]
    """
    _require_auto("eigenoperators", O, H0)
    O = as_expr(O)
    if O._summed():
        raise ValueError("expressions with symbolic sums are not supported; decompose "
                         "the summand")
    ctx = _Context(H0, None)
    groups = {}
    for term, c in _tidy(_terms(ctx, O)).items():
        for w, t, d in _components(ctx, term, c):
            for w0 in groups:
                if _iszero(w - w0):
                    w = w0
                    break
            _accumulate(groups.setdefault(w, {}), t, d)
    res = []
    for w, terms in groups.items():
        e = _expr(ctx, _tidy(terms))
        if not e.is_zero:
            res.append((w, e))
    return res
