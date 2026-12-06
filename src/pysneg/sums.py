# SPDX-License-Identifier: GPL-2.0-or-later
"""Symbolic sums over operator indices.

``sum(expr, k, sigma)`` is the sum of an operator expression or a scalar
over the symbolic indices k and sigma, for instance the band Hamiltonian
``sum(eps(k)*c(CR, k, sigma)*c(AN, k, sigma), k, sigma)``. The range of an
index is not specified; it is the set of values of the index in the model.

Sums are part of the operator algebra:

* a product of sums is the sum of the products; summation indices that
  occur in both factors are renamed (k, k1, k2, ...);
* Kronecker deltas of a summation index are summed, :math:`\\sum_k
  \\delta_{kq} f(k) = f(q)`;
* factors that do not depend on the summation indices are moved out of the
  sum, and a sum whose operators do not depend on the indices is a scalar
  sum (class :class:`ScalarSum`) that multiplies the operators;
* summation indices are renamed to a standard choice (the name without
  trailing digits, then numbered), and the summand is symmetrised over the
  permutations of the indices that leave the operator string unchanged.
  Sums that differ in the names of the indices or by such a permutation
  are therefore equal.

The standard form is found by trying all permutations of the summation
indices of a term; for more than six equivalent indices this step is
skipped.
"""

from __future__ import annotations

import builtins
import itertools
import math
import re

import sympy as sp
from sympy.utilities.iterables import iterable
from sympy import S

from .core import (SUM, Expr, Op, SpinComponentIndex, Species, _accumulate, _index_key,
                   _normal_order, _product)

__all__ = [
    "sum", "ScalarSum", "sumSimplifyKD", "sumShift", "sumMomentumCanonical", "sumExpand", "sumCollect",
    "sumSimplify", "sumFullSimplify",
    "sumThread", "sum2list", "sumAbstractIndex", "sumNameIndex",
    "FactorSeparableSumCustom", "sumCollectSimplifyKD",
    "LatticeIndex", "LatticeVector", "sneglatticeindexes", "snegmomentumindexes",
    "sneglatticevectors", "latticeindexQ", "momentumindexQ", "latticesize",
]

_SUM = Species("sum", SUM)


# --- indices of periodic lattices ------------------------------------------------

class LatticeIndex(sp.Symbol):
    """Summation index that labels the unit cells (``indextype="Lattice"``)
    or the crystal momenta (``"Momentum"``) of a periodic lattice with
    ``size`` unit cells. A real symbol."""

    __slots__ = ("indextype", "size")

    def __new__(cls, name, indextype, size):
        if indextype not in ("Lattice", "Momentum"):
            raise ValueError('the index type must be "Lattice" or "Momentum"')
        size = sp.sympify(size)
        if size.is_number and not (size.is_Integer and size > 0):
            raise ValueError(f"the lattice size {size} must be a positive integer "
                             "or a symbolic expression")
        obj = sp.Symbol.__xnew__(cls, name, real=True)
        obj.indextype = indextype
        obj.size = size
        return obj

    def __getnewargs_ex__(self):
        return ((self.name, self.indextype, self.size), {})

    def __reduce_ex__(self, protocol):
        return (LatticeIndex, (self.name, self.indextype, self.size))

    def _hashable_content(self):
        return super()._hashable_content() + (self.indextype, self.size)


class LatticeVector(sp.Symbol):
    """A lattice vector that can be used as a displacement, ``c(CR, R + a1)``."""

    __slots__ = ()

    def __new__(cls, name):
        return sp.Symbol.__xnew__(cls, name, real=True)

    def __getnewargs_ex__(self):
        return ((self.name,), {})

    def __reduce_ex__(self, protocol):
        return (LatticeVector, (self.name,))

    def _hashable_content(self):
        return super()._hashable_content() + ("latticevector",)


def _declare(names, make):
    out = []
    for a in names:
        out.extend(str(a).replace(",", " ").split())
    objs = tuple(make(n) for n in out)
    return objs[0] if len(objs) == 1 else objs


def sneglatticeindexes(names, size):
    """``R, R2 = sneglatticeindexes("R R2", Ns)`` declares summation indices
    that label the unit cells of a periodic lattice with ``Ns`` cells (a
    positive integer or a symbol).

    >>> Ns = snegpositiveconstants("N_s")
    >>> R = sneglatticeindexes("R", Ns)
    >>> latticeindexQ(R), momentumindexQ(R), latticesize(R)
    (True, False, N_s)
    """
    return _declare([names] if isinstance(names, str) else names,
                    lambda n: LatticeIndex(n, "Lattice", size))


def snegmomentumindexes(names, size):
    """``k, q = snegmomentumindexes("k q", Ns)`` declares summation indices
    that label the crystal momenta of a periodic lattice with ``Ns`` cells.
    Momentum labels are defined modulo reciprocal-lattice vectors.

    >>> Ns = snegpositiveconstants("N_s")
    >>> R = sneglatticeindexes("R", Ns)
    >>> k, q = snegmomentumindexes("k q", Ns)
    >>> sumSimplifyKD(sum(sp.exp(sp.I * (k - q) * R), R))
    N_s*KroneckerDelta(k, q)
    """
    return _declare([names] if isinstance(names, str) else names,
                    lambda n: LatticeIndex(n, "Momentum", size))


def sneglatticevectors(*names):
    """Declare lattice vectors for use as displacements."""
    return _declare(names, LatticeVector)


def latticeindexQ(x):
    """True if x is an index of unit cells declared with
    :func:`sneglatticeindexes`."""
    return isinstance(x, LatticeIndex) and x.indextype == "Lattice"


def momentumindexQ(x):
    """True if x is a crystal momentum declared with
    :func:`snegmomentumindexes`."""
    return isinstance(x, LatticeIndex) and x.indextype == "Momentum"


def latticesize(x):
    """Number of unit cells associated with a lattice or momentum index."""
    if not isinstance(x, LatticeIndex):
        raise TypeError(f"{x!r} is not a lattice or momentum index")
    return x.size


# --- names of summation indices ------------------------------------------------------

def _root(name):
    m = re.fullmatch(r"(.*?\D)\d+", name)
    return m.group(1) if m else name


def _like(sym, name):
    """A symbol with the given name and the properties of ``sym``."""
    if isinstance(sym, LatticeIndex):
        return LatticeIndex(name, sym.indextype, sym.size)
    if isinstance(sym, SpinComponentIndex):
        return SpinComponentIndex(name)
    return sp.Symbol(name, **sym.assumptions0)


def _family(sym):
    extra = (sym.indextype, sym.size) if isinstance(sym, LatticeIndex) else ()
    return (_root(sym.name), type(sym).__name__, tuple(sorted(sym.assumptions0.items()))) + extra


def _fresh(sym, used):
    """A symbol like ``sym`` with a name that is not in the set ``used``."""
    root = _root(sym.name)
    i = 1
    while f"{root}{i}" in used:
        i += 1
    used.add(f"{root}{i}")
    return _like(sym, f"{root}{i}")


def _flatten(indices):
    out = []
    for i in indices:
        if isinstance(i, (list, tuple, sp.Tuple)):
            out.extend(_flatten(i))
        else:
            out.append(i)
    return out


def _targets(bound, taken):
    """Standard names for the summation indices: for each family of
    equivalent indices the list of its members and of the new symbols."""
    taken = set(taken)
    fams = {}
    for b in sorted(bound, key=lambda x: x.name):
        fams.setdefault(_family(b), []).append(b)
    out = []
    for key in sorted(fams, key=str):
        members = fams[key]
        root, names, n = key[0], [], 0
        while len(names) < len(members):
            name = root if n == 0 else f"{root}{n}"
            n += 1
            if name not in taken:
                names.append(name)
                taken.add(name)
        out.append((members, [_like(members[0], x) for x in names]))
    return out


def _assignments(fams):
    """All maps of the summation indices to their standard names."""
    if math.prod(math.factorial(len(m)) for m, _ in fams) > 720:
        yield {a: b for m, t in fams for a, b in zip(m, t)}
        return
    for perms in itertools.product(*[itertools.permutations(t) for _, t in fams]):
        yield {a: b for (m, _), p in zip(fams, perms) for a, b in zip(m, p)}


# --- sums of scalars ---------------------------------------------------------------

class ScalarSum(sp.Expr):
    """Sum of a scalar over symbolic indices, ``ScalarSum(f, k, q)``; created
    by :func:`sum`. The summand and the indices are in the attributes
    ``summand`` and ``bound``."""

    is_commutative = True

    def __new__(cls, summand, *indices):
        return _scalar_sum(sp.sympify(summand), _flatten(indices))

    @classmethod
    def _raw(cls, summand, bound):
        return sp.Expr.__new__(cls, summand, sp.Tuple(*bound))

    @property
    def summand(self):
        return self.args[0]

    @property
    def bound(self):
        return tuple(self.args[1])

    @property
    def free_symbols(self):
        return self.summand.free_symbols - set(self.bound)

    def _eval_conjugate(self):
        return ScalarSum(sp.conjugate(self.summand), *self.bound)

    def _eval_subs(self, old, new):
        bound = list(self.bound)
        if old in bound:
            return self
        summand = self.summand
        clash = [b for b in bound if b in new.free_symbols]
        if clash:
            used = {s.name for s in summand.atoms(sp.Symbol) | new.atoms(sp.Symbol)}
            ren = {b: _fresh(b, used) for b in clash}
            summand = summand.xreplace(ren)
            bound = [ren.get(b, b) for b in bound]
        return ScalarSum(summand.subs(old, new), *bound)

    def _sympystr(self, printer):
        return "sum(%s, [%s])" % (printer._print(self.summand),
                                  ", ".join(printer._print(b) for b in self.bound))

    def _latex(self, printer):
        body = printer._print(self.summand)
        if self.summand.is_Add:
            body = r"\left(" + body + r"\right)"
        return r"\sum_{%s} %s" % (",".join(printer._print(b) for b in self.bound), body)


def _expand_kd(e, bound):
    """Expand the summand if it contains Kronecker deltas of summation indices."""
    bs = set(bound)
    if any(d.free_symbols & bs for d in e.atoms(sp.KroneckerDelta)):
        return sp.expand(e)
    return e


def _kd_eliminate(term, bound):
    """A summation index i and its value v fixed by a factor delta(i, v)."""
    found = None
    for f in sp.Mul.make_args(term):
        if f.is_Pow and f.exp.is_Integer and f.exp > 0:
            f = f.base
        if not isinstance(f, sp.KroneckerDelta):
            continue
        a, b = f.args
        for i, v in ((a, b), (b, a)):
            if i in bound and i not in v.free_symbols:
                if found is None or _index_key(i) > _index_key(found[0]):
                    found = (i, v)
    return found


def _scalar_sum(summand, bound):
    bound = list(dict.fromkeys(bound))
    for b in bound:
        if not isinstance(b, sp.Symbol):
            raise TypeError(f"the summation index {b!r} must be a symbol")
    if summand == 0:
        return S.Zero
    if not bound:
        return summand
    summand = _expand_kd(summand, bound)
    if summand.is_Add:
        return sp.Add(*[_scalar_sum(t, bound) for t in summand.args])
    fixed = _kd_eliminate(summand, bound)
    if fixed is not None:
        i, v = fixed
        return _scalar_sum(summand.subs(i, v), [b for b in bound if b != i])
    bs = set(bound)
    inside, pref = [], S.One
    for f in sp.Mul.make_args(summand):
        if f.free_symbols & bs:
            inside.append(f)
        else:
            pref = pref * f
    # Sums in the summand are merged with this one.
    for n, f in enumerate(inside):
        if isinstance(f, ScalarSum):
            others = inside[:n] + inside[n + 1:]
            used = {s.name for g in inside for s in g.atoms(sp.Symbol)} | {b.name for b in bound}
            ren = {b: _fresh(b, used) for b in f.bound
                   if b in bs or any(b in g.atoms(sp.Symbol) for g in others)}
            return pref * _scalar_sum(sp.Mul(*others) * f.summand.xreplace(ren),
                                      bound + [ren.get(b, b) for b in f.bound])
    # Connected components of factors and indices: the sum of a product of
    # factors with separate indices is the product of the sums.
    comps = []
    for f in inside:
        idx = f.free_symbols & bs
        merged = [c for c in comps if c[1] & idx]
        for c in merged:
            comps.remove(c)
        comps.append(([g for c in merged for g in c[0]] + [f],
                      set().union(idx, *[c[1] for c in merged])))
    present = set().union(*[c[1] for c in comps]) if comps else set()
    for b in bound:
        if b not in present:
            if isinstance(b, LatticeIndex):
                pref = pref * b.size
            elif isinstance(b, SpinComponentIndex):
                pref = pref * 3  # the components x, y, z
            else:
                pref = pref * ScalarSum._raw(S.One, (_like(b, _root(b.name)),))
    for factors, idx in comps:
        body = sp.Mul(*factors)
        taken = {s.name for s in body.atoms(sp.Symbol) if s not in idx}
        fams = _targets(idx, taken)
        best = min((body.xreplace(m) for m in _assignments(fams)), key=sp.default_sort_key)
        pref = pref * ScalarSum._raw(best, [t for _, ts in fams for t in ts])
    return pref


# --- sums of operator expressions ------------------------------------------------------

def _marker(bound):
    return Op(_SUM, 0, sorted(bound, key=_index_key))


def _split(s):
    """Summation indices and operators of a string."""
    if s and s[0].sp.kind == SUM:
        return list(s[0].idx), s[1:]
    return [], s


def _opsymbols(ops):
    syms = set()
    for o in ops:
        for i in o.idx:
            if i is not None and not isinstance(i, int):
                syms |= i.free_symbols
    return syms


def _rename(ops, mapping, method="xreplace"):
    return tuple(Op(o.sp, o.t, tuple(i if i is None or isinstance(i, int)
                                     else getattr(i, method)(mapping) for i in o.idx))
                 for o in ops)


def _canonical(bound, ops, coeff):
    """Standard names of the summation indices of a term. Returns the new
    indices, the operator string and the coefficient."""
    bs = set(bound)
    taken = {s.name for s in (coeff.atoms(sp.Symbol) | _opsymbols(ops)) if s not in bs}
    fams = _targets(bound, taken)
    best = None
    for m in _assignments(fams):
        no = _normal_order(_rename(ops, m))
        if len(no) != 1:
            continue
        (s, sign), = no.items()
        key = tuple(o.key for o in s)
        c = sign * coeff.xreplace(m)
        if best is None or key < best[0]:
            best = (key, s, [c])
        elif key == best[0]:
            best[2].append(c)
    if best is None:
        return bound, ops, coeff
    return [t for _, ts in fams for t in ts], best[1], sp.Add(*best[2]) / len(best[2])


def _add_sum_term(res, bound, ops, coeff):
    """Add sum_{bound} coeff * ops to the dict res; ops is a canonically
    ordered string without a marker."""
    if coeff == 0:
        return
    if not bound:
        _accumulate(res, ops, coeff)
        return
    coeff = _expand_kd(coeff, bound)
    if coeff.is_Add:
        for t in coeff.args:
            _add_sum_term(res, bound, ops, t)
        return
    fixed = _kd_eliminate(coeff, bound)
    if fixed is not None:
        i, v = fixed
        rest = [b for b in bound if b != i]
        c2 = coeff.subs(i, v)
        for s, d in _normal_order(_rename(ops, {i: v}, "subs")).items():
            _add_sum_term(res, rest, s, c2 * d)
        return
    opsyms = _opsymbols(ops)
    inop = [b for b in bound if b in opsyms]
    if len(inop) < len(bound):
        coeff = _scalar_sum(coeff, [b for b in bound if b not in opsyms])
        if coeff == 0:
            return
        if coeff.is_Add or (inop and _kd_eliminate(coeff, inop) is not None):
            _add_sum_term(res, inop, ops, coeff)
            return
    if not inop:
        _accumulate(res, ops, coeff)
        return
    names, s, c = _canonical(inop, ops, coeff)
    if c != 0:
        _accumulate(res, (_marker(names),) + s, c)


def _symbols(ops, c):
    return _opsymbols(ops) | c.atoms(sp.Symbol)


def _separate(s1, c1, s2, c2, flag=None):
    """Summation indices, operators and coefficients of two terms, with the
    summation indices renamed so that those of one term do not occur in the
    other."""
    b1, o1 = _split(s1)
    b2, o2 = _split(s2)
    sym1 = _symbols(o1, c1) | set(b1)
    sym2 = _symbols(o2, c2) | set(b2)
    used = {x.name for x in sym1 | sym2}
    m2 = {b: _fresh(b, used) for b in b2 if b in sym1}
    free2 = sym2 - set(b2)
    m1 = {b: _fresh(b, used) for b in b1 if b in free2}
    if m1:
        o1, c1, b1 = _rename(o1, m1), c1.xreplace(m1), [m1.get(b, b) for b in b1]
    if m2:
        o2, c2, b2 = _rename(o2, m2), c2.xreplace(m2), [m2.get(b, b) for b in b2]
    if flag is not None:
        flag.append(bool(m1 or m2))
    return b1, o1, c1, b2, o2, c2


def _mul_terms(res, s1, c1, s2, c2):
    """Product of two terms, at least one of which is a sum."""
    renamed = []
    b1, o1, c1, b2, o2, c2 = _separate(s1, c1, s2, c2, renamed)
    c12 = c1 * c2
    prod = _normal_order(o1 + o2) if renamed[0] else _product(o1, o2)
    for s, d in prod.items():
        _add_sum_term(res, b1 + b2, s, c12 * d)


def _conj_term(res, s, c):
    bound, ops = _split(s)
    cc = sp.conjugate(c)
    for s2, d in _normal_order(tuple(o.dagger() for o in reversed(ops))).items():
        _add_sum_term(res, bound, s2, cc * d)


def _subs_term(res, s, c, args, kwargs):
    bound, ops = _split(s)
    if len(args) == 2:
        pairs = [(sp.sympify(args[0]), sp.sympify(args[1]))]
    else:
        rules = args[0]
        pairs = [(sp.sympify(a), sp.sympify(b))
                 for a, b in (rules.items() if isinstance(rules, dict) else rules)]
    pairs = [(a, b) for a, b in pairs if a not in bound]
    new = set().union(*[b.free_symbols for _, b in pairs]) if pairs else set()
    clash = [b for b in bound if b in new]
    if clash:
        used = {x.name for x in _symbols(ops, c) | new} | {b.name for b in bound}
        ren = {b: _fresh(b, used) for b in clash}
        ops, c, bound = _rename(ops, ren), c.xreplace(ren), [ren.get(b, b) for b in bound]
    c2 = c.subs(pairs, **kwargs)
    ops2 = tuple(Op(o.sp, o.t, tuple(i if i is None or isinstance(i, int)
                                     else i.subs(pairs, **kwargs) for i in o.idx)) for o in ops)
    for s2, d in _normal_order(ops2).items():
        _add_sum_term(res, bound, s2, c2 * d)


def sum(x, *indices, **kwargs):
    """Sum over symbolic indices: ``sum(expr, k, sigma)`` or
    ``sum(expr, [k, sigma])`` for an operator expression or a scalar.

    For any other first argument this is the built-in ``sum`` of Python, so
    that ``sum(list_of_expressions)`` keeps working after
    ``from pysneg import *``.

    >>> c = snegfermionoperators("c")
    >>> k, sigma = snegfreeindexes("k sigma")
    >>> N = sum(c(CR, k, sigma) * c(AN, k, sigma), k, sigma)
    >>> N
    sum(c(CR, k, sigma)*c(AN, k, sigma), [k, sigma])
    >>> komutator(N, c(CR, 1, UP))
    c(CR, 1, UP)
    >>> sum([1, 2, 3])
    6
    """
    if not isinstance(x, Expr) and (kwargs or iterable(x)):
        # lists, generators, matrices, ...: sum of the elements
        return builtins.sum(x, *indices, **kwargs)
    idx = _flatten(indices)
    if not idx or not all(isinstance(i, sp.Symbol) for i in idx):
        raise TypeError("sum(expr, k, ...): the summation indices must be symbols")
    if not isinstance(x, Expr):
        return ScalarSum(x, *idx)
    res = {}
    for s, c in x.terms.items():
        bound, ops = _split(s)
        if set(bound) & set(idx):
            raise ValueError(f"the expression is already summed over {set(bound) & set(idx)}")
        _add_sum_term(res, bound + idx, ops, c)
    return Expr._raw(res)


# --- simplification ----------------------------------------------------------------------

def _latticelike(s):
    return isinstance(s, (LatticeIndex, LatticeVector))


def _types(e):
    return ({s.indextype for s in e.free_symbols if isinstance(s, LatticeIndex)}
            | ({"Lattice"} if any(isinstance(s, LatticeVector) for s in e.free_symbols) else set()))


def _unit(d, m):
    """Coefficient c = +-1 of the symbol m in d if d - c m is free of m."""
    c = d.coeff(m, 1)
    if c in (1, -1) and m not in sp.expand(d - c * m).free_symbols:
        return c
    return None


def _index_delta(d):
    """Kronecker delta for a linear combination d = 0 of lattice or
    momentum labels, solved for the first label with a unit coefficient."""
    d = sp.expand(d)
    for v in sorted((s for s in d.free_symbols if isinstance(s, LatticeIndex)),
                    key=lambda s: s.name):
        c = _unit(d, v)
        if c is not None:
            return sp.KroneckerDelta(v, sp.expand(v - d / c))
    return sp.KroneckerDelta(d, 0)


def _kd_reduce(term):
    """delta(k, k + q) -> delta(q, 0) for lattice or momentum labels."""
    def reduce(kd):
        a, b = kd.args
        common = {s for s in a.free_symbols & b.free_symbols if isinstance(s, LatticeIndex)}
        d = sp.expand(a - b)
        if any(s not in d.free_symbols for s in common):
            return _index_delta(d)
        return kd
    return term.replace(lambda u: isinstance(u, sp.KroneckerDelta), reduce)


def _kd_solve(term, bound):
    """Solve a Kronecker delta of a linear combination of lattice or
    momentum labels for a summation index with the coefficient +-1."""
    for f in sp.Mul.make_args(term):
        if f.is_Pow and f.exp.is_Integer and f.exp > 0:
            f = f.base
        if not isinstance(f, sp.KroneckerDelta):
            continue
        d = sp.expand(f.args[0] - f.args[1])
        for m in sorted(bound, key=_index_key, reverse=True):
            if isinstance(m, LatticeIndex) and _types(d) == {m.indextype}:
                c = _unit(d, m)
                if c is not None:
                    return m, sp.expand(m - d / c)
    return None


def _phase_sum(term, ops, x):
    """Lattice sum over the index x of a term in which x occurs only in
    phase factors: Sum_x exp(i x A) = Ns delta(A, 0)."""
    if x in _opsymbols(ops):
        return None
    total, rest = S.Zero, S.One
    for f in sp.Mul.make_args(term):
        if x not in f.free_symbols:
            rest = rest * f
        elif isinstance(f, sp.exp):
            total += f.args[0]
        elif f.is_Pow and isinstance(f.base, sp.exp) and f.exp.is_Integer:
            total += f.exp * f.base.args[0]
        else:
            return None
    p = sp.expand(total / sp.I)
    a = p.coeff(x, 1)
    if x in a.free_symbols or x in sp.expand(p - a * x).free_symbols:
        return None
    if a.free_symbols:
        if not a.is_polynomial() or not all(c.is_Integer for c in sp.Poly(a).coeffs()):
            return None
    elif not a.is_Integer:
        return None
    return x.size * _index_delta(a) * rest * sp.exp(sp.I * sp.expand(p - a * x))


def _lattice_reduce(res, bound, ops, coeff):
    if coeff == 0:
        return
    if coeff.has(sp.KroneckerDelta) or any(
            isinstance(b, LatticeIndex) for b in bound) and coeff.has(sp.exp):
        coeff = sp.expand(coeff)
    for t in sp.Add.make_args(coeff):
        t = _kd_reduce(t)
        solved = _kd_solve(t, bound)
        if solved is not None:
            m, v = solved
            rest = [b for b in bound if b != m]
            c2 = t.subs(m, v)
            for s, d in _normal_order(_rename(ops, {m: v}, "subs")).items():
                _lattice_reduce(res, rest, s, c2 * d)
            continue
        for x in sorted(bound, key=_index_key, reverse=True):
            if isinstance(x, LatticeIndex) and x in t.free_symbols:
                r = _phase_sum(t, ops, x)
                if r is not None:
                    _lattice_reduce(res, [b for b in bound if b != x], ops, r)
                    break
        else:
            _add_sum_term(res, bound, ops, t)


def _scalar_simplify(c):
    c = sp.sympify(c)
    if not c.has(ScalarSum):
        return _kd_reduce(c) if c.has(sp.KroneckerDelta) else c

    def reduce(u):
        res = {}
        _lattice_reduce(res, list(u.bound), (), _scalar_simplify(u.summand))
        return res.get((), S.Zero)
    return c.replace(lambda u: isinstance(u, ScalarSum), reduce)


def sumSimplifyKD(x):
    """Simplify sums with Kronecker deltas and lattice sums.

    Kronecker deltas of linear combinations of lattice or momentum indices
    are solved for a summation index (momentum conservation), delta(k, k +
    q) is reduced to delta(q, 0), and the lattice sums :math:`\\sum_R e^{i K
    R} = N_s \\delta_{K,0}` and :math:`\\sum_k e^{i k X} = N_s \\delta_{X,0}`
    are performed. (Deltas of a bare summation index are summed when a sum
    is formed.)
    """
    if isinstance(x, (list, tuple)):
        return type(x)(sumSimplifyKD(i) for i in x)
    if isinstance(x, sp.MatrixBase):
        return x.applyfunc(sumSimplifyKD)
    if not isinstance(x, Expr):
        return _scalar_simplify(x)
    res = {}
    for s, c in x.terms.items():
        bound, ops = _split(s)
        _lattice_reduce(res, bound, ops, _scalar_simplify(c))
    return Expr._raw(res)


def sumShift(x, k, new):
    """Shift the summation variable k in all sums over k, ``k -> new`` with
    ``new`` of the form :math:`\\pm k + q`. This is exact for lattice and
    momentum indices. Sums with operators referred to the Fermi sea
    (``ordering=SEA``) are not shifted."""
    if not isinstance(k, LatticeIndex):
        raise TypeError(f"{k!r} is not a declared lattice or momentum index")
    new = sp.expand(sp.sympify(new))
    c = _unit(new, k)
    if c is None or not _types(new - c * k) <= {k.indextype}:
        raise ValueError(f"the substitution {k} -> {new} is not a shift of the form +-{k} + const")
    if isinstance(x, (list, tuple)):
        return type(x)(sumShift(i, k, new) for i in x)

    def scalar(e):
        return e.replace(lambda u: isinstance(u, ScalarSum) and k in u.bound,
                         lambda u: ScalarSum(sp.expand(u.summand.subs(k, new)), *u.bound))
    if not isinstance(x, Expr):
        return scalar(sp.sympify(x))
    res = {}
    for s, c0 in x.terms.items():
        bound, ops = _split(s)
        c0 = scalar(c0)
        if k not in bound or any(o.sp.ordering != "EMPTY" for o in ops):
            _accumulate(res, s, c0)
            continue
        for s2, d in _normal_order(_rename(ops, {k: new}, "subs")).items():
            _add_sum_term(res, bound, s2, sp.expand(c0.subs(k, new)) * d)
    return Expr._raw(res)


def sumExpand(x):
    """Expand the summands. (Sums are always distributed over the terms of
    an operator expression; this expands the coefficients.)"""
    return x.expand() if isinstance(x, Expr) else sp.expand(x)


def sumCollect(x):
    """Combine sums that differ only in the names of their summation
    indices, e.g. :math:`\\sum_k n_k - \\sum_q n_q = 0`. (Sums over the same
    indices are always collected.)"""
    if isinstance(x, (list, tuple)):
        return type(x)(sumCollect(i) for i in x)
    if not isinstance(x, Expr) or not x._summed():
        return x
    res, groups = {}, {}
    for s, c in x.terms.items():
        bound, ops = _split(s)
        if not bound:
            _accumulate(res, s, c)
            continue
        # The indices are renamed to placeholders that depend only on the
        # kind of the index; the canonical form is then free of the names.
        ren, kinds = {}, {}
        for b in bound:
            kind = _family(b)[1:]
            kinds.setdefault(kind, []).append(b)
            ren[b] = _like(b, f"_{len(kinds[kind])}")
        tmp = {}
        for s2, d in _normal_order(_rename(ops, ren)).items():
            _add_sum_term(tmp, list(ren.values()), s2, c.xreplace(ren) * d)
        if len(tmp) != 1:
            _accumulate(res, s, c)
            continue
        (key, coeff), = tmp.items()
        if key in groups:
            groups[key][1] += coeff
        else:
            groups[key] = [kinds, coeff]
    for key, (kinds, coeff) in groups.items():
        holders, ops = _split(key)
        if not holders:
            _accumulate(res, key, coeff)
            continue
        back, taken = {}, {}
        for h in holders:
            kind = _family(h)[1:]
            back[h] = kinds[kind][taken.get(kind, 0)]
            taken[kind] = taken.get(kind, 0) + 1
        for s2, d in _normal_order(_rename(ops, back)).items():
            _add_sum_term(res, list(back.values()), s2, coeff.xreplace(back) * d)
    return Expr._raw(res)


def _shift_canonical(res, bound, ops, coeff, depth=0):
    """Shift the summed lattice and momentum indices of one term so that the
    first operator index that depends on each of them is the bare index."""
    if depth < 12 and all(o.sp.ordering == "EMPTY" for o in ops):
        seen = set()
        bs = set(bound)

        def masked(o):
            # position of the operator in an order that does not depend on
            # the summation indices
            return (o.sp._id, o.t, tuple(
                (2, 0) if not (i is None or isinstance(i, int)) and i.free_symbols & bs
                else _index_key(i) for i in o.idx))
        for o in sorted(ops, key=masked):
            for i in o.idx:
                if i is None or isinstance(i, (int, Op)):
                    continue  # the operators inside a normal-ordered product are not examined
                for b in bound:
                    if b in seen or not isinstance(b, LatticeIndex) or b not in i.free_symbols:
                        continue
                    seen.add(b)
                    e = sp.expand(i)
                    u = _unit(e, b)
                    if u is None or e == b or not _types(e - u * b) <= {b.indextype}:
                        continue
                    new = sp.expand(u * (b - (e - u * b)))      # u*new + rest = b
                    c2 = sp.expand(coeff.subs(b, new))
                    sub = {}
                    for s2, d in _normal_order(_rename(ops, {b: new}, "subs")).items():
                        _add_sum_term(sub, bound, s2, c2 * d)
                    for s3, c3 in sub.items():
                        b3, o3 = _split(s3)
                        _shift_canonical(res, b3, o3, c3, depth + 1)
                    return
    _add_sum_term(res, bound, ops, coeff)


def sumMomentumCanonical(x):
    """Shift the summed lattice and momentum indices so that the first
    operator index that depends on each of them is the bare index, e.g.
    :math:`\\sum_k c^\\dagger_{k+q} c_k \\to \\sum_k c^\\dagger_k c_{k-q}`.
    Equivalent sums are thereby combined. Sums with operators referred to
    the Fermi sea (``ordering=SEA``) are not shifted."""
    if isinstance(x, (list, tuple)):
        return type(x)(sumMomentumCanonical(i) for i in x)
    if not isinstance(x, Expr):
        return x
    res = {}
    for s, c in x.terms.items():
        bound, ops = _split(s)
        if bound:
            _shift_canonical(res, bound, ops, c)
        else:
            _accumulate(res, s, c)
    return Expr._raw(res)


def sumSimplify(x):
    """Sum Kronecker deltas and lattice sums, bring summed lattice and
    momentum indices to the canonical form of :func:`sumMomentumCanonical`,
    then simplify the summands.

    >>> c = snegfermionoperators("c")
    >>> k, q = snegfreeindexes("k q")
    >>> D = sum(number(c(k)), k) - sum(number(c(q)), q)
    >>> D == 0, sumSimplify(D)
    (False, 0)
    """
    x = sumCollect(sumMomentumCanonical(sumSimplifyKD(x)))
    return x.simplify() if isinstance(x, Expr) else sp.simplify(x)


sumFullSimplify = sumSimplify

# Sums are collected by their Kronecker deltas when they are formed.
sumCollectSimplifyKD = sumSimplifyKD


# --- further tools ---------------------------------------------------------------------

def sumThread(x, *indices):
    """Sum each element of a list (or of a nested list, or of a matrix of
    scalars) over the indices: ``sumThread([A, B], k)`` is ``[sum(A, k),
    sum(B, k)]``."""
    if isinstance(x, sp.MatrixBase):
        return x.applyfunc(lambda e: sum(e, *indices))
    if isinstance(x, (list, tuple)):
        return type(x)(sumThread(e, *indices) for e in x)
    return sum(x, *indices)


def sum2list(x):
    """List of the terms of an expression: one element for each operator
    string of an operator expression (the scalar part is one element), the
    addends of a scalar. The sum of the elements is the expression."""
    if isinstance(x, Expr):
        if not x.terms:
            return [x]
        return [Expr._raw({s: c}) for s, c in x.items()]
    return list(sp.Add.make_args(sp.sympify(x)))


def _map_sums(x, term, scalar):
    """Apply ``term(res, bound, ops, coeff)`` to the terms of an operator
    expression and ``scalar`` to the coefficients and to scalars."""
    if isinstance(x, (list, tuple)):
        return type(x)(_map_sums(i, term, scalar) for i in x)
    if not isinstance(x, Expr):
        return scalar(sp.sympify(x))
    res = {}
    for s, c in x.terms.items():
        bound, ops = _split(s)
        term(res, bound, ops, scalar(c))
    return Expr._raw(res)


def _map_scalar_sums(c, f):
    """Replace every scalar sum u in c by ``f(summand, bound)``."""
    if not c.has(ScalarSum):
        return c
    return c.replace(lambda u: isinstance(u, ScalarSum),
                     lambda u: f(u.summand, list(u.bound)))


def FactorSeparableSumCustom(x):
    """Write sums of products of factors with separate summation indices as
    products of sums, :math:`\\sum_{kq} f(k) g(q) = \\sum_k f(k) \\sum_q
    g(q)`. Sums formed with :func:`sum` have this form already; the function
    brings sums that were built in another way (``ScalarSum._raw``) to it."""
    return _map_sums(x, _add_sum_term, lambda c: _map_scalar_sums(c, _scalar_sum))


def _index_name(ndx):
    name = getattr(ndx, "name", ndx)
    if not isinstance(name, str) or not name or name[-1].isdigit():
        raise TypeError("the name of the indices must be a string or a symbol "
                        "whose name does not end with a digit")
    return name


def _abstract(bound, name, taken):
    """Rename the indices to name1, name2, ..., skipping the names in ``taken``."""
    taken = set(taken)
    ren, n = {}, 0
    for b in bound:
        n += 1
        while f"{name}{n}" in taken:
            n += 1
        ren[b] = _like(b, f"{name}{n}")
    return ren


def sumAbstractIndex(x, ndx):
    """Rename the summation indices of all sums to the standard names
    ``ndx, ndx1, ndx2, ...`` (``ndx`` is a string or a symbol). Sums that
    differ only in the names of their summation indices then become equal,
    e.g. ``sumAbstractIndex(sum(number(c(k)), k) - sum(number(c(q)), q),
    "i")`` is 0. Indices of different kinds (plain symbols with different
    assumptions, lattice indices, momentum indices, spin components) keep
    their kind and get different names."""
    name = _index_name(ndx)

    def scalar_sum(summand, bound):
        ren = _abstract(bound, name, {s.name for s in summand.atoms(sp.Symbol)})
        return _scalar_sum(summand.xreplace(ren), [ren[b] for b in bound])

    def term(res, bound, ops, coeff):
        ren = _abstract(bound, name, {s.name for s in _symbols(ops, coeff)})
        for s, d in _normal_order(_rename(ops, ren)).items():
            _add_sum_term(res, [ren[b] for b in bound], s, coeff.xreplace(ren) * d)
    return _map_sums(x, term, lambda c: _map_scalar_sums(c, scalar_sum))


def sumNameIndex(x, ndx, names):
    """Rename the summation indices ``ndx, ndx1, ndx2, ...`` (as produced by
    :func:`sumAbstractIndex`) to the given names, a list of strings or
    symbols. A string gives an index of the same kind as the one it
    replaces. The new indices are subject to the standard renaming of
    summation indices: the names ``k1, k2`` become ``k, k1``."""
    name = _index_name(ndx)
    names = list(names)
    old = [name] + [f"{name}{i}" for i in range(1, len(names))]

    def mapping(bound, used):
        ren = {}
        for b in bound:
            if b.name in old:
                new = names[old.index(b.name)]
                new = _like(b, new) if isinstance(new, str) else sp.sympify(new)
                if not isinstance(new, sp.Symbol):
                    raise TypeError(f"the summation index {new!r} must be a symbol")
                ren[b] = new
        clash = {n.name for n in ren.values()} & ({s.name for s in used} - {b.name for b in ren})
        if clash:
            raise ValueError(f"the names {sorted(clash)} occur in the summand")
        return ren

    def scalar_sum(summand, bound):
        ren = mapping(bound, summand.atoms(sp.Symbol))
        return _scalar_sum(summand.xreplace(ren), [ren.get(b, b) for b in bound])

    def term(res, bound, ops, coeff):
        ren = mapping(bound, _symbols(ops, coeff) | set(bound))
        for s, d in _normal_order(_rename(ops, ren)).items():
            _add_sum_term(res, [ren.get(b, b) for b in bound], s, coeff.xreplace(ren) * d)
    return _map_sums(x, term, lambda c: _map_scalar_sums(c, scalar_sum))
