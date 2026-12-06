# SPDX-License-Identifier: GPL-2.0-or-later
"""Expectation values in the reference state and Wick's theorem.

The reference state ``|0>`` of each operator family is fixed by its ``ordering``:
the empty band (``EMPTY``, and also ``NONE``) or the filled Fermi sea
(``SEA``). Bosonic families are always referred to their vacuum. Both states are Gaussian, so the
expectation value of an operator string is the sum over all complete pairings
of products of two-operator expectation values (Wick's theorem).

The operator form of the theorem is given by :func:`wick`, which writes a
product as a sum of normal-ordered products multiplied by contractions. A
normal-ordered product :math:`{:}A_1 \\cdots A_m{:}` is represented by
``dd(A1, ..., Am)``. It is stored as a single inert factor of an operator
string: inside the double dots the operators commute or anticommute without
contraction terms, so that they are kept in the canonical order, and the
product is not reordered with the operators around it.
"""

from __future__ import annotations

import functools

import sympy as sp
from sympy import S

from .core import (DD, FERMION, GRASSMANN, SEA, SUM, Expr, Op, Species, _accumulate,
                   _annihilates_reference, _insert, _pair_delta, _product, as_expr,
                   zeroonvac)

__all__ = [
    "vev", "vevwick", "contraction", "normalorder", "normalorderwick",
    "wick", "dd", "ddreplace", "ddexpand",
    "scalarproductop", "braketop", "expvop", "normop", "SimplifyKD", "FullSimplifyKD",
]

_DD = Species("dd", DD)


def _contraction(a: Op, b: Op):
    """Two-operator expectation value <0| a b |0> (a scalar)."""
    if a.sp != b.sp or a.t == b.t:
        return S.Zero
    d = _pair_delta(a, b)
    if d == 0:
        return S.Zero
    if a.sp.ordering != SEA:
        # <0| c c^dag |0> = delta, <0| c^dag c |0> = 0
        return d if a.t == 1 else S.Zero
    # Fermi sea: level k is empty for k > 0 and occupied for k < 0.
    if not a.idx:
        raise ValueError(
            f"operators of {a.sp.name} need a level index k for ordering=SEA")
    # The delta sets the two level indices equal; use a numerical one if
    # there is one, so that the step function is evaluated.
    k = a.idx[0]
    if not isinstance(k, int) and not k.is_number:
        kb = b.idx[0]
        if isinstance(kb, int) or kb.is_number:
            k = kb
    occ = sp.Heaviside(k) if a.t == 1 else sp.Heaviside(-k)
    return d * occ


@functools.lru_cache(maxsize=1 << 16)
def _wick(ops):
    """Sum over all complete pairings of the string ops."""
    n = len(ops)
    if n == 0:
        return S.One
    if n % 2:
        return S.Zero
    first, rest = ops[0], ops[1:]
    total = S.Zero
    sign = 1
    for j, other in enumerate(rest):
        c = _contraction(first, other)
        if c != 0:
            total += sign * c * _wick(rest[:j] + rest[j + 1:])
        # Moving a fermionic operator past another fermionic operator
        # changes the sign of the pairing.
        if first.sp.kind == FERMION and other.sp.kind == FERMION:
            sign = -sign
    return total


def _check_canonical(s):
    for o in s:
        if not o.std:
            raise ValueError("expectation values in the reference state are defined for "
                             f"fermion and boson operators; got {o!r}")


def _has_dd(s):
    return any(o.sp.kind == DD for o in s)


def _dd_value(s, value):
    """Expectation value of a string with normal-ordered products."""
    if len(s) == 1:
        return S.Zero  # <:X:> = 0
    e = ddexpand(Expr._raw({s: S.One}))
    return sp.Add(*[c * value(t) for t, c in e.terms.items()])


def _vev_string(s):
    if not s:
        return S.One
    if _has_dd(s):
        return _dd_value(s, _vev_string)
    _check_canonical(s)
    if all(o.auto and o.role is not None for o in s):
        # A non-empty canonically ordered string either annihilates the
        # reference state on the right or its conjugate does on the left.
        return S.Zero
    if _annihilates_reference(s):
        return S.Zero
    return _wick(s)


def _wick_string(s):
    if _has_dd(s):
        return _dd_value(s, _wick_string)
    _check_canonical(s)
    return _wick(s)


def _summed_term(s, c, value):
    """Expectation value of a term that can be a symbolic sum."""
    from .sums import ScalarSum, _split
    bound, ops = _split(s)
    return ScalarSum(c * value(ops), *bound) if bound else c * value(ops)


def _has_grassmann(x):
    return any(o.sp.kind == GRASSMANN for s in x.terms for o in s)


def _gsplit(s):
    """Split a canonically ordered string into the prefix (the marker of a
    symbolic sum and the Grassmann numbers) and the operators."""
    n = 0
    while n < len(s) and s[n].sp.kind in (SUM, GRASSMANN):
        n += 1
    return s[:n], s[n:]


def _grassmann_value(x, value):
    """Expectation value of an expression with Grassmann numbers, which are
    factors of the result (an operator expression without operators)."""
    res = {}
    for s, c in x.terms.items():
        pre, ops = _gsplit(s)
        _accumulate(res, pre, c * value(ops))
    from .grassmann import _collect
    return _collect(res)


def vev(x):
    """Expectation value ``<0| x |0>`` in the reference state, as a SymPy scalar.

    Grassmann numbers are factors of the expectation value; if x contains
    them, the result is an operator expression (a polynomial in the
    Grassmann numbers).

    >>> c = snegfermionoperators("c")
    >>> vev(c(AN, 1, UP) * c(CR, 1, UP)), vev(number(c(1)))
    (1, 0)
    >>> cs = fermion("c", ordering=SEA)
    >>> k = snegfreeindexes("k")
    >>> vev(number(cs(k), UP))
    Heaviside(-k)
    """
    if isinstance(x, (list, tuple)):
        return type(x)(vev(i) for i in x)
    x = as_expr(x)
    if _has_grassmann(x):
        return _grassmann_value(x, _vev_string)
    if x._summed():
        return sp.Add(*[_summed_term(s, c, _vev_string) for s, c in x.terms.items()])
    return sp.Add(*[c * _vev_string(s) for s, c in x.terms.items()])


def vevwick(x):
    """Expectation value ``<0| x |0>`` evaluated with Wick's theorem.

    Equal to :func:`vev`; every string is expanded into complete pairings
    without using the canonical order as a shortcut.

    >>> c = snegfermionoperators("c")
    >>> vevwick(c(AN, 1, UP) * c(AN, 2, DO) * c(CR, 2, DO) * c(CR, 1, UP))
    1
    """
    if isinstance(x, (list, tuple)):
        return type(x)(vevwick(i) for i in x)
    x = as_expr(x)
    if _has_grassmann(x):
        return _grassmann_value(x, _wick_string)
    if x._summed():
        return sp.Add(*[_summed_term(s, c, _wick_string) for s, c in x.terms.items()])
    return sp.Add(*[c * _wick_string(s) for s, c in x.terms.items()])


def contraction(a, b):
    """Contraction of two single operators, ``<0| a b |0>``.

    >>> c = snegfermionoperators("c")
    >>> contraction(c(AN, 1, UP), c(CR, 1, UP)), contraction(c(CR, 1, UP), c(AN, 1, UP))
    (1, 0)
    """
    from .core import _single_op
    return _contraction(_single_op(a), _single_op(b))


def normalorder(x):
    """``x - <0| x |0>``.

    >>> c = snegfermionoperators("c")
    >>> normalorder(c(AN, 1, UP) * c(CR, 1, UP))
    -c(CR, 1, UP)*c(AN, 1, UP)
    """
    x = as_expr(x)
    return x - vev(x)


def normalorderwick(x):
    """``x - <0| x |0>``, with the expectation value evaluated by :func:`vevwick`."""
    x = as_expr(x)
    return x - vevwick(x)


# --- Wick's theorem for operators ------------------------------------------------

@functools.lru_cache(maxsize=1 << 16)
def _pairings(ops, sgn):
    """Sum over all sets of contracted pairs of the string ops:
    {uncontracted operators, in their original order: coefficient}. Each
    contraction is multiplied by sgn (1 for Wick's theorem, -1 for its
    inverse) and by the sign of the permutation of the fermion operators
    that brings the pair together."""
    if not ops:
        return {(): S.One}
    first, rest = ops[0], ops[1:]
    res = {}
    for r, c in _pairings(rest, sgn).items():
        _accumulate(res, (first,) + r, c)
    sign = sgn
    for j, other in enumerate(rest):
        con = _contraction(first, other)
        if con != 0:
            for r, c in _pairings(rest[:j] + rest[j + 1:], sgn).items():
                _accumulate(res, r, sign * con * c)
        if first.sp.kind == FERMION and other.sp.kind == FERMION:
            sign = -sign
    return res


def _dd_string(ops):
    """The normal-ordered product of a list of operators: {string: sign}."""
    return _insert((), Op(_DD, 0, tuple(ops))) if ops else {(): S.One}


def dd(*factors):
    """Normal-ordered product :math:`{:}A_1 A_2 \\cdots{:}` (double dots).

    ``dd(A1, A2, ...)`` is the normal-ordered product of the factors in the
    given sequence, relative to the reference state set by the ``ordering``
    of the operators (empty band or Fermi sea). It is a formal object:
    linear in each factor, with the expectation value 0, and inert in
    products. Inside the double dots, operators commute (bosons) or
    anticommute (fermions) without contraction terms; they are kept in the
    canonical order, e.g. ``dd(c(AN, 1), c(CR, 2)) == -dd(c(CR, 2), c(AN, 1))``.
    ``dd()`` is 1, and nested double dots are removed.

    A single argument that is a product is first brought to the canonical
    order as any other product, ``dd(a*b) == dd(a, b) + (terms from the
    reordering of a*b)``. Pass the operators as separate arguments to
    denote the normal-ordered product of a sequence of operators.

    Use :func:`wick` to write a product in terms of normal-ordered products,
    :func:`ddexpand` for the explicit operator, and :func:`ddreplace` to
    replace the normal-ordered products by a function of their contents.
    """
    # {(summation marker, Grassmann numbers, operators): coefficient}
    cur = {((), (), ()): S.One}
    for f in factors:
        nxt = {}
        for (m1, g1, s1), c1 in cur.items():
            for s2, c2 in as_expr(f).terms.items():
                m2 = ()
                if s2 and s2[0].sp.kind == SUM:
                    m2, s2 = s2[:1], s2[1:]
                if m1 and m2:
                    raise ValueError("dd: at most one factor can be a symbolic sum")
                g2, s2 = _gsplit(s2)
                if len(g2) % 2 and sum(o.parity for o in s1) % 2:
                    c2 = -c2  # Grassmann numbers moved to the left of the operators
                _accumulate(nxt, (m1 or m2, g1 + g2, s1 + s2), c1 * c2)
        cur = nxt
    res = {}
    for (m, g, s), c in cur.items():
        for pre, e in _product(m, g).items():
            for t, d in _insert(pre, Op(_DD, 0, s)).items():
                _accumulate(res, t, c * d * e)
    return Expr._raw(res)


def wick(x):
    """Wick's theorem: the operator products of x as sums of normal-ordered
    products :func:`dd` multiplied by contractions,

    .. math:: A_1 \\cdots A_m = {:}A_1 \\cdots A_m{:}
              + \\sum_{(ij)} \\pm \\langle A_i A_j \\rangle {:}\\cdots{:}
              + \\sum_{(ij)(kl)} \\pm \\langle A_i A_j \\rangle
                \\langle A_k A_l \\rangle {:}\\cdots{:} + \\cdots

    The sums run over all sets of pairs i < j, the normal-ordered products
    contain the remaining operators, and the sign is the parity of the
    permutation of the fermion operators. The normal order refers to the
    reference state set by ``ordering``. The theorem is applied to the
    products in their canonical order; sums are expanded term by term.

    Dropping the normal-ordered products gives :func:`vevwick`, and
    :func:`ddexpand` gives back the operator.

    >>> a = snegbosonoperators("a")
    >>> wick(a(AN) * a(CR))
    1 + dd(a(CR)*a(AN))
    """
    if isinstance(x, (list, tuple)):
        return type(x)(wick(i) for i in x)
    res = {}
    for s, c in as_expr(x).terms.items():
        marker, ops = _gsplit(s)
        if _has_dd(ops):
            if len(ops) != 1:
                raise ValueError("wick: the expression contains products with normal-ordered "
                                 "products; apply ddexpand first")
            _accumulate(res, s, c)
            continue
        _check_canonical(ops)
        for rest, coef in _pairings(ops, 1).items():
            for t, d in (_insert(marker, Op(_DD, 0, rest)) if rest else {marker: S.One}).items():
                _accumulate(res, t, c * coef * d)
    if any(len(s) == 1 and s[0].sp.kind == SUM for s in res):
        # fully contracted terms of a sum: sums of scalars
        from .sums import sum as symsum
        out = Expr(0)
        for s, c in res.items():
            if len(s) == 1 and s[0].sp.kind == SUM:
                out = out + symsum(c, *s[0].idx)
            else:
                out = out + Expr._raw({s: c})
        return out
    return Expr._raw(res)


def ddreplace(x, f):
    """Replace every normal-ordered product ``dd(X)`` in x by ``f(X)``,
    where X is the product of the operators inside the double dots (an
    operator expression) and f returns an operator expression or a scalar.

    ``ddreplace(x, lambda X: 0)`` drops the normal-ordered products.
    """
    if isinstance(x, (list, tuple)):
        return type(x)(ddreplace(i, f) for i in x)
    from .sums import sum as symsum
    out = Expr(0)
    for s, c in as_expr(x).terms.items():
        if not _has_dd(s):
            out = out + Expr._raw({s: c})
            continue
        marker, ops = (s[:1], s[1:]) if s[0].sp.kind == SUM else ((), s)
        term = Expr(1)
        for o in ops:
            if o.sp.kind == DD:
                term = term * as_expr(f(Expr._raw({tuple(o.idx): S.One})))
            else:
                term = term * Expr._raw({(o,): S.One})
        term = term * c
        out = out + (symsum(term, *marker[0].idx) if marker else term)
    return out


def _explicit(ops):
    res = Expr(0)
    for rest, coef in _pairings(ops, -1).items():
        res = res + Expr._from_string(rest, coef)
    return res


def ddexpand(x):
    """Write the normal-ordered products in x as explicit operators,

    .. math:: {:}A_1 \\cdots A_m{:} = A_1 \\cdots A_m
              - \\sum_{(ij)} \\pm \\langle A_i A_j \\rangle A_1 \\cdots A_m
                \\big|_{\\text{without } A_i, A_j} + \\cdots,

    the inverse of Wick's theorem: ``ddexpand(wick(x)) == x``. For two
    operators, :math:`{:}AB{:} = AB - \\langle AB \\rangle`.
    """
    return ddreplace(x, lambda X: _explicit(next(iter(X.terms))))


def scalarproductop(a, b):
    """``<0| a^dag b |0>`` for two states given as operators acting on ``|0>``."""
    return vevwick(as_expr(a).conj() * zeroonvac(b))


def braketop(a, op, b):
    """Matrix element ``<0| a^dag op b |0>`` (states in operator form)."""
    return vev(as_expr(a).conj() * as_expr(op) * as_expr(b))


def expvop(op, a):
    """Expectation value ``<0| a^dag op a |0>``."""
    return braketop(a, op, a)


def normop(a):
    """Norm ``sqrt(<a|a>)`` of the state ``a|0>``."""
    return sp.sqrt(scalarproductop(a, a))


def _equate_steps(term):
    """In a product with factors delta(k, q) or delta(k, -q) of two symbols,
    write the step functions with one of the two: theta(q) -> theta(k) or
    theta(-k), where k is the first of the two symbols in the standard
    order. Chains of deltas are followed."""
    factors = sp.Mul.make_args(term)
    if not any(isinstance(f, sp.Heaviside) for f in factors):
        return term
    rep = {}                # symbol -> +-(its representative)

    def resolve(e):
        while True:
            new = e.xreplace(rep)
            if new == e:
                return e
            e = new

    for f in factors:
        if not isinstance(f, sp.KroneckerDelta):
            continue
        i, j = (resolve(a) for a in f.args)
        pair = []
        for a in (i, j):
            sign, sym = (-1, -a) if a.could_extract_minus_sign() else (1, a)
            if not sym.is_Symbol:
                break
            pair.append((sign, sym))
        if len(pair) != 2 or pair[0][1] == pair[1][1]:
            continue
        (s1, a1), (s2, a2) = sorted(pair, key=lambda u: sp.default_sort_key(u[1]))
        rep[a2] = s1 * s2 * a1          # s1 a1 = s2 a2
    if not rep:
        return term
    out = [sp.Heaviside(resolve(f.args[0])) if isinstance(f, sp.Heaviside) else f
           for f in factors]
    return sp.Mul(*out)


def SimplifyKD(x):
    """Simplify expressions with Kronecker deltas and step functions.

    Uses delta^n = delta, theta^n = theta, theta(k) theta(-k) = 0 and
    theta(k) + theta(-k) = 1 (levels exactly at the Fermi level are not
    considered), delta(k, l) theta(k) theta(-l) = 0,
    delta(k, l) theta(l) = delta(k, l) theta(k), and evaluates the
    cofactor of delta(k, n) at k = n for a number n.

    >>> k, q = snegfreeindexes("k q")
    >>> SimplifyKD(sp.KroneckerDelta(k, q) * (sp.Heaviside(k) - sp.Heaviside(q)))
    0
    """
    if isinstance(x, Expr):
        return x.map_coeffs(SimplifyKD)
    if isinstance(x, (list, tuple)):
        return type(x)(SimplifyKD(i) for i in x)
    e = sp.expand(sp.sympify(x))
    n = sp.Wild("n", properties=[lambda z: z.is_Integer and z > 1])
    a, b = sp.Wild("a"), sp.Wild("b")
    e = e.replace(sp.KroneckerDelta(a, b) ** n, sp.KroneckerDelta(a, b))
    e = e.replace(sp.Heaviside(a) ** n, sp.Heaviside(a))

    def reduce_term(term):
        # delta(k, n) with a number n: set k = n in the other factors
        for f in sp.Mul.make_args(term):
            if isinstance(f, sp.KroneckerDelta):
                i, j = f.args
                if i.is_Symbol and j.is_number:
                    term = f * (term / f).subs(i, j)
                elif j.is_Symbol and i.is_number:
                    term = f * (term / f).subs(j, i)
        if term == 0:
            return S.Zero
        term = _equate_steps(term)
        factors = sp.Mul.make_args(term)
        steps = [f.args[0] for f in factors if isinstance(f, sp.Heaviside)]
        deltas = [f.args for f in factors if isinstance(f, sp.KroneckerDelta)]
        for k in steps:
            if any(sp.expand(k + q) == 0 for q in steps):
                return S.Zero
            for i, j in deltas:
                for u, v in ((i, j), (j, i)):
                    if sp.expand(k - u) == 0 and any(sp.expand(q + v) == 0 for q in steps):
                        return S.Zero
        return term

    e = sp.Add(*[reduce_term(t) for t in sp.Add.make_args(e)])
    # theta(-k) -> 1 - theta(k), choosing as k the argument without a
    # leading minus sign, then expand again.
    def canon(arg):
        if arg.could_extract_minus_sign():
            return 1 - sp.Heaviside(-arg)
        return sp.Heaviside(arg)

    e2 = sp.expand(e.replace(lambda z: isinstance(z, sp.Heaviside), lambda z: canon(z.args[0])))
    e2 = e2.replace(sp.Heaviside(a) ** n, sp.Heaviside(a))
    e2 = sp.simplify(e2)
    return e2 if sp.count_ops(e2) <= sp.count_ops(e) else sp.simplify(e)


def FullSimplifyKD(x):
    """The same as :func:`SimplifyKD`, which ends with a full simplification
    of the result."""
    return SimplifyKD(x)
