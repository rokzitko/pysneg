# SPDX-License-Identifier: GPL-2.0-or-later
"""Expectation values in the reference state and Wick's theorem.

The reference state |0> of each operator family is fixed by its ``ordering``:
the empty band (``EMPTY``) or the filled Fermi sea (``SEA``). Bosonic families
are always referred to their vacuum. Both states are Gaussian, so the
expectation value of an operator string is the sum over all complete pairings
of products of two-operator expectation values (Wick's theorem).
"""

from __future__ import annotations

import functools

import sympy as sp
from sympy import S

from .core import (EMPTY, FERMION, Expr, Op, _annihilates_reference, _pair_delta,
                   as_expr, zeroonvac)

__all__ = [
    "vev", "vevwick", "contraction", "normalorder", "normalorderwick",
    "scalarproductop", "braketop", "expvop", "normop", "SimplifyKD",
]


def _contraction(a: Op, b: Op):
    """Two-operator expectation value <0| a b |0> (a scalar)."""
    if a.sp != b.sp or a.t == b.t:
        return S.Zero
    d = _pair_delta(a, b)
    if d == 0:
        return S.Zero
    if a.sp.ordering == EMPTY:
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


def _vev_string(s):
    if not s:
        return S.One
    _check_canonical(s)
    if all(o.role is not None for o in s):
        # A non-empty canonically ordered string either annihilates the
        # reference state on the right or its conjugate does on the left.
        return S.Zero
    if _annihilates_reference(s):
        return S.Zero
    return _wick(s)


def _wick_string(s):
    _check_canonical(s)
    return _wick(s)


def _summed_term(s, c, value):
    """Expectation value of a term that can be a symbolic sum."""
    from .sums import ScalarSum, _split
    bound, ops = _split(s)
    return ScalarSum(c * value(ops), *bound) if bound else c * value(ops)


def vev(x):
    """Expectation value <0| x |0> in the reference state, as a SymPy scalar."""
    if isinstance(x, (list, tuple)):
        return type(x)(vev(i) for i in x)
    x = as_expr(x)
    if x._summed():
        return sp.Add(*[_summed_term(s, c, _vev_string) for s, c in x.terms.items()])
    return sp.Add(*[c * _vev_string(s) for s, c in x.terms.items()])


def vevwick(x):
    """Expectation value <0| x |0> evaluated with Wick's theorem.

    Equal to :func:`vev`; every string is expanded into complete pairings
    without using the canonical order as a shortcut.
    """
    if isinstance(x, (list, tuple)):
        return type(x)(vevwick(i) for i in x)
    x = as_expr(x)
    if x._summed():
        return sp.Add(*[_summed_term(s, c, _wick_string) for s, c in x.terms.items()])
    return sp.Add(*[c * _wick_string(s) for s, c in x.terms.items()])


def contraction(a, b):
    """Contraction of two single operators, <0| a b |0>."""
    from .core import _single_op
    return _contraction(_single_op(a), _single_op(b))


def normalorder(x):
    """x - <0| x |0>."""
    x = as_expr(x)
    return x - vev(x)


def normalorderwick(x):
    x = as_expr(x)
    return x - vevwick(x)


def scalarproductop(a, b):
    """<0| a^dag b |0> for two states given as operators acting on |0>."""
    return vevwick(as_expr(a).conj() * zeroonvac(b))


def braketop(a, op, b):
    """Matrix element <0| a^dag op b |0> (states in operator form)."""
    return vev(as_expr(a).conj() * as_expr(op) * as_expr(b))


def expvop(op, a):
    """Expectation value <0| a^dag op a |0>."""
    return braketop(a, op, a)


def normop(a):
    """Norm sqrt(<a|a>) of the state a|0>."""
    return sp.sqrt(scalarproductop(a, a))


def SimplifyKD(x):
    """Simplify expressions with Kronecker deltas and step functions.

    Uses delta^n = delta, theta^n = theta, theta(k) theta(-k) = 0 and
    theta(k) + theta(-k) = 1 (levels exactly at the Fermi level are not
    considered), delta(k, l) theta(k) theta(-l) = 0, and evaluates the
    cofactor of delta(k, n) at k = n for a number n.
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
