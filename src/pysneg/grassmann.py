# SPDX-License-Identifier: GPL-2.0-or-later
"""Grassmann numbers: Berezin integration and fermionic coherent states.

Grassmann numbers are declared with ``sneggrassmanconstants``. They are
anticommuting constants, :math:`zw = -wz` and :math:`z^2 = 0`, which
anticommute with fermionic operators. The conjugate :math:`\\bar z` =
``conj(z)`` is an independent generator. A function of Grassmann numbers is
a polynomial that is at most linear in each generator.
"""

from __future__ import annotations

import sympy as sp
from sympy import S

from .core import (BOSON, CR, FERMION, GRASSMANN, SUM, Expr, _accumulate, _orbital, as_expr,
                   conj, exp, grassmanQ)

__all__ = ["berezin", "grassmanexp", "coh"]


def _collect(res):
    """Operator expression from {string: coefficient}; a string that
    consists of the marker of a symbolic sum is a sum of scalars."""
    out = Expr(0)
    for s, c in res.items():
        if len(s) == 1 and s[0].sp.kind == SUM:
            from .sums import sum as symsum
            out = out + symsum(c, *s[0].idx)
        else:
            out = out + Expr._raw({s: c})
    return out


def berezin(x, *variables):
    """Berezin integral of x over Grassmann numbers,

    .. math:: \\int dz\\, 1 = 0, \\qquad \\int dz\\, z = 1 .

    The variable is moved to the left of its term, next to the
    differential, and removed: :math:`\\int dz\\, w z = -w`. With several
    variables the integrals are nested,
    ``berezin(x, z, w)`` :math:`= \\int dz \\int dw\\, x`, and the integral
    over the last variable is evaluated first, so that
    :math:`\\int dz \\int dw\\, w z = 1`. With this convention

    .. math:: \\int \\prod_i d\\bar z_i\\, dz_i\\,
              \\exp\\Big(-\\sum_{ij} \\bar z_i A_{ij} z_j\\Big) = \\det A

    for ``berezin(x, conj(z1), z1, conj(z2), z2, ...)``. The result is an
    operator expression; it may contain the Grassmann numbers that are not
    integrated over, and operators.

    >>> xi, eta = sneggrassmanconstants("xi eta")
    >>> berezin(xi, xi), berezin(eta * xi, xi), berezin(xi * eta, xi, eta)
    (1, -eta, -1)
    """
    ops = []
    for v in variables:
        if not grassmanQ(v):
            raise ValueError(f"the integration variable {v!r} is not a Grassmann number")
        ops.append(next(iter(as_expr(v).terms))[0])
    terms = as_expr(x).terms
    for v in reversed(ops):
        res = {}
        for s, c in terms.items():
            if v in s:
                p = s.index(v)
                sign = -1 if sum(o.parity for o in s[:p]) % 2 else 1
                _accumulate(res, s[:p] + s[p + 1:], sign * c)
        terms = res
    return _collect(terms)


def grassmanexp(x):
    """Exponential of an expression with Grassmann numbers.

    The expression is a scalar plus terms that each contain at least one
    Grassmann number. The sum of these terms is nilpotent, so the
    exponential series ends: for one pair of generators,
    :math:`\\exp(-a \\bar z z) = 1 - a \\bar z z`.
    """
    x = as_expr(x)
    a = x.terms.get((), S.Zero)
    x = x - a
    if any(not any(o.sp.kind == GRASSMANN for o in s) for s in x.terms):
        raise ValueError("grassmanexp: every term must be a scalar or contain "
                         "a Grassmann number")
    res = term = Expr(1)
    n = 0
    while term:
        n += 1
        term = term * x / n
        res = res + term
    return sp.exp(a) * res


def coh(z, mode):
    """Operator that creates the coherent state of a mode from the
    reference state. For a bosonic mode and a number z,

    .. math:: |z\\rangle = e^{-|z|^2/2}\\, e^{z a^\\dagger} |0\\rangle ,
              \\qquad a|z\\rangle = z|z\\rangle ,

    ``coh(z, a())`` is :math:`e^{-|z|^2/2} e^{z a^\\dagger}`, with the
    exponential of the operator (see :func:`exp`); multiply by ``VACUUM``
    for the state. For a fermionic mode,

    .. math:: |z\\rangle = e^{-\\bar z z/2}\\, e^{-z c^\\dagger} |0\\rangle
              = \\Big(1 + \\tfrac12 z \\bar z - z c^\\dagger\\Big) |0\\rangle ,

    with a Grassmann number z (or a linear combination of Grassmann
    numbers; in general an odd element of the algebra). The mode is given
    as for ``number``:
    ``coh(z, c(1, UP))`` for the operator ``c(CR, 1, UP)``. The state is an
    eigenstate of the annihilation operator, :math:`c|z\\rangle =
    z|z\\rangle`, with :math:`\\langle z|z\\rangle = 1` and
    :math:`\\langle w|z\\rangle = \\exp(-\\bar w w/2 - \\bar z z/2 + \\bar w z)`;
    use ``zeroonvac`` and ``vev`` for the action on the reference state and
    for the overlaps.
    """
    orb = _orbital(mode)
    if orb.species.kind == BOSON:
        z = as_expr(z)
        if not z.is_scalar:
            raise ValueError("the argument of a bosonic coherent state is a number; "
                             f"got {z!r}")
        z = z.scalar_part()
        return sp.exp(-z * sp.conjugate(z) / 2) * exp(z * orb(CR))
    if orb.species.kind != FERMION:
        raise ValueError("coh is defined for fermionic and bosonic modes")
    if not isinstance(z, Expr) or not z.terms or any(
            len(s) % 2 == 0 or any(o.sp.kind != GRASSMANN for o in s) for s in z.terms):
        raise ValueError(f"{z!r} is not an odd expression in Grassmann numbers")
    return grassmanexp(-conj(z) * z / 2) * (1 - z * orb(CR))
