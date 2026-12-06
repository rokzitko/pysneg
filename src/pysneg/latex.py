# SPDX-License-Identifier: GPL-2.0-or-later
"""LaTeX output of operator expressions."""

from __future__ import annotations

import sympy as sp

from .core import DO, SUM, UP, as_expr

__all__ = ["snegtex"]

_HALF = sp.Rational(1, 2)


def _name(species):
    n = species.name
    return n if len(n) == 1 else "\\mathrm{" + n + "}"


def _index(i):
    return sp.latex(sp.sympify(i))


_COMPONENTS = {1: "x", 2: "y", 3: "z", 4: "+", 5: "-"}


def _slot(i):
    return "\\circ" if i is None else _index(i)


def _op(o):
    kind = o.sp.kind
    if kind == "spin":
        c = o.idx[-1]
        sub = ",".join(_index(i) for i in o.idx[:-1])
        return (_name(o.sp) + "^{" + _COMPONENTS.get(c, _index(c)) + "}"
                + ("_{" + sub + "}" if sub else ""))
    if kind == "xoperator":
        st = o.sp.states
        sub = ",".join(_index(i) for i in o.idx[:-2])
        return (_name(o.sp) + "^{" + str(st[o.idx[-2]]) + str(st[o.idx[-1]]) + "}"
                + ("_{" + sub + "}" if sub else ""))
    if kind == "ket":
        body = ",".join(_slot(i) for i in o.idx)
        return ("\\langle " + body + "|") if o.t else ("|" + body + "\\rangle")
    if kind == "majorana":
        sub = ",".join(_index(i) for i in o.idx)
        return _name(o.sp) + ("_{" + sub + "}" if sub else "")
    if kind == "grassmann":
        # a number: typeset as a symbol, xi as \\xi
        n = sp.latex(sp.Symbol(o.sp.name))
        return "\\bar{" + n + "}" if o.t else n
    if kind == "exp":
        return "e^{" + snegtex(o.idx[0]) + "}"
    if kind == "vacuum":
        return "\\langle 0|" if o.t else "|0\\rangle"
    if kind == "dd":
        # normal-ordered product
        return "{:}" + " ".join(_op(i) for i in o.idx) + "{:}"
    idx = list(o.idx)
    spin = ""
    if o.sp.is_fermion and not o.sp.spinless and idx:
        s = idx.pop()
        if o.sp.spin == _HALF and s == UP:
            spin = "\\uparrow"
        elif o.sp.spin == _HALF and s == DO:
            spin = "\\downarrow"
        else:
            idx.append(s)
    sub = ",".join(_index(i) for i in idx) + spin
    return (_name(o.sp) + ("^\\dagger" if o.t == 0 else "")
            + ("_{" + sub + "}" if sub else ""))


def snegtex(x):
    """LaTeX code for an operator expression.

    Operators are typeset as :math:`c^\\dagger_{1\\uparrow}`: the spin
    projection of spin-1/2 fermions as an arrow that follows the other
    indices, names longer than one letter upright.

    >>> c = snegfermionoperators("c")
    >>> t = snegrealconstants("t")
    >>> print(snegtex(-t * hop(c(1), c(2), UP)))
    -t c^\\dagger_{1\\uparrow} c_{2\\uparrow} - t c^\\dagger_{2\\uparrow} c_{1\\uparrow}
    """
    x = as_expr(x)
    if not x.terms:
        return "0"
    out = ""
    for s, c in x.items():
        prefix = ""
        if s and s[0].sp.kind == SUM:
            # symbolic sum: the summation indices are the labels of the marker
            prefix = "\\sum_{%s} " % ",".join(sp.latex(i) for i in s[0].idx)
            s = s[1:]
        ops = " ".join(_op(o) for o in s)
        negative = c.could_extract_minus_sign()
        if negative:
            c = -c
        if not s:
            term = sp.latex(c)
        elif c == 1:
            term = prefix + ops
        else:
            cs = sp.latex(c)
            if c.is_Add:
                cs = "\\left(" + cs + "\\right)"
            term = prefix + cs + " " + ops
        if not s and c.is_Add:
            term = "\\left(" + term + "\\right)" if negative else term
        if out:
            out += " - " if negative else " + "
        elif negative:
            out += "-"
        out += term
    return out
