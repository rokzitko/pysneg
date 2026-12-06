# SPDX-License-Identifier: GPL-2.0-or-later
"""Recognition of named operators in an expression: ``SnegSimplify``.

``SnegSimplify(H)`` rewrites an operator expression in terms of the
operators of the library, e.g. the Hubbard dimer as ``-t*hop(c(1), c(2)) +
U*(hubbard(c(1)) + hubbard(c(2)))``. The result is a SymPy expression in
which each recognised operator is a non-commutative atom
(:class:`HeldOperator`) that keeps its value; :func:`releasehold` evaluates
the result back to an operator expression.

The recognition is a change of basis within small sets of operator strings:

* one orbital, one-body: ``number``, ``spinz``, ``spinx``, ``spiny``,
  ``spinplus``, ``spinminus``;
* two orbitals, one-body: ``hop``;
* one orbital, two-body: ``hubbard``;
* two orbitals, two-body: ``chargecharge``, ``spinspin``, products of the
  components of the two spins and of the occupation numbers, ``twohop``.

Operator strings outside these sets are kept as they are.

The two-body operators are identified by their strings with four
operators, and the value of each recognised operator is subtracted from
the expression before the one-body operators are looked for. Terms with
Kronecker deltas, which arise in a product such as ``spinspin(c(k), c(q))``
of two orbitals with symbolic indices, are thereby accounted for. The
identity ``releasehold(SnegSimplify(x)) == x`` is verified before the result
is returned.
"""

from __future__ import annotations

import builtins

import sympy as sp
from sympy import S

from .core import AN, BOSON, CR, DO, FERMION, UP, Expr, Orbital, _index_key
from .latex import _index, _name, snegtex
from .ops import (_op, _spins, chargecharge, hop, hubbard, number, spinminus, spinplus,
                  spinspin, spinx, spiny, spinz, twohop)
from .sums import ScalarSum, _family, _flatten, _split
from .sums import sum as _sum

__all__ = ["SnegSimplify", "SnegFullSimplify", "releasehold", "HeldOperator", "HeldSum"]

_HALF = sp.Rational(1, 2)


# --- held operators ------------------------------------------------------------------

class HeldOperator(sp.AtomicExpr):
    """A named operator in the result of :func:`SnegSimplify`, e.g.
    ``hop(c(1), c(2))``: a non-commutative SymPy atom. The operator
    expression that it stands for is the attribute ``value``."""

    __slots__ = ("name", "value", "tex")
    is_commutative = False

    def __new__(cls, name, value, tex=None):
        obj = sp.AtomicExpr.__new__(cls)
        obj.name = str(name)
        obj.value = value
        obj.tex = tex
        return obj

    def __getnewargs__(self):
        return (self.name, self.value, self.tex)

    def _hashable_content(self):
        return (self.name, self.value)

    def _sympystr(self, printer):
        return self.name

    def _latex(self, printer):
        return self.tex if self.tex is not None else self.name


class HeldSum(sp.Expr):
    """Symbolic sum of held operators, ``HeldSum(body, k, q)``, in the result
    of :func:`SnegSimplify`. The summand and the indices are in the
    attributes ``summand`` and ``bound``. Scalar factors that do not depend
    on the summation indices are moved out of the sum."""

    is_commutative = False

    def __new__(cls, summand, *indices):
        bound = list(dict.fromkeys(_flatten(indices)))
        summand = sp.sympify(summand)
        if summand == 0:
            return S.Zero
        if summand.is_commutative:
            return ScalarSum(summand, *bound)
        bs, pref, inside = set(bound), S.One, []
        for f in sp.Mul.make_args(summand):
            if f.is_commutative and not f.free_symbols & bs:
                pref = pref * f
            else:
                inside.append(f)
        return pref * sp.Expr.__new__(cls, sp.Mul(*inside), sp.Tuple(*bound))

    @property
    def summand(self):
        return self.args[0]

    @property
    def bound(self):
        return tuple(self.args[1])

    @property
    def free_symbols(self):
        return self.summand.free_symbols - set(self.bound)

    def _sympystr(self, printer):
        return "sum(%s, [%s])" % (printer._print(self.summand),
                                  ", ".join(printer._print(b) for b in self.bound))

    def _latex(self, printer):
        body = printer._print(self.summand)
        if self.summand.is_Add:
            body = r"\left(" + body + r"\right)"
        return r"\sum_{%s} %s" % (",".join(printer._print(b) for b in self.bound), body)


def releasehold(x):
    """Evaluate the result of :func:`SnegSimplify` to an operator expression:
    every held operator is replaced by its value (``ReleaseHold`` in SNEG)."""
    if isinstance(x, Expr):
        return x
    if isinstance(x, (list, tuple)):
        return type(x)(releasehold(i) for i in x)
    return _release(sp.sympify(x))


def _release(e):
    if isinstance(e, HeldOperator):
        return e.value
    if isinstance(e, HeldSum):
        return _sum(_release(e.summand), *e.bound)
    if not e.has(HeldOperator):
        return Expr(e)
    if e.is_Add:
        res = Expr(0)
        for a in e.args:
            res = res + _release(a)
        return res
    if e.is_Mul:
        res = Expr(1)
        for a in e.args:
            res = res * _release(a)
        return res
    if e.is_Pow and e.exp.is_Integer and e.exp >= 0:
        return _release(e.base) ** int(e.exp)
    raise TypeError(f"cannot evaluate {e} to an operator expression")


# --- names ---------------------------------------------------------------------------

def _argname(orb, a):
    if isinstance(a, Orbital):
        return repr(a)
    if orb.species.spin == _HALF and isinstance(a, int):
        return "UP" if a == UP else "DO"
    return str(a)


def _argtex(orb, a):
    if isinstance(a, Orbital):
        sub = ",".join(_index(i) for i in a.idx)
        return _name(a.species) + ("_{" + sub + "}" if sub else "")
    if orb.species.spin == _HALF and isinstance(a, int):
        return "\\uparrow" if a == UP else "\\downarrow"
    return _index(a)


def _held(fn, *args):
    """Held form of ``fn(*args)``; the first argument is an orbital."""
    orb = args[0]
    return HeldOperator(
        "%s(%s)" % (fn.__name__, ", ".join(_argname(orb, a) for a in args)),
        fn(*args),
        "\\mathrm{%s}\\left(%s\\right)" % (fn.__name__, ", ".join(_argtex(orb, a) for a in args)))


def _raw(s):
    """An operator string that is kept as it is."""
    value = Expr._raw({s: S.One})
    return HeldOperator(repr(value), value, snegtex(value))


# --- recognition -----------------------------------------------------------------------

_TOL = 1e-12


def _zero(e):
    return e == 0 or bool(e.is_zero)


def _same(a, b):
    """Equality of two coefficients; inexact numbers are compared with a
    relative tolerance."""
    d = sp.expand(a - b)
    if _zero(d):
        return True
    if d.is_number and d.has(sp.Float):
        return bool(abs(d) <= _TOL * max(abs(a), abs(b)))
    return False


def _cost(*coeffs):
    return builtins.sum(sp.count_ops(c) for c in coeffs)


def _leading(x):
    """The string with the largest number of operators of an expression and
    its coefficient; None if there are several such strings."""
    if not x.terms:
        return None
    n = max(len(s) for s in x.terms)
    top = [(s, c) for s, c in x.terms.items() if len(s) == n]
    return top[0] if len(top) == 1 else None


def _exchange(o1, o2, bound):
    """A transposition of two equivalent summation indices (k and k1; the
    standard form of a sum is symmetric in them) that exchanges the two
    orbitals, as a substitution; None if there is none."""
    def moved(orb, m):
        return Orbital(orb.species, tuple(
            i if i is None or isinstance(i, int) else i.xreplace(m) for i in orb.idx))
    for n, b1 in enumerate(bound):
        for b2 in bound[n + 1:]:
            if _family(b1) == _family(b2):
                m = {b1: b2, b2: b1}
                if moved(o1, m) == o2 and moved(o2, m) == o1:
                    return m
    return None


def _amplitude(rest, s1, c1, s2, c2, swap):
    """The amplitude a for which the terms with the strings s1 and s2 are
    a*(c1*s1 + c2*s2); None if they do not have this form. Under a sum that
    is invariant under the exchange ``swap`` of two indices, which maps one
    string to the other, the terms u*c1*s1 + v*c2*s2 are equivalent to
    w*c1*s1 with w = u + v(swapped), and to (w/2)*(c1*s1 + c2*s2) if w is
    symmetric."""
    u = rest[s1] / c1 if s1 in rest else None
    v = rest[s2] / c2 if s2 in rest else None
    if swap is None:
        return u if u is not None and v is not None and _same(u, v) else None
    w = sp.expand((u if u is not None else 0) + (v.xreplace(swap) if v is not None else 0))
    if _zero(w) or not _same(w, w.xreplace(swap)):
        return None
    return w / 2


def _mode(o):
    """Orbital and spin index of a fermion or boson operator that is referred
    to the empty state; None for all other operators."""
    f = o.sp
    if f.kind not in (FERMION, BOSON) or f.ordering != "EMPTY":
        return None
    if f.kind == BOSON or f.spinless:
        return Orbital(f, o.idx), None
    return Orbital(f, o.idx[:-1]), o.idx[-1]


def _orbkey(orb):
    return (orb.species._id, tuple(_index_key(i) for i in orb.idx))


def _spinhalf(orb):
    f = orb.species
    return f.kind == FERMION and not f.spinless and f.spin == _HALF


def _sectors(strings):
    """Assign the operator strings to the sets in which named operators are
    looked for."""
    local, hops, onsite, pairs, pairhops = [], [], [], [], []
    for s in strings:
        if len(s) not in (2, 4):
            continue
        modes = [_mode(o) for o in s]
        if any(m is None for m in modes):
            continue
        count = {}
        for o, (orb, _) in zip(s, modes):
            n = count.setdefault(orb, [0, 0])
            n[0 if o.t == CR else 1] += 1
        orbs = tuple(sorted(count, key=_orbkey))
        occ = [tuple(count[o]) for o in orbs]

        def add(lst, key):
            if key not in lst:
                lst.append(key)
        if len(s) == 2 and occ == [(1, 1)]:
            add(local, orbs[0])
        elif len(s) == 2 and sorted(occ) == [(0, 1), (1, 0)]:
            f1, f2 = orbs[0].species, orbs[1].species
            if (f1.kind == f2.kind == FERMION and f1.spinless == f2.spinless
                    and f1.spin == f2.spin):
                add(hops, orbs)
        elif len(s) == 4 and occ == [(2, 2)]:
            if _spinhalf(orbs[0]):
                add(onsite, orbs[0])
        elif len(s) == 4 and occ == [(1, 1), (1, 1)]:
            if _spinhalf(orbs[0]) and _spinhalf(orbs[1]):
                add(pairs, orbs)
        elif len(s) == 4 and sorted(occ) == [(0, 2), (2, 0)]:
            if _spinhalf(orbs[0]) and _spinhalf(orbs[1]):
                add(pairhops, orbs)
    return local, hops, onsite, pairs, pairhops


def _take(rest, x):
    """Remove the leading string of the expression x from ``rest`` and
    return its coefficient divided by that of x; None if it is absent."""
    st = _leading(x)
    if st is None or st[0] not in rest:
        return None
    return rest.pop(st[0]) / st[1]


def _local(orb, rest, out):
    """One-body operators of one orbital."""
    f = orb.species
    if f.kind == BOSON or f.spinless:
        c = _take(rest, number(orb))
        if c is not None:
            out.append((c, _held(number, orb)))
        return
    spins = _spins(f)
    diag = {}
    for sigma in spins:
        c = _take(rest, number(orb, sigma))
        if c is not None:
            diag[sigma] = c
    values = list(diag.values())
    if len(diag) == len(spins) and all(_same(v, values[0]) for v in values):
        out.append((values[0], _held(number, orb)))
    elif f.spin == _HALF and len(diag) == 2 and _same(diag[UP], -diag[DO]):
        out.append((2 * diag[UP], _held(spinz, orb)))
    else:
        done = False
        if f.spin == _HALF and len(diag) == 2:
            # a n_up + b n_down = (a + b)/2 n + (a - b) S^z, if that is simpler
            cn, cz = sp.expand((diag[UP] + diag[DO]) / 2), sp.expand(diag[UP] - diag[DO])
            if _cost(cn, cz) < _cost(*values):
                out += [(cn, _held(number, orb)), (cz, _held(spinz, orb))]
                done = True
        if not done:
            for sigma, c in diag.items():
                out.append((c, _held(number, orb, sigma)))
    if f.spin == _HALF:
        bp, bm = _take(rest, spinplus(orb)), _take(rest, spinminus(orb))
        if bp is not None and bm is not None:
            # a S^+ + b S^- = (a + b) S^x + i (a - b) S^y
            if _same(bp, bm):
                out.append((2 * bp, _held(spinx, orb)))
            elif _same(bp, -bm):
                out.append((2 * sp.I * bp, _held(spiny, orb)))
            else:
                cx, cy = sp.expand(bp + bm), sp.expand(sp.I * (bp - bm))
                if _cost(cx, cy) <= _cost(bp, bm):
                    out += [(cx, _held(spinx, orb)), (cy, _held(spiny, orb))]
                else:
                    out += [(bp, _held(spinplus, orb)), (bm, _held(spinminus, orb))]
        elif bp is not None:
            out.append((bp, _held(spinplus, orb)))
        elif bm is not None:
            out.append((bm, _held(spinminus, orb)))
    # occupation numbers with a symbolic spin index
    for s in [s for s in rest if len(s) == 2]:
        m0, m1 = _mode(s[0]), _mode(s[1])
        if (m0 is not None and m0 == m1 and m0[0] == orb and s[0].t != s[1].t
                and not isinstance(m0[1], int)):
            c = _take(rest, number(orb, m0[1]))
            if c is not None:
                out.append((c, _held(number, orb, m0[1])))


def _hopping(o1, o2, rest, out, swap):
    """Hopping between two orbitals: equal amplitudes in both directions."""
    spins = _spins(o1.species)
    found = {}
    for sigma in spins:
        fw = _leading(_op(o1, CR, sigma) * _op(o2, AN, sigma))
        bw = _leading(_op(o2, CR, sigma) * _op(o1, AN, sigma))
        if fw is None or bw is None:
            continue
        u = _amplitude(rest, fw[0], fw[1], bw[0], bw[1], swap)
        if u is not None:
            found[sigma] = u
    values = list(found.values())
    if len(found) == len(spins) and all(_same(v, values[0]) for v in values):
        out.append((values[0], _held(hop, o1, o2)))
    else:
        for sigma, u in found.items():
            out.append((u, _held(hop, o1, o2, sigma)))


def _pairhopping(o1, o2, rest, out, swap):
    x = twohop(o1, o2)
    if len(x.terms) != 2:
        return
    (s1, c1), (s2, c2) = x.terms.items()
    u = _amplitude(rest, s1, c1, s2, c2, swap)
    if u is not None:
        out.append((u, _held(twohop, o1, o2)))


# The operators n_up, n_down, S^+, S^- of an orbital in terms of n, S^x,
# S^y, S^z (rows: the former; columns: the latter).
_T = sp.Matrix([[_HALF, 0, 0, 1],
                [_HALF, 0, 0, -1],
                [0, 1, sp.I, 0],
                [0, 1, -sp.I, 0]])


def _projections(orb):
    return [_held(number, orb, UP), _held(number, orb, DO),
            _held(spinplus, orb), _held(spinminus, orb)]


def _components(orb):
    return [_held(number, orb), _held(spinx, orb), _held(spiny, orb), _held(spinz, orb)]


def _chop(mat, scale):
    """Expand the elements; inexact numbers that are zero to rounding
    accuracy are set to 0."""
    def f(e):
        e = sp.expand(e)
        if _zero(e) or (e.is_number and e.has(sp.Float) and abs(e) <= _TOL * scale):
            return S.Zero
        return e
    return mat.applyfunc(f)


def _pair(o1, o2, rest, out, swap):
    """Products of a one-body operator of orbital 1 and one of orbital 2.

    The coefficients of the strings with four operators form a 4 by 4
    matrix M in the basis P = (n_up, n_down, S^+, S^-) of each orbital. With
    C = (n, S^x, S^y, S^z) and P = T C, the matrix is T^T M T in the basis
    C x C, T^T M in C x P and M T in P x C. The form with the fewest terms
    is returned, in case of equal numbers the first of C x C, C x P, P x C,
    P x P; S^x S^x + S^y S^y + S^z S^z with equal coefficients counts as
    one term.

    Under a sum that is invariant under the exchange ``swap`` of two
    indices, which exchanges the orbitals, M(k, q) is equivalent to its
    symmetric part (M(k, q) + M^T(q, k))/2 up to terms with fewer operators.
    The forms of the symmetric part are then examined first.
    """
    p1, p2 = _projections(o1), _projections(o2)
    m = sp.zeros(4, 4)
    present = False
    for a in range(4):
        for b in range(4):
            st = _leading(p1[a].value * p2[b].value)
            if st is None or len(st[0]) != 4:
                return
            if st[0] in rest:
                m[a, b] = rest[st[0]] / st[1]
                present = True
    if not present:
        return
    scale = max([abs(e) for e in m if e.is_number] or [1])
    c1, c2 = _components(o1), _components(o2)
    forms = []
    for mat in ([((m + m.T.xreplace(swap)) / 2).applyfunc(sp.expand)] if swap else []) + [m]:
        forms += [(_chop(_T.T * mat * _T, scale), c1, c2), (_chop(_T.T * mat, scale), c1, p2),
                  (_chop(mat * _T, scale), p1, c2), (mat, p1, p2)]
    counts, scalars = [], []
    for n, (g, _, _) in enumerate(forms):
        # C x C: equal coefficients of the three products of spin components
        scalars.append(n % 4 == 0 and not _zero(g[1, 1]) and _same(g[1, 1], g[2, 2])
                       and _same(g[1, 1], g[3, 3]))
        counts.append(builtins.sum(1 for e in g if not _zero(e)) - (2 if scalars[n] else 0))
    n = counts.index(min(counts))
    mat, l1, l2 = forms[n]
    for a in range(4):
        for b in range(4):
            if _zero(mat[a, b]):
                continue
            if n % 4 == 0 and a == b == 0:
                out.append((mat[0, 0], _held(chargecharge, o1, o2)))
            elif scalars[n] and a == b:
                if a == 1:
                    out.append((mat[1, 1], _held(spinspin, o1, o2)))
            else:
                out.append((mat[a, b], l1[a] * l2[b]))


def _recognise(terms, twobody, bound):
    """Named operators in the dict {operator string: coefficient} of the
    summand of a sum over the indices ``bound``: the two-body operators or
    the one-body operators. Returns pairs (coefficient, product of held
    operators)."""
    rest = dict(terms)
    out = []
    local, hops, onsite, pairs, pairhops = _sectors(list(rest))
    if twobody:
        for orb in onsite:
            c = _take(rest, hubbard(orb))
            if c is not None:
                out.append((c, _held(hubbard, orb)))
        for o1, o2 in pairhops:
            _pairhopping(o1, o2, rest, out, _exchange(o1, o2, bound))
        for o1, o2 in pairs:
            _pair(o1, o2, rest, out, _exchange(o1, o2, bound))
    else:
        for orb in local:
            _local(orb, rest, out)
        for o1, o2 in hops:
            _hopping(o1, o2, rest, out, _exchange(o1, o2, bound))
    return out


def _order(terms):
    return sorted(terms, key=lambda s: (len(s), tuple(o.key for o in s)))


def _groups(x):
    """The terms of an expression by their summation indices."""
    groups = {}
    for s, c in x.items():
        bound, ops = _split(s)
        groups.setdefault(tuple(bound), {})[ops] = c
    return groups


def _subtract(x, y):
    """x - y for two operator expressions; the coefficients that change are
    expanded, and inexact coefficients that vanish to rounding accuracy are
    dropped."""
    res = dict(x.terms)
    for s, c in y.terms.items():
        v = sp.expand(res.get(s, S.Zero) - c)
        scale = max([abs(u) for u in c.as_coefficients_dict().values() if u.is_number] or [1])
        if _zero(v) or all(u.is_number and u.has(sp.Float) and abs(u) <= _TOL * scale
                           for u in v.as_coefficients_dict().values()):
            res.pop(s, None)
        else:
            res[s] = v
    return Expr._raw(res)


def _simplify(x, recognise):
    parts = {}
    rem = x
    if recognise:
        # The two-body operators first: their values can contain one-body
        # terms (from Kronecker deltas of symbolic indices).
        for twobody in (True, False):
            found = Expr(0)
            for bound, terms in _groups(rem).items():
                out = _recognise(terms, twobody, bound)
                if out:
                    parts.setdefault(bound, []).extend(out)
                    value = Expr(0)
                    for c, h in out:
                        value = value + c * _release(h)
                    found = found + (_sum(value, *bound) if bound else value)
            if found.terms:
                rem = _subtract(rem, found)
    scalars = {}
    for bound, terms in _groups(rem).items():
        scalars[bound] = terms.pop((), S.Zero)
        parts.setdefault(bound, []).extend((terms[s], _raw(s)) for s in _order(terms))
    res = S.Zero
    for bound, out in parts.items():
        groups = {}
        for c, h in out:
            groups.setdefault(c, []).append(h)
        body = scalars.get(bound, S.Zero) + sp.Add(*[c * sp.Add(*hs) for c, hs in groups.items()])
        res = res + (HeldSum(body, *bound) if bound else body)
    return res


def _vanishes(diff):
    """True if the operator expression is zero; inexact numerical
    coefficients are compared with zero to rounding accuracy."""
    diff = diff.expand()
    if diff.is_zero:
        return True
    for c in diff.terms.values():
        if not all(v.is_number and v.has(sp.Float) and abs(v) <= _TOL
                   for v in c.as_coefficients_dict().values()):
            return bool(diff.simplify().is_zero)
    return True


def SnegSimplify(x):
    """Rewrite an operator expression in terms of the named operators
    ``number``, ``hubbard``, ``hop``, ``twohop``, ``chargecharge``,
    ``spinspin`` and the spin operators ``spinx``, ``spiny``, ``spinz``,
    ``spinplus``, ``spinminus`` of fermionic orbitals.

    The result is a SymPy expression with non-commutative atoms
    (:class:`HeldOperator`), intended for inspection and output;
    :func:`releasehold` evaluates it back to an operator expression. Symbolic
    sums are kept as sums (:class:`HeldSum`) of the recognised operators.
    Operator strings that are not recognised appear unchanged. Only
    operators referred to the empty state (``ordering=EMPTY``) are
    examined.

    >>> c = snegfermionoperators("c")
    >>> t, U = snegrealconstants("t U")
    >>> H = (-t * hop(c(1), c(2)) + U * hubbard(c(1))).expand()
    >>> SnegSimplify(H)
    U*hubbard(c(1)) - t*hop(c(1), c(2))
    >>> releasehold(SnegSimplify(H)) == H
    True
    """
    if isinstance(x, (list, tuple)):
        return type(x)(SnegSimplify(i) for i in x)
    if not isinstance(x, Expr):
        return sp.sympify(x)
    res = _simplify(x, True)
    if not _vanishes(releasehold(res) - x):
        # The identity could not be confirmed: return the unrecognised form.
        res = _simplify(x, False)
    return res


def SnegFullSimplify(x):
    """Simplify the coefficients, then apply :func:`SnegSimplify`."""
    if isinstance(x, (list, tuple)):
        return type(x)(SnegFullSimplify(i) for i in x)
    if not isinstance(x, Expr):
        return sp.simplify(x)
    return SnegSimplify(x.simplify())
