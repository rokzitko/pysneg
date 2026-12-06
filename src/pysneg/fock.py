# SPDX-License-Identifier: GPL-2.0-or-later
"""Fermionic Fock space in the occupation-number representation.

A :class:`FockSpace` is an ordered list of single-particle modes
:math:`c^\\dagger_1, \\ldots, c^\\dagger_n` (creation operators). The basis
vector with occupations :math:`(n_1, \\ldots, n_n)` is defined as

.. math::

    |n_1 n_2 \\ldots n_n\\rangle =
    (c^\\dagger_1)^{n_1} (c^\\dagger_2)^{n_2} \\cdots (c^\\dagger_n)^{n_n} |0\\rangle ,

so that applying :math:`c_j` or :math:`c^\\dagger_j` gives the sign
:math:`(-1)^{n_1 + \\ldots + n_{j-1}}`.

The occupations refer to bare particles and the zero-particle vacuum,
irrespective of the ``ordering`` of the operator families.

A vector can carry a ket for other degrees of freedom (spins, phonons; see
:mod:`pysneg.kets`) as its last entry, ``vc(1, 0, ket(Rational(1, 2)))``.
Bras and kets in operator expressions then act on this entry.
"""

from __future__ import annotations

import sympy as sp
from sympy import Rational, S

from .core import (CR, DO, EXP, GRASSMANN, KET, UP, VAC, VACUUM, Expr, Op, _orbital, _sympify_scalar,
                   as_expr)

__all__ = [
    "FockSpace", "State", "makebasis", "mbfunc", "current_space",
    "vc", "vacuum", "ap", "vc2ops", "ops2vc",
    "scalarproductvc", "scalarproduct", "braketvc", "braket", "expvvc", "normvc",
    "spindownvc",
    "nonebasisvc", "qbasisvc", "qszbasisvc", "qsbasisvc", "sbasisvc", "szbasisvc",
    "nonebasis", "qbasis", "qszbasis", "qsbasis", "sbasis", "szbasis",
    "mergebasis", "dropemptysubspaces", "applybasis", "bzvc2bzop", "bzop2bzvc",
]

_HALF = Rational(1, 2)


def mbfunc(x):
    """Creation operators of all spin projections of an orbital (as Op objects).

    Spin 1/2: ``[c(CR, j, UP), c(CR, j, DO)]``; spinless: ``[c(CR, j)]``;
    spin S: projections from +S down to -S.
    """
    orb = _orbital(x)
    sp_ = orb.species
    if not sp_.is_fermion:
        raise TypeError("the occupation-number basis supports fermionic operators only")
    if sp_.spinless:
        return [Op(sp_, CR, orb.idx)]
    if sp_.spin == _HALF:
        return [Op(sp_, CR, orb.idx + (UP,)), Op(sp_, CR, orb.idx + (DO,))]
    return [Op(sp_, CR, orb.idx + (sp_.spin - k,)) for k in range(int(2 * sp_.spin) + 1)]


class FockSpace:
    """Ordered set of fermionic modes that spans an occupation-number basis."""

    __slots__ = ("modes", "orbitals", "_pos", "n")

    def __init__(self, orbitals):
        self.orbitals = tuple(_orbital(o) for o in orbitals)
        modes = []
        for o in self.orbitals:
            modes.extend(mbfunc(o))
        self.modes = tuple(modes)
        self.n = len(self.modes)
        self._pos = {(m.sp, m.idx): p for p, m in enumerate(self.modes)}
        if len(self._pos) != self.n:
            raise ValueError("the list of orbitals contains duplicates")

    def position(self, op):
        """Position (0-based) of the mode that the operator acts on."""
        try:
            return self._pos[(op.sp, op.idx)]
        except KeyError:
            raise ValueError(f"operator {op!r} does not act in this Fock space; "
                             f"modes: {list(self.modes)}") from None

    def creation_operators(self):
        """The modes as operator expressions, in basis order (SNEG: BASIS)."""
        return [Expr._from_string((m,)) for m in self.modes]

    def __eq__(self, other):
        return isinstance(other, FockSpace) and self.modes == other.modes

    def __hash__(self):
        return hash(self.modes)

    def __len__(self):
        return self.n

    def __repr__(self):
        return f"FockSpace({list(self.modes)})"


_current = None


def makebasis(*orbitals):
    """Define the Fock space spanned by the given orbitals and make it current.

    ``makebasis([c(1), c(2)])`` or ``makebasis(c(1), c(2))``. The current
    space is used by :func:`vc` and :func:`vacuum` when no space is given.
    The basis generators call it automatically.

    >>> c = snegfermionoperators("c")
    >>> space = makebasis([c(1)])
    >>> ap(c(CR, 1, DO), vacuum()), ap(c(CR, 1, UP) * c(CR, 1, DO), vacuum())
    (vc(0, 1), vc(1, 1))
    """
    global _current
    if len(orbitals) == 1 and isinstance(orbitals[0], (list, tuple)):
        orbitals = orbitals[0]
    _current = FockSpace(orbitals)
    return _current


def current_space():
    """The Fock space defined by the last call of :func:`makebasis`."""
    if _current is None:
        raise RuntimeError("no Fock space defined; call makebasis() first")
    return _current


def _mask(occ):
    m = 0
    for b in occ:
        if b not in (0, 1):
            raise ValueError("occupation numbers must be 0 or 1")
        m = (m << 1) | int(b)
    return m


# Basis vectors are labelled by the bit mask of the occupations, or by a pair
# (bit mask, ket operator) if the vector carries a ket.

def _keysplit(key):
    return key if isinstance(key, tuple) else (key, None)


def _keyjoin(mask, ket):
    return mask if ket is None else (mask, ket)


def _keysort(item):
    mask, ket = _keysplit(item[0])
    return (mask, 0, ()) if ket is None else (mask, 1, ket.key)


def _ketexpr(ket):
    return Expr._from_string((ket,))


_ketcache = {}


def _apply_kets(ops, ket):
    """Bras and kets of an operator string applied to the ket of a basis
    vector: a list of (ket or None, factor)."""
    try:
        return _ketcache[(ops, ket)]
    except KeyError:
        pass
    e = Expr._from_string(ops)
    if ket is not None:
        e = e * _ketexpr(ket)
    res = []
    for t, c in e.terms.items():
        if not t:
            res.append((None, c))
        elif len(t) == 1 and t[0].t == 0:
            res.append((t[0], c))
        else:
            raise ValueError(f"{Expr._from_string(ops)!r} cannot be applied to "
                             + ("a vector without a ket" if ket is None
                                else f"the ket {_ketexpr(ket)!r}"))
    if len(_ketcache) > 100000:
        _ketcache.clear()
    _ketcache[(ops, ket)] = res
    return res


def _braket(k1, k2):
    """<k1|k2> for the kets of two basis vectors."""
    if k1 is None and k2 is None:
        return S.One
    if k1 is None or k2 is None:
        raise ValueError("scalar product of a vector with a ket and a vector without one")
    e = Expr._from_string((Op(k1.sp, 1, k1.idx),)) * _ketexpr(k2)
    if not e.is_scalar:
        raise ValueError(f"the kets {_ketexpr(k1)!r} and {_ketexpr(k2)!r} specify "
                         "different slots")
    return e.scalar_part()


class State:
    """Vector of a :class:`FockSpace`: a linear combination of basis vectors.

    Supports ``+``, ``-``, multiplication and division by scalars, and
    ``expr * state`` (application of an operator expression).
    """

    __slots__ = ("space", "terms")

    def __init__(self, space, terms=None):
        self.space = space
        # {bit mask: coefficient}, or {(bit mask, ket): coefficient}
        self.terms = {} if terms is None else terms

    # The first mode is the most significant bit, so that sorting the masks
    # reproduces the lexicographic order of the occupation tuples.
    def occupations(self, mask):
        n = self.space.n
        return tuple((mask >> (n - 1 - p)) & 1 for p in range(n))

    @property
    def is_zero(self):
        return not self.terms

    @property
    def has_kets(self):
        return any(isinstance(k, tuple) for k in self.terms)

    def items(self):
        """Pairs (occupation tuple, coefficient) in lexicographic order. For
        a basis vector with a ket, the ket is the last element of the tuple."""
        res = []
        for key, c in sorted(self.terms.items(), key=_keysort):
            mask, ket = _keysplit(key)
            occ = self.occupations(mask)
            res.append((occ if ket is None else occ + (_ketexpr(ket),), c))
        return res

    def _check(self, other):
        if self.space != other.space:
            raise ValueError("vectors belong to different Fock spaces")

    def __add__(self, other):
        if not isinstance(other, State):
            # 0 + state, so that sum() works on lists of vectors
            return self if isinstance(other, int) and other == 0 else NotImplemented
        self._check(other)
        res = dict(self.terms)
        for m, c in other.terms.items():
            v = res.get(m, S.Zero) + c
            if v == 0:
                res.pop(m, None)
            else:
                res[m] = v
        return State(self.space, res)

    __radd__ = __add__

    def __neg__(self):
        return State(self.space, {m: -c for m, c in self.terms.items()})

    def __sub__(self, other):
        if not isinstance(other, State):
            return NotImplemented
        return self + (-other)

    def __mul__(self, other):
        try:
            c = _sympify_scalar(other)
        except TypeError:
            return NotImplemented
        if c == 0:
            return State(self.space, {})
        return State(self.space, {m: v * c for m, v in self.terms.items()})

    def __rmul__(self, other):
        if isinstance(other, Expr):
            return ap(other, self)
        return self.__mul__(other)

    def __truediv__(self, other):
        c = _sympify_scalar(other)
        return State(self.space, {m: v / c for m, v in self.terms.items()})

    def __eq__(self, other):
        if isinstance(other, State):
            return self.space == other.space and self.terms == other.terms
        if not self.terms:
            try:
                return _sympify_scalar(other) == 0
            except TypeError:
                return NotImplemented
        return NotImplemented

    def __hash__(self):
        return hash((self.space, frozenset(self.terms.items())))

    def map_coeffs(self, f):
        res = {}
        for m, c in self.terms.items():
            v = sp.sympify(f(c))
            if v != 0:
                res[m] = v
        return State(self.space, res)

    def simplify(self, **kwargs):
        return self.map_coeffs(lambda c: sp.simplify(c, **kwargs))

    def expand(self, **kwargs):
        return self.map_coeffs(lambda c: sp.expand(c, **kwargs))

    def subs(self, *args, **kwargs):
        return self.map_coeffs(lambda c: c.subs(*args, **kwargs))

    def equals(self, other):
        return (self - other).simplify().is_zero

    def conj(self):
        raise TypeError("bra vectors are not represented; use scalarproductvc(a, b) "
                        "or braketvc(a, op, b)")

    def norm(self):
        return normvc(self)

    def __repr__(self):
        if not self.terms:
            return "0"
        parts = []
        for occ, c in self.items():
            v = "vc(" + ", ".join(map(repr, occ)) + ")"
            if c == 1:
                txt = v
            elif c == -1:
                txt = "-" + v
            else:
                cs = str(c)
                if c.is_Add:
                    cs = f"({cs})"
                txt = f"{cs}*{v}"
            parts.append(txt)
        out = parts[0]
        for p in parts[1:]:
            out += " - " + p[1:] if p.startswith("-") else " + " + p
        return out


def _single_ket(x):
    """The ket operator of an expression that is a single ket, or None."""
    if isinstance(x, Expr) and len(x.terms) == 1:
        (t, c), = x.terms.items()
        if c == 1 and len(t) == 1 and t[0].sp.kind == KET and t[0].t == 0:
            return t[0]
    return None


def vc(*occ, space=None):
    """Basis vector with the given occupation numbers, ``vc(1, 0, 0, 1)``.
    A ket can be given after the occupation numbers,
    ``vc(1, 0, ket(Rational(1, 2)))``.

    >>> c = snegfermionoperators("c")
    >>> space = makebasis([c(1), c(2)])
    >>> vc(1, 0, 0, 1) - vc(0, 1, 1, 0)
    -vc(0, 1, 1, 0) + vc(1, 0, 0, 1)
    """
    space = current_space() if space is None else space
    if len(occ) == 1 and isinstance(occ[0], (list, tuple)):
        occ = tuple(occ[0])
    ket = _single_ket(occ[-1]) if occ else None
    if ket is not None:
        occ = occ[:-1]
    elif occ and isinstance(occ[-1], Expr):
        raise ValueError("the last entry of vc must be an occupation number or a single ket")
    if len(occ) != space.n:
        raise ValueError(f"expected {space.n} occupation numbers, got {len(occ)}")
    return State(space, {_keyjoin(_mask(occ), ket): S.One})


def vacuum(space=None):
    """The zero-particle state ``vc(0, 0, ..., 0)``."""
    space = current_space() if space is None else space
    return State(space, {0: S.One})


def _compile(expr, space):
    """Operator expression as a list of (coefficient, [(bit, type, shift),
    ...], bras and kets).

    The fermion operators of each string are listed in the order of
    application (rightmost first). ``bit`` selects the mode, ``shift`` the
    modes that precede it, whose occupation determines the sign. Bras and
    kets commute with the fermion operators and are kept as a string.
    """
    n = space.n
    out = []
    for s, c in as_expr(expr).terms.items():
        steps = []
        kets = tuple(o for o in s if o.sp.kind == KET)
        for o in reversed(s):
            if o.sp.kind == KET:
                continue
            if o.sp.kind == GRASSMANN:
                raise ValueError("Grassmann numbers cannot be applied to "
                                 "occupation-number vectors")
            if o.sp.kind == EXP:
                raise ValueError("exponentials of operators cannot be applied to "
                                 "occupation-number vectors; use snegSeries, which is "
                                 "exact for nilpotent exponents")
            if o.sp.kind == VAC:
                raise ValueError("VACUUM cannot be applied to occupation-number vectors")
            p = space.position(o)
            steps.append((1 << (n - 1 - p), o.t, n - p))
        out.append((c, steps, kets))
    return out


def _apply_compiled(compiled, terms):
    res = {}
    for c, steps, kets in compiled:
        for key, a in terms.items():
            m, ket = key if isinstance(key, tuple) else (key, None)
            negative = False
            for bit, t, shift in steps:
                # CR (0) requires an empty mode, AN (1) an occupied one.
                if ((m & bit) != 0) != (t == 1):
                    break
                if (m >> shift).bit_count() & 1:
                    negative = not negative
                m ^= bit
            else:
                x = -c * a if negative else c * a
                targets = _apply_kets(kets, ket) if kets else ((ket, 1),)
                for k2, f in targets:
                    key2 = m if k2 is None else (m, k2)
                    v = res.get(key2, S.Zero) + (x if f == 1 else x * f)
                    if v == 0:
                        res.pop(key2, None)
                    else:
                        res[key2] = v
    return res


def ap(op, state):
    """Apply an operator expression to a vector. ``ap(op, VACUUM)`` applies
    it to the zero-particle state ``vacuum()``.

    >>> c = snegfermionoperators("c")
    >>> space = makebasis([c(1)])
    >>> ap(number(c(1)), vc(1, 1)), ap(spinminus(c(1)), vc(1, 0)), ap(c(CR, 1, UP), vc(1, 0))
    (2*vc(1, 1), vc(0, 1), 0)
    """
    if isinstance(state, Expr) and state == VACUUM:
        state = vacuum()
    if not isinstance(state, State):
        raise TypeError("ap(op, v): v must be a Fock-space vector")
    return State(state.space, _apply_compiled(_compile(op, state.space), state.terms))


def vc2ops(state):
    """The operator expression O with ``O|0> = state`` (creation operators only).

    >>> c = snegfermionoperators("c")
    >>> space = makebasis([c(1)])
    >>> vc2ops(vc(1, 1))
    -c(CR, 1, DO)*c(CR, 1, UP)
    >>> ops2vc(c(CR, 1, DO))
    vc(0, 1)
    """
    if isinstance(state, (list, tuple)):
        return type(state)(vc2ops(s) for s in state)
    if not isinstance(state, State):
        return as_expr(state)
    modes = state.space.modes
    res = Expr(0)
    for key, c in sorted(state.terms.items(), key=_keysort):
        mask, ket = _keysplit(key)
        ops = tuple(m for m, b in zip(modes, state.occupations(mask)) if b)
        res = res + Expr._from_string(ops if ket is None else ops + (ket,), c)
    return res


def ops2vc(op, vac=None):
    """Apply an operator expression to the vacuum (or to the vector ``vac``)."""
    if isinstance(op, (list, tuple)):
        return type(op)(ops2vc(o, vac) for o in op)
    return ap(op, vacuum() if vac is None else vac)


def scalarproductvc(a, b):
    """Scalar product <a|b>; conjugate-linear in a, linear in b.

    >>> c = snegfermionoperators("c")
    >>> space = makebasis([c(1)])
    >>> scalarproductvc(vc(1, 0), 2 * vc(1, 0) + vc(0, 1))
    2
    """
    a._check(b)
    if a.has_kets or b.has_kets:
        # kets with symbolic entries are not orthogonal in general
        by_mask = {}
        for key, c in b.terms.items():
            mask, ket = _keysplit(key)
            by_mask.setdefault(mask, []).append((ket, c))
        res = S.Zero
        for key, c in a.terms.items():
            mask, ket = _keysplit(key)
            for ket2, c2 in by_mask.get(mask, ()):
                res += sp.conjugate(c) * c2 * _braket(ket, ket2)
        return res
    small, large = (a.terms, b.terms) if len(a.terms) <= len(b.terms) else (b.terms, a.terms)
    return sp.Add(*[sp.conjugate(a.terms[m]) * b.terms[m] for m in small if m in large])


scalarproduct = scalarproductvc


def braketvc(a, op, b):
    """Matrix element ``<a| op |b>``."""
    return scalarproductvc(a, ap(op, b))


braket = braketvc


def expvvc(op, a):
    """Expectation value ``<a| op |a>``."""
    return braketvc(a, op, a)


def normvc(a):
    """Norm sqrt(<a|a>)."""
    return sp.sqrt(scalarproductvc(a, a))


# --- bases with good quantum numbers ----------------------------------------------
#
# A basis is a list of pairs (quantum numbers, [vectors]), sorted by the
# quantum numbers. The charge Q is counted from half filling,
# Q = N - (number of modes)/2.

def mergebasis(pairs):
    """Gather the vectors with equal quantum numbers; subspaces are sorted."""
    merged = {}
    for qn, vecs in pairs:
        qn = tuple(sp.sympify(q) for q in qn)
        merged.setdefault(qn, []).extend(vecs if isinstance(vecs, (list, tuple)) else [vecs])
    return [(qn, merged[qn]) for qn in sorted(merged, key=lambda q: tuple(map(sp.Rational, q)))]


def dropemptysubspaces(basis):
    """Remove the subspaces without vectors from a basis, a list of pairs
    ``(quantum numbers, vectors)``.

    >>> dropemptysubspaces([((0,), []), ((1,), [1, 2])])
    [((1,), [1, 2])]
    """
    return [(qn, vecs) for qn, vecs in basis if vecs]


def applybasis(basis, fn):
    """Apply fn to every vector of a basis."""
    return [(qn, [fn(v) for v in vecs]) for qn, vecs in basis]


def bzvc2bzop(basis):
    """Convert a basis from occupation-number vectors to creation operators."""
    return applybasis(basis, vc2ops)


def bzop2bzvc(basis, vac=None):
    """Convert a basis from creation operators to occupation-number vectors."""
    return applybasis(basis, lambda o: ops2vc(o, vac))


def _all_vectors(space):
    return [State(space, {m: S.One}) for m in range(1 << space.n)]


def nonebasisvc(orbitals):
    """Basis without symmetries: one subspace with all 2^n basis vectors.

    >>> c = snegfermionoperators("c")
    >>> nonebasisvc([c(1)])
    [((), [vc(0, 0), vc(0, 1), vc(1, 0), vc(1, 1)])]
    """
    space = makebasis(orbitals)
    return [((), _all_vectors(space))]


def qbasisvc(orbitals):
    """Basis with good charge Q = N - n/2 (n is the number of modes).

    >>> c = snegfermionoperators("c")
    >>> [(qn, len(states)) for qn, states in qbasisvc([c(1), c(2)])]
    [((-2,), 1), ((-1,), 4), ((0,), 6), ((1,), 4), ((2,), 1)]
    """
    space = makebasis(orbitals)
    n = space.n
    return mergebasis([((Rational(m.bit_count() * 2 - n, 2),), [State(space, {m: S.One})])
                       for m in range(1 << n)])


def _sz_weights(space):
    w = []
    for m in space.modes:
        if m.sp.spinless:
            w.append(S.Zero)
        elif m.sp.spin == _HALF:
            w.append(_HALF if m.idx[-1] == UP else -_HALF)
        else:
            w.append(sp.sympify(m.idx[-1]))
    return w


def qszbasisvc(orbitals, spin=None):
    """Basis with good charge Q and spin projection S_z.

    ``qszbasisvc(orbitals, 1/2)`` selects the enumeration used for spin-1/2
    orbitals in SNEG (the vectors of a subspace are ordered by the occupation
    pattern of the spin-up modes, then of the spin-down modes); without the
    second argument the vectors are in lexicographic order.

    >>> c = snegfermionoperators("c")
    >>> qszbasisvc([c(1)])
    [((-1, 0), [vc(0, 0)]), ((0, -1/2), [vc(0, 1)]), ((0, 1/2), [vc(1, 0)]), ((1, 0), [vc(1, 1)])]
    """
    space = makebasis(orbitals)
    n = space.n
    w = _sz_weights(space)
    half = spin is not None and sp.nsimplify(sp.sympify(spin)) == _HALF
    if half:
        if any(o.species.spinless or o.species.spin != _HALF for o in space.orbitals):
            raise TypeError("qszbasisvc(orbitals, 1/2) requires spin-1/2 fermions")
        norb = len(space.orbitals)
        masks = []
        for up in range(1 << norb):
            for do in range(1 << norb):
                m = 0
                for p in range(norb):
                    m = (m << 2) | (((up >> (norb - 1 - p)) & 1) << 1) | ((do >> (norb - 1 - p)) & 1)
                masks.append(m)
    else:
        masks = range(1 << n)
    pairs = []
    for m in masks:
        occ = [(m >> (n - 1 - p)) & 1 for p in range(n)]
        q = Rational(2 * sum(occ) - n, 2)
        sz = sum((wi for wi, b in zip(w, occ) if b), S.Zero)
        pairs.append(((q, sz), [State(space, {m: S.One})]))
    return mergebasis(pairs)


def _spindownvc1(state):
    """Total spin-lowering operator S^- for spin-1/2 orbitals (modes in pairs)."""
    n = state.space.n
    res = {}
    for key, c in state.terms.items():
        mask, ket = _keysplit(key)
        for p in range(0, n, 2):
            up, do = 1 << (n - 1 - p), 1 << (n - 2 - p)
            if mask & up and not mask & do:
                m = _keyjoin(mask ^ up ^ do, ket)
                v = res.get(m, S.Zero) + c
                if v == 0:
                    res.pop(m, None)
                else:
                    res[m] = v
    return State(state.space, res)


def spindownvc(state):
    """Normalised ``S^- |state>`` for a basis of spin-1/2 orbitals (0 if it vanishes)."""
    b = _spindownvc1(state)
    return b if b.is_zero else b / normvc(b)


def _require_spin_half(orbitals, what):
    orbitals = [_orbital(o) for o in orbitals]
    bad = [o for o in orbitals
           if not o.species.is_fermion or o.species.spinless or o.species.spin != _HALF]
    if bad:
        raise TypeError(f"{what} requires spin-1/2 fermion operators; unsupported: {bad}")
    return orbitals


def qsbasisvc(orbitals):
    """Basis with good charge Q and total spin S; highest-weight states S_z = S.

    The orbitals are added one at a time. A state ``|Q, S>`` of the orbitals
    already included gives, with the operators :math:`a^\\dagger_\\uparrow`,
    :math:`a^\\dagger_\\downarrow` of the new orbital,

    * ``|Q-1, S>   = |Q, S>``,
    * ``|Q+1, S>   = a†↓ a†↑ |Q, S>``,
    * ``|Q, S+1/2> = a†↑ |Q, S>``,
    * ``|Q, S-1/2> = sqrt(2S/(2S+1)) a†↓ |Q, S> - sqrt(1/(2S+1)) a†↑ S^-|Q, S>/||S^-|Q, S>||``
      (for S >= 1/2),

    cf. Krishna-murthy, Wilkins and Wilson, Phys. Rev. B 21, 1003 (1980).

    >>> c = snegfermionoperators("c")
    >>> [(qn, len(states)) for qn, states in qsbasisvc([c(1), c(2)])]
    [((-2, 0), 1), ((-1, 1/2), 2), ((0, 0), 3), ((0, 1), 1), ((1, 1/2), 2), ((2, 0), 1)]
    >>> dict(qsbasisvc([c(1), c(2)]))[(0, 0)]
    [-vc(0, 0, 1, 1), sqrt(2)/2*vc(0, 1, 1, 0) - sqrt(2)/2*vc(1, 0, 0, 1), -vc(1, 1, 0, 0)]
    """
    orbitals = _require_spin_half(orbitals, "qsbasisvc")
    space = makebasis(orbitals)
    vac = vacuum(space)
    if not orbitals:
        return [((S.Zero, S.Zero), [vac])]
    basis = None
    for orb in orbitals:
        up, do = orb(CR, UP), orb(CR, DO)
        cup, cdo, cboth = _compile(up, space), _compile(do, space), _compile(do * up, space)
        act = lambda comp, v: State(space, _apply_compiled(comp, v.terms))
        if basis is None:
            basis = [((S(-1), S.Zero), [vac]),
                     ((S.Zero, _HALF), [act(cup, vac)]),
                     ((S.One, S.Zero), [act(cboth, vac)])]
            continue
        pairs = []
        for (q, s), vecs in basis:
            for a in vecs:
                pairs.append(((q - 1, s), [a]))
                pairs.append(((q + 1, s), [act(cboth, a)]))
                pairs.append(((q, s + _HALF), [act(cup, a)]))
                if s >= _HALF:
                    v = (sp.sqrt(2 * s / (2 * s + 1)) * act(cdo, a)
                         - sp.sqrt(1 / (2 * s + 1)) * act(cup, spindownvc(a)))
                    pairs.append(((q, s - _HALF), [v]))
        basis = [(qn, [v.simplify() for v in vecs]) for qn, vecs in mergebasis(pairs)]
    return basis


def _dropqn(basis, keep):
    return mergebasis([((qn[keep],), vecs) for qn, vecs in basis])


def sbasisvc(orbitals):
    """Basis with good total spin S only (the charge label of qsbasisvc is dropped)."""
    return _dropqn(qsbasisvc(orbitals), 1)


def szbasisvc(orbitals):
    """Basis with good spin projection S_z only."""
    return _dropqn(qszbasisvc(orbitals), 1)


def nonebasis(orbitals):
    """Basis without symmetries, as :func:`nonebasisvc`, with the states written
    as products of creation operators that act on the reference state."""
    return bzvc2bzop(nonebasisvc(orbitals))


def qbasis(orbitals):
    """Basis with good charge Q, as :func:`qbasisvc`, with the states written
    as products of creation operators that act on the reference state."""
    return bzvc2bzop(qbasisvc(orbitals))


def qszbasis(orbitals, spin=None):
    """Basis with good charge Q and spin projection S_z, as :func:`qszbasisvc`,
    with the states written as products of creation operators that act on
    the reference state.

    >>> c = snegfermionoperators("c")
    >>> qszbasis([c(1)])
    [((-1, 0), [1]), ((0, -1/2), [c(CR, 1, DO)]), ((0, 1/2), [c(CR, 1, UP)]), ((1, 0), [-c(CR, 1, DO)*c(CR, 1, UP)])]
    """
    return bzvc2bzop(qszbasisvc(orbitals, spin))


def qsbasis(orbitals):
    """Basis with good charge Q and total spin S, as :func:`qsbasisvc`, with
    the states written as products of creation operators that act on the
    reference state.

    >>> c = snegfermionoperators("c")
    >>> dict(qsbasis([c(1), c(2)]))[(0, 1)]
    [-c(CR, 1, UP)*c(CR, 2, UP)]
    """
    return bzvc2bzop(qsbasisvc(orbitals))


def sbasis(orbitals):
    """Basis with good total spin S, as :func:`sbasisvc`, with the states
    written as products of creation operators that act on the reference
    state."""
    return bzvc2bzop(sbasisvc(orbitals))


def szbasis(orbitals):
    """Basis with good spin projection S_z, as :func:`szbasisvc`, with the
    states written as products of creation operators that act on the
    reference state."""
    return bzvc2bzop(szbasisvc(orbitals))
