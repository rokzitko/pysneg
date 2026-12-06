# SPDX-License-Identifier: GPL-2.0-or-later
"""Operator algebra core: declarations, operator products and their ordering.

Representation
--------------
An operator expression is a linear combination of *operator strings*,

    X = sum_s  x_s  o_{s,1} o_{s,2} ... o_{s,n_s},

where every string is kept in a canonical order and the coefficients x_s are
SymPy expressions. A string is a tuple of :class:`Op` objects; the empty
tuple stands for the identity. Products are brought to canonical order when
they are formed, using the canonical (anti)commutation relations, so that two
equal operators always have the same representation.

Canonical order of a string (left to right):

1. bosonic operators precede fermionic operators (they commute);
2. creation-like operators precede annihilation-like operators;
3. operators of the same kind are sorted by family name, then by the
   creation/annihilation index, then by the remaining indices.

"Creation-like" refers to the reference state of the family: for the empty
band (``ordering=EMPTY``, the default) these are the operators ``c(CR, ...)``;
for the Fermi sea (``ordering=SEA``) they are ``c(CR, k, ...)`` with ``k > 0``
and ``c(AN, k, ...)`` with ``k < 0``.
"""

from __future__ import annotations

import enum
import functools
from fractions import Fraction

import sympy as sp
from sympy import S

__all__ = [
    "CR", "AN", "UP", "DO", "EMPTY", "SEA", "OpType",
    "Species", "Orbital", "Op", "Expr",
    "fermion", "spinless_fermion", "boson",
    "snegfermionoperators", "snegspinlessfermionoperators", "snegbosonoperators",
    "snegrealconstants", "snegpositiveconstants", "snegintegerconstants",
    "snegcomplexconstants", "snegfreeindexes",
    "nc", "conj", "pow", "komutator", "commutator", "antikomutator",
    "anticommutator", "superkomutator", "supercommutator",
    "superantikomutator", "superanticommutator",
    "acmt", "cmt", "isannihilation", "iscreation", "zeroonvac", "as_expr",
]


class OpType(enum.IntEnum):
    """Creation/annihilation index of an operator, ``c(CR, ...)`` or ``c(AN, ...)``."""

    CR = 0
    AN = 1

    def __repr__(self):
        return self.name

    __str__ = __repr__


CR = OpType.CR
AN = OpType.AN

#: Spin projection labels for spin-1/2 operators (last index of the operator).
DO = 0
UP = 1

#: Reference states that define which operators are creation-like.
EMPTY = "EMPTY"
SEA = "SEA"

FERMION = "fermion"
BOSON = "boson"
_KINDRANK = {BOSON: 0, FERMION: 1}


def _norm_index(x):
    """Normalise an operator index: integers to int, anything else to SymPy."""
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, int):
        return int(x)
    if isinstance(x, str):
        return sp.Symbol(x)
    if isinstance(x, Fraction):
        x = sp.Rational(x.numerator, x.denominator)
    else:
        x = sp.sympify(x, strict=True)
    if x.is_Float:
        # 1/2 typed in Python is the float 0.5; indices are kept exact.
        x = sp.nsimplify(x, rational=True)
    if x.is_Integer:
        return int(x)
    return x


def _index_key(x):
    """Sort key: numbers in numerical order, followed by symbolic expressions."""
    if isinstance(x, int):
        return (0, x)
    if x.is_Rational:
        return (0, Fraction(int(x.p), int(x.q)))
    if x.is_Float:
        return (0, float(x))
    return (1, sp.default_sort_key(x))


def _delta(i, j):
    """Kronecker delta of two operator indices."""
    if isinstance(i, int) and isinstance(j, int):
        return S.One if i == j else S.Zero
    return sp.KroneckerDelta(i, j)


class Species:
    """A family of operators, e.g. the fermions ``c`` created by ``fermion("c")``.

    Calling the family builds operators and orbital labels:

    ``c(CR, 1, UP)``
        the operator :math:`c^\\dagger_{1\\uparrow}` (an :class:`Expr`);
    ``c(1)``
        the orbital 1 of the family (an :class:`Orbital`), used as an argument
        of constructors such as ``number(c(1))`` or ``hop(c(1), c(2))``.

    The first argument decides: ``CR``/``AN`` give an operator, anything else
    gives an orbital label.
    """

    __slots__ = ("name", "kind", "spin", "spinless", "ordering", "_id", "_hash")

    def __init__(self, name, kind, spin=sp.Rational(1, 2), spinless=False, ordering=EMPTY):
        if kind not in _KINDRANK:
            raise ValueError(f"unknown operator kind {kind!r}")
        if ordering not in (EMPTY, SEA):
            raise ValueError("ordering must be EMPTY or SEA")
        if kind == BOSON and ordering != EMPTY:
            raise ValueError("bosonic operators only support ordering=EMPTY")
        self.name = str(name)
        self.kind = kind
        self.spin = sp.nsimplify(sp.sympify(spin)) if kind == FERMION else None
        self.spinless = bool(spinless)
        self.ordering = ordering
        self._id = (self.name, kind, str(self.spin), self.spinless, ordering)
        self._hash = hash(self._id)

    def __eq__(self, other):
        return isinstance(other, Species) and self._id == other._id

    def __hash__(self):
        return self._hash

    def __repr__(self):
        return self.name

    def __call__(self, *args):
        if args and isinstance(args[0], OpType):
            return Expr._from_string((Op(self, args[0], args[1:]),))
        return Orbital(self, args)

    @property
    def is_fermion(self):
        return self.kind == FERMION

    @property
    def is_boson(self):
        return self.kind == BOSON


class Orbital:
    """An orbital of an operator family, ``c(1)``: a family and its leading indices.

    The creation/annihilation index and, for fermions with spin, the spin
    index are supplied by the function that uses the orbital.
    """

    __slots__ = ("species", "idx")

    def __init__(self, species, idx=()):
        self.species = species
        self.idx = tuple(_norm_index(i) for i in idx)

    def __call__(self, t, *extra):
        """Operator on this orbital: ``c(1)(CR, UP)`` is ``c(CR, 1, UP)``."""
        if not isinstance(t, OpType):
            raise TypeError("the first argument must be CR or AN")
        return self.species(t, *self.idx, *extra)

    def __eq__(self, other):
        return (isinstance(other, Orbital) and self.species == other.species
                and self.idx == other.idx)

    def __hash__(self):
        return hash((self.species, self.idx))

    def __repr__(self):
        return f"{self.species.name}({', '.join(map(str, self.idx))})"


def _orbital(x):
    """Accept ``c`` or ``c(j...)`` as an orbital label (``c`` stands for ``c()``)."""
    if isinstance(x, Orbital):
        return x
    if isinstance(x, Species):
        return Orbital(x, ())
    raise TypeError(
        f"expected an operator family or an orbital such as c(1), got {x!r}")


class Op:
    """A single creation or annihilation operator. Immutable and hashable."""

    __slots__ = ("sp", "t", "idx", "role", "key", "_hash")

    def __init__(self, species, t, idx=()):
        self.sp = species
        self.t = int(t)
        if self.t not in (0, 1):
            raise ValueError("the creation/annihilation index must be CR or AN")
        self.idx = tuple(_norm_index(i) for i in idx)
        self._hash = hash((species, self.t, self.idx))
        self.role = self._role()
        role = self.t if self.role is None else self.role
        self.key = (_KINDRANK[species.kind], role, species._id, self.t,
                    tuple(_index_key(i) for i in self.idx))

    def _role(self):
        """0 if the operator creates an excitation of the reference state,
        1 if it annihilates one, None if this cannot be decided."""
        if self.sp.ordering == EMPTY:
            return self.t
        # Fermi sea: the first index k labels the level; k > 0 is above the
        # Fermi level, k < 0 below.
        if not self.idx:
            return None
        k = self.idx[0]
        if isinstance(k, int):
            positive, negative = k > 0, k < 0
        else:
            positive, negative = k.is_positive, k.is_negative
        if positive:
            return self.t
        if negative:
            return 1 - self.t
        return None

    def __eq__(self, other):
        return (isinstance(other, Op) and self._hash == other._hash
                and self.sp == other.sp and self.t == other.t and self.idx == other.idx)

    def __hash__(self):
        return self._hash

    def dagger(self):
        return Op(self.sp, 1 - self.t, self.idx)

    def spin_index(self):
        """The spin index (last index) of a fermion with spin, else None."""
        if self.sp.kind == FERMION and not self.sp.spinless and self.idx:
            return self.idx[-1]
        return None

    def __repr__(self):
        idx = list(map(str, self.idx))
        if (self.sp.kind == FERMION and not self.sp.spinless and idx
                and self.sp.spin == sp.Rational(1, 2) and self.idx[-1] in (0, 1)):
            idx[-1] = "UP" if self.idx[-1] == 1 else "DO"
        return f"{self.sp.name}({', '.join(['CR' if self.t == 0 else 'AN'] + idx)})"


# --- elementary (anti)commutators -----------------------------------------

def _pair_delta(a, b):
    if len(a.idx) != len(b.idx):
        return S.Zero
    res = S.One
    for i, j in zip(a.idx, b.idx):
        res = res * _delta(i, j)
        if res == 0:
            return S.Zero
    return res


def _acmt(a, b):
    """Anticommutator {a, b} of two fermionic operators (a scalar)."""
    if a.sp != b.sp or a.t == b.t:
        return S.Zero
    return _pair_delta(a, b)


def _cmt(a, b):
    """Commutator [a, b] of two bosonic operators (a scalar)."""
    if a.sp != b.sp or a.t == b.t:
        return S.Zero
    d = _pair_delta(a, b)
    return d if a.t == 1 else -d


def _accumulate(res, key, value):
    v = res.get(key, S.Zero) + value
    if v == 0:
        res.pop(key, None)
    else:
        res[key] = v


@functools.lru_cache(maxsize=1 << 18)
def _insert(s, op):
    """Canonical form of (canonically ordered string s) * op.

    The operator is moved to the left until it is in place. Each exchange
    with its left neighbour x uses x op = -op x + {x, op} for fermions and
    x op = op x + [x, op] for bosons; operators of different statistics
    commute. Returns a dict {string: coefficient}, which is cached and must
    not be modified.
    """
    if not s:
        return {(op,): S.One}
    last = s[-1]
    if not last.key > op.key:
        if last == op and op.sp.kind == FERMION:
            return {}  # Pauli principle
        return {s + (op,): S.One}
    flast, fop = last.sp.kind == FERMION, op.sp.kind == FERMION
    if flast and fop:
        sign, contraction = -1, _acmt(last, op)
    elif not flast and not fop:
        sign, contraction = 1, _cmt(last, op)
    else:
        sign, contraction = 1, S.Zero
    rest = s[:-1]
    # last is not smaller than any operator of rest and larger than op, so
    # appending it keeps the strings in canonical order.
    res = {t + (last,): sign * c for t, c in _insert(rest, op).items()}
    if contraction != 0:
        _accumulate(res, rest, contraction)
    return res


@functools.lru_cache(maxsize=1 << 18)
def _product(s1, s2):
    """Canonical form of the product of two canonically ordered strings."""
    cur = {s1: S.One}
    for op in s2:
        nxt = {}
        for s, c in cur.items():
            for t, d in _insert(s, op).items():
                _accumulate(nxt, t, c * d)
        cur = nxt
    return cur


def _normal_order(ops):
    """Canonical form of an arbitrary operator string, {string: coefficient}."""
    return _product((), tuple(ops))


def _sympify_scalar(x):
    """Convert a number or a SymPy expression to SymPy; reject anything else."""
    try:
        c = sp.sympify(x, strict=True)
    except (sp.SympifyError, TypeError) as err:
        raise TypeError(f"cannot interpret {x!r} as a scalar") from err
    if not isinstance(c, sp.Expr):
        raise TypeError(f"cannot interpret {x!r} as a scalar")
    # A floating-point zero does not compare equal to 0 in SymPy; the tests
    # for vanishing coefficients rely on the exact zero.
    if c.is_Float and c.is_zero:
        return S.Zero
    return c


class Expr:
    """Operator expression: a linear combination of canonically ordered strings.

    Arithmetic: ``+``, ``-``, ``*`` (non-commutative product; scalars may be
    Python numbers or SymPy expressions), ``/`` by a scalar and ``**`` with a
    non-negative integer exponent. ``A == B`` compares canonical forms; use
    :meth:`equals` to compare up to simplification of the coefficients.
    """

    __slots__ = ("terms",)

    # Let SymPy and NumPy defer to the reflected methods of this class.
    _op_priority = 1000.0
    __array_ufunc__ = None

    def __init__(self, value=0):
        if isinstance(value, Expr):
            self.terms = dict(value.terms)
        else:
            c = _sympify_scalar(value)
            self.terms = {} if c == 0 else {(): c}

    # -- construction -----------------------------------------------------
    @classmethod
    def _raw(cls, terms):
        obj = object.__new__(cls)
        obj.terms = terms
        return obj

    @classmethod
    def _from_string(cls, ops, coeff=S.One):
        """Expression coeff * (product of ops), brought to canonical order."""
        if coeff == 0:
            return cls._raw({})
        no = _normal_order(tuple(ops))
        if coeff == 1:
            return cls._raw(dict(no))
        return cls._raw({s: coeff * c for s, c in no.items()})

    # -- inspection -------------------------------------------------------
    @property
    def is_zero(self):
        return not self.terms

    @property
    def is_scalar(self):
        """True if the expression contains no operators."""
        return all(not s for s in self.terms)

    def scalar_part(self):
        """Coefficient of the identity."""
        return self.terms.get((), S.Zero)

    def as_scalar(self):
        """The expression as a SymPy scalar; raises if operators are present."""
        if not self.is_scalar:
            raise ValueError("the expression contains operators")
        return self.scalar_part()

    def items(self):
        """Pairs (operator string, coefficient), in a deterministic order."""
        return sorted(self.terms.items(),
                      key=lambda kv: (len(kv[0]), tuple(o.key for o in kv[0])))

    def species(self):
        """The set of operator families that occur in the expression."""
        return {o.sp for s in self.terms for o in s}

    @property
    def free_symbols(self):
        syms = set()
        for s, c in self.terms.items():
            syms |= c.free_symbols
            for o in s:
                for i in o.idx:
                    if not isinstance(i, int):
                        syms |= i.free_symbols
        return syms

    # -- coefficient manipulation -----------------------------------------
    def map_coeffs(self, f):
        """Apply f to every coefficient; terms that become zero are dropped."""
        res = {}
        for s, c in self.terms.items():
            v = sp.sympify(f(c))
            if v != 0:
                res[s] = v
        return Expr._raw(res)

    def simplify(self, **kwargs):
        return self.map_coeffs(lambda c: sp.simplify(c, **kwargs))

    def expand(self, **kwargs):
        return self.map_coeffs(lambda c: sp.expand(c, **kwargs))

    def factor(self, **kwargs):
        return self.map_coeffs(lambda c: sp.factor(c, **kwargs))

    def subs(self, *args, **kwargs):
        """Substitute in coefficients and in operator indices."""
        res = Expr._raw({})
        for s, c in self.terms.items():
            c2 = sp.sympify(c).subs(*args, **kwargs)
            ops = tuple(
                Op(o.sp, o.t, tuple(i if isinstance(i, int) else i.subs(*args, **kwargs)
                                    for i in o.idx))
                for o in s)
            res = res + Expr._from_string(ops, c2)
        return res

    def equals(self, other):
        """True if self - other vanishes after simplifying the coefficients."""
        return (self - other).simplify().is_zero

    def conj(self):
        """Hermitian conjugate."""
        res = {}
        for s, c in self.terms.items():
            cc = sp.conjugate(c)
            for s2, c2 in _normal_order(tuple(o.dagger() for o in reversed(s))).items():
                _accumulate(res, s2, cc * c2)
        return Expr._raw(res)

    # -- arithmetic -------------------------------------------------------
    @staticmethod
    def _coerce(x):
        if isinstance(x, Expr):
            return x
        try:
            return Expr(x)
        except TypeError:
            return None

    def __add__(self, other):
        other = Expr._coerce(other)
        if other is None:
            return NotImplemented
        res = dict(self.terms)
        for s, c in other.terms.items():
            _accumulate(res, s, c)
        return Expr._raw(res)

    __radd__ = __add__

    def __neg__(self):
        return Expr._raw({s: -c for s, c in self.terms.items()})

    def __pos__(self):
        return self

    def __sub__(self, other):
        other = Expr._coerce(other)
        if other is None:
            return NotImplemented
        return self + (-other)

    def __rsub__(self, other):
        other = Expr._coerce(other)
        if other is None:
            return NotImplemented
        return other + (-self)

    def __mul__(self, other):
        if not isinstance(other, Expr):
            try:
                c = _sympify_scalar(other)
            except TypeError:
                return NotImplemented
            if c == 0:
                return Expr._raw({})
            return Expr._raw({s: v * c for s, v in self.terms.items()})
        res = {}
        for s1, c1 in self.terms.items():
            for s2, c2 in other.terms.items():
                c12 = c1 * c2
                for s, c in _product(s1, s2).items():
                    _accumulate(res, s, c12 * c)
        return Expr._raw(res)

    def __rmul__(self, other):
        # Only scalars reach this point; they commute with everything.
        return self.__mul__(other)

    def __truediv__(self, other):
        c = _sympify_scalar(other)
        return Expr._raw({s: v / c for s, v in self.terms.items()})

    def __pow__(self, n):
        if isinstance(n, sp.Integer):
            n = int(n)
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ValueError("operator powers require a non-negative integer exponent")
        res = Expr(1)
        for _ in range(n):
            res = res * self
        return res

    # -- comparison -------------------------------------------------------
    def __eq__(self, other):
        other = Expr._coerce(other)
        if other is None:
            return NotImplemented
        return self.terms == other.terms

    def __hash__(self):
        if self.is_scalar:
            return hash(self.scalar_part())  # consistent with Expr(x) == x
        return hash(frozenset(self.terms.items()))

    def __bool__(self):
        return bool(self.terms)

    # -- output -----------------------------------------------------------
    def __repr__(self):
        if not self.terms:
            return "0"
        parts = []
        for s, c in self.items():
            ops = "*".join(map(repr, s))
            if not s:
                txt = str(c)
            elif c == 1:
                txt = ops
            elif c == -1:
                txt = "-" + ops
            else:
                cs = str(c)
                if c.is_Add:
                    cs = f"({cs})"
                txt = f"{cs}*{ops}"
            parts.append(txt)
        out = parts[0]
        for p in parts[1:]:
            out += " - " + p[1:] if p.startswith("-") else " + " + p
        return out

    def _repr_latex_(self):
        from .latex import snegtex
        return "$" + snegtex(self) + "$"


def as_expr(x):
    """Convert a scalar or an operator expression to :class:`Expr`."""
    e = Expr._coerce(x)
    if e is None:
        raise TypeError(f"cannot interpret {x!r} as an operator expression")
    return e


# --- declarations -----------------------------------------------------------

def fermion(name, spin=sp.Rational(1, 2), ordering=EMPTY):
    """Declare a family of fermionic operators ``name(CR|AN, j..., sigma)``.

    The last index is the spin projection: ``UP``/``DO`` for spin 1/2,
    ``-S, ..., S`` otherwise. ``ordering`` selects the reference state,
    ``EMPTY`` (empty band) or ``SEA`` (Fermi sea; the first index after
    ``CR``/``AN`` is then the level label k, with k > 0 above the Fermi level).
    """
    return Species(name, FERMION, spin=spin, ordering=ordering)


def spinless_fermion(name, ordering=EMPTY):
    """Declare spinless fermions ``name(CR|AN, j...)`` without a spin index."""
    return Species(name, FERMION, spin=0, spinless=True, ordering=ordering)


def boson(name):
    """Declare a family of bosonic operators ``name(CR|AN, j...)``."""
    return Species(name, BOSON)


def _names(args):
    names = []
    for a in args:
        names.extend(str(a).replace(",", " ").split())
    return names


def _declare(args, make):
    objs = tuple(make(n) for n in _names(args))
    return objs[0] if len(objs) == 1 else objs


def snegfermionoperators(*names, spin=sp.Rational(1, 2), ordering=EMPTY):
    """``c, d = snegfermionoperators("c", "d")`` declares fermionic families."""
    return _declare(names, lambda n: fermion(n, spin=spin, ordering=ordering))


def snegspinlessfermionoperators(*names, ordering=EMPTY):
    return _declare(names, lambda n: spinless_fermion(n, ordering=ordering))


def snegbosonoperators(*names):
    return _declare(names, boson)


def snegrealconstants(*names):
    """Real scalar parameters (SymPy symbols with ``real=True``)."""
    return _declare(names, lambda n: sp.Symbol(n, real=True))


def snegpositiveconstants(*names):
    return _declare(names, lambda n: sp.Symbol(n, positive=True))


def snegintegerconstants(*names):
    return _declare(names, lambda n: sp.Symbol(n, integer=True))


def snegcomplexconstants(*names):
    return _declare(names, lambda n: sp.Symbol(n))


def snegfreeindexes(*names):
    """Symbolic operator indices (real SymPy symbols), e.g. momenta."""
    return _declare(names, lambda n: sp.Symbol(n, real=True))


# --- algebraic functions ------------------------------------------------------

def nc(*args):
    """Non-commutative product ``nc(a, b, ...)``; ``nc()`` is 1.

    If the last argument is a Fock-space vector, the operators are applied
    to it.
    """
    from .fock import State, ap
    if args and isinstance(args[-1], State):
        return ap(nc(*args[:-1]), args[-1])
    res = Expr(1)
    for a in args:
        res = res * as_expr(a)
    return res


def conj(x):
    """Hermitian conjugate of an operator expression, a scalar or a vector."""
    from .fock import State
    if isinstance(x, (Expr, State)):
        return x.conj()
    if isinstance(x, (list, tuple)):
        return type(x)(conj(i) for i in x)
    return sp.conjugate(sp.sympify(x))


def pow(a, n):
    """Integer power of an operator expression, ``pow(a, 2) == a*a``."""
    return as_expr(a) ** n


def komutator(a, b):
    """Commutator [a, b] = a b - b a."""
    a, b = as_expr(a), as_expr(b)
    return a * b - b * a


def antikomutator(a, b):
    """Anticommutator {a, b} = a b + b a."""
    a, b = as_expr(a), as_expr(b)
    return a * b + b * a


commutator = komutator
anticommutator = antikomutator


def superkomutator(a, b, n):
    """Nested commutator [a, [a, ... [a, b]]] with n commutators."""
    res = as_expr(b)
    for _ in range(n):
        res = komutator(a, res).simplify()
    return res


def superantikomutator(a, b, n):
    """Nested anticommutator with n anticommutators."""
    res = as_expr(b)
    for _ in range(n):
        res = antikomutator(a, res).simplify()
    return res


supercommutator = superkomutator
superanticommutator = superantikomutator


def _single_op(x):
    x = as_expr(x)
    if len(x.terms) == 1:
        (s, c), = x.terms.items()
        if len(s) == 1 and c == 1:
            return s[0]
    raise ValueError("expected a single creation or annihilation operator")


def acmt(a, b):
    """Anticommutator of two single fermionic operators, as a scalar."""
    a, b = _single_op(a), _single_op(b)
    if not (a.sp.is_fermion and b.sp.is_fermion):
        raise ValueError("acmt is defined for fermionic operators")
    return _acmt(a, b)


def cmt(a, b):
    """Commutator of two single bosonic operators, as a scalar."""
    a, b = _single_op(a), _single_op(b)
    if not (a.sp.is_boson and b.sp.is_boson):
        raise ValueError("cmt is defined for bosonic operators")
    return _cmt(a, b)


def isannihilation(x):
    """True if the operator annihilates the reference state (None if undecided)."""
    r = _single_op(x).role
    return None if r is None else r == 1


def iscreation(x):
    """True if the conjugate operator annihilates the reference state."""
    r = _single_op(x).role
    return None if r is None else r == 0


def _annihilates_reference(s):
    """True if the canonically ordered string s gives zero on the reference state.

    Operators of different statistics commute, so the rightmost fermionic
    and the rightmost bosonic operator can each be brought next to the state.
    """
    seen = set()
    for o in reversed(s):
        if o.sp.kind not in seen:
            seen.add(o.sp.kind)
            if o.role == 1:
                return True
            if len(seen) == len(_KINDRANK):
                break
    return False


def zeroonvac(x):
    """Drop the terms that vanish when applied to the reference state."""
    x = as_expr(x)
    return Expr._raw({s: c for s, c in x.terms.items()
                      if not _annihilates_reference(s)})
