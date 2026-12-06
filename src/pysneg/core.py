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

1. by kind: spin operators, Hubbard X-operators, bosons, Majorana fermions,
   (Dirac) fermions, bras and kets. Operators of different kinds commute,
   except that fermionic operators (fermions, Majorana fermions, X-operators
   that change the fermion parity) anticommute with each other;
2. for bosons and fermions, creation-like operators precede
   annihilation-like operators;
3. operators of the same kind are sorted by family name, then by the
   creation/annihilation index, then by the remaining indices (for spin and
   X-operators the site indices come first, so that the operators of one
   site are adjacent).

Products of spin operators of a declared size, of X-operators and of
Majorana operators on the same site are reduced when they are formed, and
adjacent bras and kets are contracted.

"Creation-like" refers to the reference state of the family: for the empty
band (``ordering=EMPTY``, the default) these are the operators ``c(CR, ...)``;
for the Fermi sea (``ordering=SEA``) they are ``c(CR, k, ...)`` with ``k > 0``
and ``c(AN, k, ...)`` with ``k < 0``.

Fermion and boson families declared with ``ordering=NONE`` are not reordered:
their products are kept as they are written, and no other operator of the
same statistics is moved past them. The reference state is the empty band.

Grassmann numbers (``sneggrassmanconstants``) are anticommuting constants.
They are stored as factors of the operator strings, to the left of all
operators.

``exp(X)`` is the exponential of an operator expression. It is evaluated if
:math:`X^2` is a scalar or X is nilpotent; otherwise it is an inert factor
of the operator strings, which is combined with other exponentials and
moved past operators by the Baker-Hausdorff relations where these give a
closed form. ``VACUUM`` stands for the reference state in a product.
"""

from __future__ import annotations

import enum
import functools
from fractions import Fraction

import sympy as sp
from sympy import S

__all__ = [
    "CR", "AN", "UP", "DO", "EMPTY", "SEA", "NONE", "OpType",
    "SpinIndex", "SPININDEXx", "SPININDEXy", "SPININDEXz", "SPININDEXp", "SPININDEXm",
    "Species", "Orbital", "Op", "Expr", "Label",
    "fermion", "spinless_fermion", "boson", "majorana", "spinoperator",
    "snegfermionoperators", "snegspinlessfermionoperators", "snegbosonoperators",
    "snegmajoranaoperators", "snegspinoperators", "snegxoperators",
    "snegrealconstants", "snegpositiveconstants", "snegintegerconstants",
    "snegcomplexconstants", "snegfreeindexes",
    "sneggrassmanconstants", "grassmanQ", "withordering",
    "exp", "snegSeries", "VACUUM",
    "SpinComponentIndex", "snegspincomponentindexes", "levicivita",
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
#: No automatic reordering; the reference state is the empty band.
NONE = "NONE"

class SpinIndex(enum.IntEnum):
    """Component of a spin operator, the last index of ``S(j..., t)``:
    x, y, z, + and - (the values 1, ..., 5 of SNEG)."""

    x = 1
    y = 2
    z = 3
    p = 4
    m = 5

    def __repr__(self):
        return "SPININDEX" + self.name

    __str__ = __repr__


SPININDEXx = SpinIndex.x
SPININDEXy = SpinIndex.y
SPININDEXz = SpinIndex.z
SPININDEXp = SpinIndex.p
SPININDEXm = SpinIndex.m

FERMION = "fermion"
BOSON = "boson"
MAJORANA = "majorana"
SPIN = "spin"
XOP = "xoperator"
KET = "ket"
SUM = "sum"
DD = "dd"
GRASSMANN = "grassmann"
EXP = "exp"
VAC = "vacuum"
#: Order of the kinds in a canonically ordered string. The marker of a
#: symbolic sum (SUM) is the first element of the strings of a summed term.
#: A normal-ordered product (DD) is not moved past other operators.
#: Grassmann numbers stand to the left of all operators.
_KINDRANK = {SUM: -2, GRASSMANN: -1, SPIN: 0, XOP: 1, BOSON: 2, MAJORANA: 3, FERMION: 4,
             KET: 5, DD: 6, EXP: 7, VAC: 8}
#: Kinds of factors that other operators are not moved past: normal-ordered
#: products, exponentials of operators and the placeholder of the reference
#: state.
_BARRIER = (DD, EXP, VAC)
_CANONICAL = (FERMION, BOSON)


def _rootsofunity(c):
    """Reduce sums of products of the phases exp(2 pi i p/N) with the
    cyclotomic polynomial, so that e.g. 1 + exp(2 pi i/3) + exp(4 pi i/3)
    vanishes. Such phases arise on finite periodic clusters."""
    if not c.has(sp.exp):
        return c

    def ratio(e):
        return sp.expand(e.args[0] / (sp.pi * sp.I))
    e = sp.expand(sp.expand_power_exp(c))
    roots = {u: ratio(u) for u in e.atoms(sp.exp)}
    roots = {u: r for u, r in roots.items() if r.is_Rational}
    if not roots:
        return c
    n = 2 * sp.ilcm(*[r.q for r in roots.values()], 1)
    z = sp.Dummy("z")
    e = e.xreplace({u: z**(int(r * n / 2) % n) for u, r in roots.items()})
    try:
        num, den = sp.fraction(sp.together(e))
        if den.has(z):
            return c
        red = sp.rem(sp.Poly(num, z), sp.Poly(sp.cyclotomic_poly(n, z), z))
    except sp.PolynomialError:
        return c
    red = red.as_expr() / den
    return sp.expand(red).replace(
        lambda u: u.is_Pow and u.base == z,
        lambda u: sp.exp(2 * sp.pi * sp.I * u.exp / n)).xreplace({z: sp.exp(2 * sp.pi * sp.I / n)})


class Label(sp.AtomicExpr):
    """A constant label, e.g. the sublattice "A" in ``c(CR, R, "A")``.

    String indices of operators are stored as labels. Different labels are
    different constants: ``KroneckerDelta`` of two labels, or of a label and
    a number, is evaluated, while the delta of a label and a symbolic index
    is kept.
    """

    __slots__ = ("name",)
    is_commutative = True
    is_number = False
    _op_priority = 11.0

    def __new__(cls, name):
        obj = sp.AtomicExpr.__new__(cls)
        obj.name = str(name)
        return obj

    def __getnewargs__(self):
        return (self.name,)

    def _hashable_content(self):
        return (self.name,)

    # KroneckerDelta(i, j) is evaluated by SymPy from the difference i - j:
    # the difference of two distinct constants is a non-zero constant.
    def __sub__(self, other):
        other = sp.sympify(other)
        if isinstance(other, Label):
            return S.Zero if other.name == self.name else S.One
        if other.is_number:
            return S.One
        return sp.Add(self, -other)

    def __rsub__(self, other):
        other = sp.sympify(other)
        if other.is_number:
            return S.NegativeOne
        return sp.Add(other, -self)

    def _sympystr(self, printer):
        return repr(self.name)

    _sympyrepr = _sympystr

    def _latex(self, printer):
        return r"\mathrm{%s}" % self.name


class SpinComponentIndex(sp.Symbol):
    """Symbolic Cartesian component of a spin operator, with the values
    1, 2, 3 (x, y, z); declared with :func:`snegspincomponentindexes`. A real
    symbol."""

    __slots__ = ()

    def __new__(cls, name):
        return sp.Symbol.__xnew__(cls, name, real=True)

    def __getnewargs_ex__(self):
        return ((self.name,), {})

    def __reduce_ex__(self, protocol):
        return (SpinComponentIndex, (self.name,))

    def _hashable_content(self):
        return super()._hashable_content() + ("spincomponent",)


def _signature(seq, key):
    """Sign of the permutation that sorts the sequence."""
    keys = [key(x) for x in seq]
    inv = sum(1 for i in range(len(keys)) for j in range(i + 1, len(keys))
                       if keys[i] > keys[j])
    return -1 if inv % 2 else 1


class levicivita(sp.Function):
    """``levicivita(a, b, c)``: the totally antisymmetric symbol
    :math:`\\varepsilon_{abc}` with indices 1, 2, 3 and
    :math:`\\varepsilon_{123} = 1`.

    Integer arguments are evaluated (0 if an argument is not 1, 2 or 3);
    symbolic arguments are sorted, with the sign of the permutation, and a
    repeated argument gives 0. The symbol is real.
    """

    nargs = 3
    is_real = True

    @classmethod
    def eval(cls, a, b, c):
        args = (a, b, c)
        if len(set(args)) < 3:
            return S.Zero
        if any(x.is_Integer and not 1 <= x <= 3 for x in args):
            return S.Zero

        def key(x):
            return (not x.is_number, sp.default_sort_key(x))
        if all(x.is_Integer for x in args):
            return sp.Integer(_signature(args, int))
        srt = sorted(args, key=key)
        if tuple(srt) != args:
            return _signature(args, key) * cls(*srt)
        return None


def _norm_index(x):
    """Normalise an operator index: integers to int, anything else to SymPy.
    None (an unspecified slot of a bra or ket) is kept, and so are the
    operators inside a normal-ordered product."""
    if x is None or isinstance(x, (Op, Expr)):
        return x  # Expr: the exponent of an operator exponential
    if isinstance(x, (list, tuple, sp.Tuple)):
        # vector label, e.g. the site (n1, n2) of a two-dimensional cluster
        return sp.Tuple(*[sp.sympify(i) for i in x])
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, int):
        return int(x)
    if isinstance(x, str):
        return Label(x)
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
    if x is None:
        return (-1, 0)
    if isinstance(x, int):
        return (0, x)
    if isinstance(x, Op):
        return (2, x.key)
    if isinstance(x, Expr):
        return (3, repr(x))
    if x.is_Rational:
        return (0, Fraction(int(x.p), int(x.q)))
    if x.is_Float:
        return (0, float(x))
    return (1, sp.default_sort_key(x))


def _delta(i, j):
    """Kronecker delta of two operator indices."""
    if isinstance(i, int) and isinstance(j, int):
        return S.One if i == j else S.Zero
    if isinstance(i, Label) or isinstance(j, Label):
        d = i - j
        return sp.KroneckerDelta(i, j) if d.is_zero is None else (S.One if d.is_zero else S.Zero)
    if isinstance(i, sp.Tuple) or isinstance(j, sp.Tuple):
        if not (isinstance(i, sp.Tuple) and isinstance(j, sp.Tuple) and len(i) == len(j)):
            return S.Zero
        return sp.Mul(*[sp.KroneckerDelta(a, b) for a, b in zip(i, j)])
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

    Other kinds of families: Majorana fermions, ``g(j...)`` is the operator;
    spin operators, ``S(j..., SPININDEXz)`` is the operator and ``S(j...)``
    the site; Hubbard X-operators, ``X(j..., a, b)`` is
    :math:`|a\\rangle\\langle b|` on the site j.
    """

    __slots__ = ("name", "kind", "spin", "spinless", "ordering", "size", "states",
                 "parities", "_id", "_hash")

    def __init__(self, name, kind, spin=sp.Rational(1, 2), spinless=False, ordering=EMPTY,
                 size=None, states=None, parities=None):
        if kind not in _KINDRANK:
            raise ValueError(f"unknown operator kind {kind!r}")
        if ordering not in (EMPTY, SEA, NONE):
            raise ValueError("ordering must be EMPTY, SEA or NONE")
        if kind != FERMION and ordering == SEA:
            raise ValueError("only fermionic operators support ordering=SEA")
        if kind not in _CANONICAL and ordering != EMPTY:
            raise ValueError("ordering=NONE is available for fermion and boson operators")
        self.name = str(name)
        self.kind = kind
        self.spin = sp.nsimplify(sp.sympify(spin)) if kind == FERMION else None
        self.spinless = bool(spinless)
        self.ordering = ordering
        #: Size s of the spin operators (None if not declared).
        self.size = None
        if kind == SPIN and size is not None:
            size = sp.nsimplify(sp.sympify(size))
            if size.is_number and not (size.is_positive and (2 * size).is_Integer):
                raise ValueError(f"the spin size {size} must be a positive half-integer "
                                 "or a symbolic expression")
            self.size = size
        #: Local states of X-operators and their fermion parities (0 or 1).
        self.states = self.parities = None
        if kind == XOP:
            states, parities = tuple(states), tuple(int(p) for p in parities)
            if (len(states) != len(parities) or len(set(states)) != len(states)
                    or not set(parities) <= {0, 1}):
                raise ValueError("the states and their parities (0 or 1) must be lists of "
                                 "equal length with distinct states")
            self.states, self.parities = states, parities
        self._id = (self.name, kind, str(self.spin), self.spinless, ordering,
                    str(self.size), repr((self.states, self.parities)))
        self._hash = hash(self._id)

    def __eq__(self, other):
        return isinstance(other, Species) and self._id == other._id

    def __hash__(self):
        return self._hash

    def __repr__(self):
        return self.name

    def __call__(self, *args):
        kind = self.kind
        if kind in _CANONICAL:
            if args and isinstance(args[0], OpType):
                return Expr._from_string((Op(self, args[0], args[1:]),))
            return Orbital(self, args)
        if kind == SPIN:
            if args and isinstance(args[-1], SpinIndex):
                return Expr._from_string((Op(self, 0, args[:-1] + (int(args[-1]),)),))
            if args and isinstance(args[-1], SpinComponentIndex):
                return Expr._from_string((Op(self, 0, args),))
            return Orbital(self, args)
        if kind == MAJORANA:
            return Expr._from_string((Op(self, 0, args),))
        if kind == XOP:
            if len(args) < 2:
                raise TypeError(f"{self.name}(j..., a, b) requires two state labels")
            return Expr._from_string(
                (Op(self, 0, args[:-2] + (self.state(args[-2]), self.state(args[-1]))),))
        raise TypeError(f"{self.name} is not an operator family")

    def state(self, label):
        """Position of a local state of X-operators in the list of states."""
        try:
            return self.states.index(label)
        except ValueError:
            raise ValueError(f"{label!r} is not one of the states "
                             f"{list(self.states)} of {self.name}") from None

    @property
    def is_fermion(self):
        return self.kind == FERMION

    @property
    def is_boson(self):
        return self.kind == BOSON

    @property
    def is_majorana(self):
        return self.kind == MAJORANA

    @property
    def is_spin(self):
        return self.kind == SPIN

    @property
    def is_xoperator(self):
        return self.kind == XOP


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
        """Operator on this orbital: ``c(1)(CR, UP)`` is ``c(CR, 1, UP)``;
        for a spin site, ``S(1)(SPININDEXz)`` is ``S(1, SPININDEXz)``."""
        if self.species.kind == SPIN and isinstance(t, SpinIndex) and not extra:
            return self.species(*self.idx, t)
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
    """A single operator: a creation or annihilation operator, a Majorana,
    spin or X-operator, a bra or a ket. Immutable and hashable.

    ``t`` is the creation/annihilation index of fermions and bosons; it
    distinguishes kets (0) from bras (1) and is 0 otherwise. ``idx`` holds
    the remaining indices; the last one is the component of a spin operator,
    the last two are the states of an X-operator. The indices of a
    normal-ordered product (kind DD) are the operators inside the double
    dots.
    """

    __slots__ = ("sp", "t", "idx", "role", "key", "_hash", "std", "auto")

    def __init__(self, species, t, idx=()):
        self.sp = species
        self.t = int(t)
        if self.t not in (0, 1):
            raise ValueError("the creation/annihilation index must be CR or AN")
        self.idx = tuple(_norm_index(i) for i in idx)
        self._hash = hash((species, self.t, self.idx))
        #: True for the canonical fermions and bosons.
        self.std = species.kind in _CANONICAL
        #: True if the operator is brought to the canonical order automatically.
        self.auto = self.std and species.ordering != NONE
        self.role = self._role() if self.std else None
        role = self.t if self.role is None else self.role
        self.key = (_KINDRANK[species.kind], role, species._id, self.t,
                    tuple(_index_key(i) for i in self.idx))

    def _role(self):
        """0 if the operator creates an excitation of the reference state,
        1 if it annihilates one, None if this cannot be decided."""
        if self.sp.ordering != SEA:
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
        kind = self.sp.kind
        if self.std or kind == KET or kind == GRASSMANN or kind == VAC:
            return Op(self.sp, 1 - self.t, self.idx)
        if kind == EXP:
            return Op(self.sp, 0, (self.idx[0].conj(),))
        if kind == SPIN:
            c = self.idx[-1]
            if c == 4 or c == 5:
                return Op(self.sp, 0, self.idx[:-1] + (9 - c,))
            return self
        if kind == XOP:
            return Op(self.sp, 0, self.idx[:-2] + (self.idx[-1], self.idx[-2]))
        if kind == DD:
            return Op(self.sp, 0, tuple(o.dagger() for o in reversed(self.idx)))
        return self  # Majorana operators; the marker of a sum

    @property
    def parity(self):
        """1 if the operator changes the fermion parity, else 0."""
        kind = self.sp.kind
        if kind == FERMION or kind == MAJORANA or kind == GRASSMANN:
            return 1
        if kind == XOP:
            p = self.sp.parities
            return (p[self.idx[-2]] + p[self.idx[-1]]) % 2
        if kind == DD:
            return sum(o.parity for o in self.idx) % 2
        return 0

    # The indices of an operator are handled as SymPy objects; these methods
    # let the operators inside a normal-ordered product take part.
    @property
    def free_symbols(self):
        syms = set()
        for i in self.idx:
            if i is not None and not isinstance(i, int):
                syms |= i.free_symbols
        return syms

    def _map_idx(self, method, args, kwargs):
        return Op(self.sp, self.t, tuple(
            i if i is None or isinstance(i, int) else getattr(i, method)(*args, **kwargs)
            for i in self.idx))

    def subs(self, *args, **kwargs):
        return self._map_idx("subs", args, kwargs)

    def xreplace(self, rule):
        return self._map_idx("xreplace", (rule,), {})

    def spin_index(self):
        """The spin index (last index) of a fermion with spin, else None."""
        if self.sp.kind == FERMION and not self.sp.spinless and self.idx:
            return self.idx[-1]
        return None

    def __repr__(self):
        kind = self.sp.kind
        if kind == SPIN:
            c = self.idx[-1]
            comp = repr(SpinIndex(c)) if isinstance(c, int) and 1 <= c <= 5 else str(c)
            return f"{self.sp.name}({', '.join(list(map(str, self.idx[:-1])) + [comp])})"
        if kind == XOP:
            st = self.sp.states
            return (f"{self.sp.name}("
                    + ", ".join(list(map(str, self.idx[:-2]))
                                + [repr(st[self.idx[-2]]), repr(st[self.idx[-1]])]) + ")")
        if kind == KET:
            return f"{'bra' if self.t else 'ket'}({', '.join(map(str, self.idx))})"
        if kind == MAJORANA or kind == SUM:
            return f"{self.sp.name}({', '.join(map(str, self.idx))})"
        if kind == DD:
            return f"dd({'*'.join(map(repr, self.idx))})"
        if kind == GRASSMANN or kind == VAC:
            return f"conj({self.sp.name})" if self.t else self.sp.name
        if kind == EXP:
            return f"exp({self.idx[0]!r})"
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
        if not op.std and op.sp.kind == DD:
            return _insert_dd(s, op)
        if not op.std and op.sp.kind == EXP:
            return _insert_exp(s, op)
        return {(op,): S.One}
    last = s[-1]
    if not (last.auto and op.auto):
        return _insert_general(s, op)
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


# --- operators other than canonical fermions and bosons -------------------------

def _site_delta(i1, i2):
    """Product of Kronecker deltas of two tuples of site indices."""
    if len(i1) != len(i2):
        return S.Zero
    res = S.One
    for i, j in zip(i1, i2):
        res = res * _delta(i, j)
        if res == 0:
            return S.Zero
    return res


# Commutators [S^a, S^b] of the components x, y, z, +, - (1, ..., 5) of a
# spin: a list of pairs (coefficient, component).
_SPINCMT = {
    (1, 2): [(sp.I, 3)], (2, 3): [(sp.I, 1)], (3, 1): [(sp.I, 2)],
    (2, 1): [(-sp.I, 3)], (3, 2): [(-sp.I, 1)], (1, 3): [(-sp.I, 2)],
    (3, 4): [(1, 4)], (3, 5): [(-1, 5)], (4, 3): [(-1, 4)], (5, 3): [(1, 5)],
    (4, 5): [(2, 3)], (5, 4): [(-2, 3)],
    (4, 1): [(1, 3)], (4, 2): [(sp.I, 3)], (5, 1): [(-1, 3)], (5, 2): [(sp.I, 3)],
    (1, 4): [(-1, 3)], (2, 4): [(-sp.I, 3)], (1, 5): [(1, 3)], (2, 5): [(-sp.I, 3)],
}


def _spin_cmt(a, b):
    """Commutator of two spin operators, {string: coefficient}."""
    if a.sp != b.sp:
        return {}
    d = _site_delta(a.idx[:-1], b.idx[:-1])
    if d == 0:
        return {}
    return {(Op(a.sp, 0, a.idx[:-1] + (c,)),): d * x
            for x, c in _SPINCMT.get((a.idx[-1], b.idx[-1]), ())}


def _spin_normal(size, comps):
    """True if the product of the components of one spin of a numerical
    size is in the normal form (S^z)^b (S^+)^a or (S^z)^b (S^-)^a with
    a + b <= 2s (spin 1/2: a single operator)."""
    if size == sp.Rational(1, 2):
        return len(comps) <= 1
    return (set(comps) <= {3, 4, 5} and not (4 in comps and 5 in comps)
            and list(comps) == sorted(comps) and len(comps) <= 2 * size)


@functools.lru_cache(maxsize=None)
def _spin_reduction(size, comps):
    """Normal form of the product of the components ``comps`` of a spin of
    numerical size: pairs (coefficient, components).

    The matrix element <m + q| M |m> of the product M determines the
    polynomial p in p(S^z) (S^+)^q, q >= 0, at the 2s + 1 - q points m + q
    (similarly for S^-), so that p follows by interpolation. For spin 1/2,
    products of Cartesian components stay Cartesian (Pauli algebra).
    """
    from .ops import spinmatrixM, spinmatrixP, spinmatrixX, spinmatrixY, spinmatrixZ
    mats = {1: spinmatrixX, 2: spinmatrixY, 3: spinmatrixZ, 4: spinmatrixP, 5: spinmatrixM}
    dim = int(2 * size) + 1
    m = sp.eye(dim)
    for c in comps:
        m = m * sp.Matrix(mats[c](size))
    if size == sp.Rational(1, 2) and set(comps) <= {1, 2, 3}:
        terms = [(m.trace() / 2, ())]
        terms += [(2 * (m * sp.Matrix(mats[t](size))).trace(), (t,)) for t in (1, 2, 3)]
        return tuple((sp.nsimplify(c), t) for c, t in terms if c != 0)
    z = sp.Dummy("z")
    cas = size * (size + 1)

    def mm(mf, mi):
        return m[int(size - mf), int(size - mi)]

    terms = []
    for q in range(-int(2 * size), int(2 * size) + 1):
        a = abs(q)
        pts = []
        for n in range(dim - a):
            if q >= 0:
                mi = -size + n
                norm = sp.Mul(*[sp.sqrt(cas - (mi + k) * (mi + k + 1)) for k in range(a)])
                pts.append((mi + q, sp.simplify(mm(mi + q, mi) / norm)))
            else:
                mi = -size + a + n
                norm = sp.Mul(*[sp.sqrt(cas - (mi - k) * (mi - k - 1)) for k in range(a)])
                pts.append((mi - a, sp.simplify(mm(mi - a, mi) / norm)))
        if all(y == 0 for _, y in pts):
            continue
        poly = sp.Poly(sp.interpolate(pts, z), z)
        for (b,), coef in poly.terms():
            terms.append((sp.nsimplify(coef), (3,) * b + ((4 if q >= 0 else 5),) * a))
    return tuple(terms)


def _merge_spin(s, op):
    """Reduction of products of spin operators of a declared size on one site."""
    last = s[-1]
    size = op.sp.size
    site = op.idx[:-1]
    if size is None or last.sp != op.sp or last.idx[:-1] != site:
        return None
    if not (isinstance(last.idx[-1], int) and isinstance(op.idx[-1], int)):
        return None  # symbolic components
    if size.is_number:
        n = 1
        while (n < len(s) and s[-n - 1].sp == op.sp and s[-n - 1].idx[:-1] == site
               and isinstance(s[-n - 1].idx[-1], int)):
            n += 1
        comps = tuple(o.idx[-1] for o in s[-n:]) + (op.idx[-1],)
        if _spin_normal(size, comps):
            return None
        head = s[:-n]
        return {head + tuple(Op(op.sp, 0, site + (c,)) for c in new): coef
                for coef, new in _spin_reduction(size, comps)}
    rest = s[:-1]
    cl, co = last.idx[-1], op.idx[-1]
    if cl <= 2 or co <= 2:
        # Cartesian components in same-site products are written with S^+-.
        def pm(c):
            if c == 1:
                return [(sp.Rational(1, 2), 4), (sp.Rational(1, 2), 5)]
            if c == 2:
                return [(-sp.I / 2, 4), (sp.I / 2, 5)]
            return [(S.One, c)]
        res = {}
        for x1, c1 in pm(cl):
            for x2, c2 in pm(co):
                pair = (Op(op.sp, 0, site + (c1,)), Op(op.sp, 0, site + (c2,)))
                for u, d in _product(rest, pair).items():
                    _accumulate(res, u, x1 * x2 * d)
        return res
    if (cl, co) == (4, 5):
        # S^+ S^- = s(s+1) - (S^z)^2 + S^z
        sz = Op(op.sp, 0, site + (3,))
        res = {rest: size * (size + 1)}
        for u, d in _product(rest, (sz, sz)).items():
            _accumulate(res, u, -d)
        for u, d in _insert(rest, sz).items():
            _accumulate(res, u, d)
        return res
    return None


def _merge_x(s, op):
    """X^ab X^cd = delta_bc X^ad on the same site."""
    last = s[-1]
    if last.sp != op.sp or last.idx[:-2] != op.idx[:-2]:
        return None
    if last.idx[-1] != op.idx[-2]:
        return {}
    return _insert(s[:-1], Op(op.sp, 0, op.idx[:-2] + (last.idx[-2], op.idx[-1])))


def _merge_majorana(s, op):
    return {s[:-1]: sp.Rational(1, 2)} if s[-1] == op else None


def _pairpattern(i1, i2):
    """True if the slots of two bras or kets are specified in the same positions."""
    return len(i1) == len(i2) and all((a is None) == (b is None) for a, b in zip(i1, i2))


def _compatible(i1, i2):
    """True if no slot is specified in both lists."""
    return len(i1) == len(i2) and all(a is None or b is None for a, b in zip(i1, i2))


def _combine(i1, i2):
    return tuple(b if a is None else a for a, b in zip(i1, i2))


#: User-defined scalar products of bras and kets; see addbraketrule.
_BRAKETRULES = []


def _braket_value(bidx, kidx):
    """Scalar product <b|k> of a bra and a ket whose slots are specified in
    the same positions: the first user-defined rule that applies, else the
    product of the Kronecker deltas of the specified slots."""
    if _BRAKETRULES:
        # String labels are passed to the rules as strings, integers as
        # SymPy integers (exact arithmetic in the rules).
        def slot(i):
            if isinstance(i, Label):
                return i.name
            return sp.Integer(i) if isinstance(i, int) else i
        b = tuple(slot(i) for i in bidx)
        k = tuple(slot(i) for i in kidx)
        for rule in _BRAKETRULES:
            v = rule(b, k)
            if v is not None:
                return _sympify_scalar(v)
    d = S.One
    for a, b in zip(bidx, kidx):
        if a is not None:
            d = d * _delta(a, b)
    return d


def _merge_ket(s, op):
    """Contraction <b|k>, direct products |k1>|k2> and <b1|<b2|, and tensor
    products |k1><b1| |k2><b2| of operators that act on different slots."""
    last, rest = s[-1], s[:-1]
    if last.t == 1 and op.t == 0:
        if not _pairpattern(last.idx, op.idx):
            return None
        d = _braket_value(last.idx, op.idx)
        return {} if d == 0 else {rest: d}
    if last.t == op.t:
        if not _compatible(last.idx, op.idx):
            return None
        return _insert(rest, Op(op.sp, op.t, _combine(last.idx, op.idx)))
    if len(rest) >= 2:
        k1, b1 = rest[-2], rest[-1]
        if (k1.sp.kind == KET and b1.sp.kind == KET and k1.t == 0 and b1.t == 1
                and _pairpattern(k1.idx, b1.idx) and _pairpattern(last.idx, op.idx)
                and _compatible(k1.idx, last.idx)):
            ket = Op(op.sp, 0, _combine(k1.idx, last.idx))
            bra = Op(op.sp, 1, _combine(b1.idx, op.idx))
            return _product(rest[:-2], (ket, bra))
    return None


def _merge_sum(s, op):
    bound = s[-1].idx + op.idx
    if len(set(bound)) != len(bound):
        raise ValueError(f"overlapping summation indexes {s[-1].idx} and {op.idx}")
    return {s[:-1] + (Op(op.sp, 0, sorted(bound, key=_index_key)),): S.One}


def _merge_grassmann(s, op):
    return {} if s[-1] == op else None  # the square of a Grassmann number is zero


_MERGE = {SPIN: _merge_spin, XOP: _merge_x, MAJORANA: _merge_majorana, KET: _merge_ket,
          GRASSMANN: _merge_grassmann,
          SUM: _merge_sum}


def _exchange(a, b):
    """The rule a b = sign * b a + C for two operators that are not both
    canonical fermions or bosons; C is returned as {string: coefficient}."""
    ka = a.sp.kind
    if ka == b.sp.kind:
        if ka == MAJORANA:
            d = _site_delta(a.idx, b.idx) if a.sp == b.sp else S.Zero
            return -1, ({} if d == 0 else {(): d})
        if ka == SPIN:
            return 1, _spin_cmt(a, b)
        if ka == XOP:
            sign = -1 if a.parity and b.parity else 1
            if a.sp != b.sp:
                return sign, {}
            d = _site_delta(a.idx[:-2], b.idx[:-2])
            con = {}
            if d != 0:
                site = a.idx[:-2]
                if a.idx[-1] == b.idx[-2]:
                    _accumulate(con, (Op(a.sp, 0, site + (a.idx[-2], b.idx[-1])),), d)
                if b.idx[-1] == a.idx[-2]:
                    _accumulate(con, (Op(a.sp, 0, site + (b.idx[-2], a.idx[-1])),), -sign * d)
            return sign, con
    return (-1 if a.parity and b.parity else 1), {}


def _insert_general(s, op):
    """As :func:`_insert`, if the operator or the last operator of the
    string is not a canonical fermion or boson."""
    last = s[-1]
    kl, ko = last.sp.kind, op.sp.kind
    if ko == DD:
        return _insert_dd(s, op)
    if ko == EXP:
        return _insert_exp(s, op)
    if ko == VAC:
        return _insert_vac(s, op)
    if kl in _BARRIER and ko != SUM and not (
            ko == GRASSMANN and (kl != EXP or _even(last.idx[0]))):
        if kl == VAC and last.t == 1 and op.std and op.role == 0:
            return {}  # <0| c^dag = 0
        return {s + (op,): S.One}
    if kl == ko and kl in _CANONICAL:
        # One of the two operators belongs to a family without automatic
        # ordering (NONE): no exchange. The Pauli principle still holds.
        if kl == FERMION and last == op:
            return {}
        return {s + (op,): S.One}
    if kl == ko:
        merged = _MERGE[kl](s, op)
        if merged is not None:
            return merged
        if kl == KET or not last.key > op.key:
            return {s + (op,): S.One}
        if (kl == SPIN and last.sp == op.sp
                and not (isinstance(last.idx[-1], int) and isinstance(op.idx[-1], int))
                and _site_delta(last.idx[:-1], op.idx[:-1]) != 0):
            # Spin operators with symbolic components on a common site are
            # kept in the given order; see komutator.
            return {s + (op,): S.One}
    elif _KINDRANK[kl] < _KINDRANK[ko]:
        return {s + (op,): S.One}
    rest = s[:-1]
    sign, con = _exchange(last, op)
    res = {}
    for t, c in _insert(rest, op).items():
        for u, d in _insert(t, last).items():
            _accumulate(res, u, sign * c * d)
    for cs, cc in con.items():
        for u, d in _product(rest, cs).items():
            _accumulate(res, u, cc * d)
    return res


def _insert_dd(s, op):
    """Append a normal-ordered product to a string. Inside the double dots
    the operators commute or anticommute without contraction terms; they are
    brought to the canonical order, nested double dots are removed, and a
    repeated fermion operator gives zero. An empty product is 1."""
    inner = []
    for o in op.idx:
        if o.sp.kind == DD:
            inner.extend(o.idx)
        elif o.std:
            inner.append(o)
        else:
            raise ValueError("normal-ordered products are defined for fermion and boson "
                             f"operators; got {o!r}")
    sign = 1
    out = []
    for o in inner:
        n = len(out)
        fermion = o.sp.kind == FERMION
        while n > 0 and out[n - 1].key > o.key:
            n -= 1
            if fermion and out[n].sp.kind == FERMION:
                sign = -sign
        if fermion and n > 0 and out[n - 1] == o:
            return {}
        out.insert(n, o)
    if not out:
        return {s: S.One}
    return {s + (Op(op.sp, 0, out),): sp.Integer(sign)}


def _even(x):
    """True if every term of the expression conserves the fermion parity."""
    return all(sum(o.parity for o in s) % 2 == 0 for s in x.terms)


def _iszero(x):
    return x.is_zero or x.simplify().is_zero


def _ratio(a, b):
    """The scalar kappa with a = kappa*b, or None."""
    if a.is_zero or b.is_zero or set(a.terms) != set(b.terms):
        return None
    key = next(iter(b.terms))
    kappa = sp.simplify(a.terms[key] / b.terms[key])
    if all(sp.simplify(a.terms[k] - kappa * b.terms[k]) == 0 for k in b.terms):
        return kappa
    return None


def _sqrt(t):
    """A square root of t. It is used in even functions of the root, so
    that the choice of the branch does not matter."""
    return sp.powdenest(sp.sqrt(sp.factor(t)), force=True)


def _split_reference(x, bra=False):
    """x = C + A, where A holds the terms that annihilate the reference
    state |0>. With ``bra``, C holds the terms with <0|C = 0 instead."""
    part = {}
    for s, c in x.terms.items():
        if bra:
            hit = all(_annihilates_reference(u)
                      for u in _normal_order(tuple(o.dagger() for o in reversed(s))))
        else:
            hit = _annihilates_reference(s)
        if hit:
            part[s] = c
    part = Expr._raw(part)
    rest = x - part
    return (part, rest) if bra else (rest, part)


def _mul_string(head, x):
    """Canonical form of (operator string) * (expression): {string: coefficient}."""
    res = {}
    for t, c in x.terms.items():
        for u, d in _product(head, t).items():
            _accumulate(res, u, c * d)
    return res


def _mul_string_after(head, op, x):
    """Canonical form of head * op * x."""
    res = {}
    for t, c in _insert(head, op).items():
        for u, d in _mul_string(t, x).items():
            _accumulate(res, u, c * d)
    return res


@functools.lru_cache(maxsize=1 << 12)
def _exp_expr(x):
    """The exponential of an operator expression: evaluated if x is a scalar,
    nilpotent (products of Grassmann numbers) or has a scalar square, else
    an inert factor."""
    x = x.expand()
    a = x.terms.get((), S.Zero)
    if a != 0:
        return _exp_expr(x - a) * sp.exp(a)
    if x.is_zero:
        return Expr(1)
    if all(any(o.sp.kind == GRASSMANN for o in s) for s in x.terms):
        res = term = Expr(1)
        n = 0
        while not term.is_zero:
            n += 1
            term = term * x / n
            res = res + term
        return res
    x2 = x * x
    if not x2.is_scalar:
        x2 = x2.simplify()
    if x2.is_scalar:
        t = sp.simplify(x2.scalar_part())
        if t == 0:
            return 1 + x
        r = _sqrt(t)
        return sp.cosh(r) + x * (sp.sinh(r) / r)
    return Expr._raw({(Op(_EXP, 0, (x,)),): S.One})


def _exp_merge(y, x):
    """e^y e^x as one exponential, if [y, x] vanishes or commutes with x and y."""
    k = (y * x - x * y).simplify()
    if k.is_zero:
        return _exp_expr(y + x)
    if _iszero(y * k - k * y) and _iszero(x * k - k * x):
        return _exp_expr(y + x + k / 2)
    return None


def _exp_sandwich(y, b, maxorder=12):
    """e^y b e^(-y) = sum_k ad_y^k(b)/k!, if the series ends or if
    ad_y(b) or ad_y^2(b) is proportional to b; else None."""
    k1 = (y * b - b * y).simplify()
    if k1.is_zero:
        return b
    kappa = _ratio(k1, b)
    if kappa is not None:
        return b * sp.exp(kappa)
    k2 = (y * k1 - k1 * y).simplify()
    if k2.is_zero:
        return b + k1
    kappa = _ratio(k2, b)
    if kappa is not None:
        r = _sqrt(kappa)
        return b * sp.cosh(r) + k1 * (sp.sinh(r) / r)
    total, term = b + k1 + k2 / 2, k2 / 2
    for n in range(3, maxorder + 1):
        term = ((y * term - term * y) / n).simplify()
        if term.is_zero:
            return total
        total = total + term
    return None


def _insert_exp(s, op):
    """Append an operator exponential e^X to a string.

    Rules, in this order: e^Y e^X is combined if [Y, X] vanishes or is
    central; e^Y B e^(-Y) is evaluated if the commutator series closes; the
    exponential is moved to the left of the operators B with which it
    commutes, or for which [X, [X, B]] = 0, B e^X = e^X (B - [X, B]);
    e^Y B e^(-Y) = B e^(-2Y) if B anticommutes with Y, and
    (B + {Y, B}) e^(-2Y) if {Y, {Y, B}} = 0.

    Next to the reference state, <0| B e^(C+A) =
    e^([A,C]/2) <0| (e^(-C) B e^C) e^A if <0|C = 0, [A, C] is a scalar and
    the commutator series of e^(-C) B e^C closes.
    """
    x = op.idx[0]
    e = _exp_expr(x)
    if e.terms != {(op,): S.One}:
        return _mul_string(s, e)  # evaluated, or the exponent is brought to a normal form
    if not s:
        return {(op,): S.One}
    n0 = 0
    while n0 < len(s) and s[n0].sp.kind in (SUM, GRASSMANN):
        n0 += 1
    i = len(s) - 1
    while i >= n0 and s[i].sp.kind not in _BARRIER:
        i -= 1
    j0 = i + 1
    run = s[j0:]
    if i >= n0 and s[i].sp.kind == VAC and s[i].t == 1:
        cpart, apart = _split_reference(x, bra=True)
        if not cpart.is_zero:
            k = (apart * cpart - cpart * apart).simplify()
            if k.is_scalar:
                sw = _exp_sandwich(-cpart, Expr._raw({run: S.One})) if run else Expr(1)
                if sw is not None:
                    return _mul_string(
                        s[:j0], sw * _exp_expr(apart) * sp.exp(k.scalar_part() / 2))
    y = s[i].idx[0] if i >= n0 and s[i].sp.kind == EXP else None
    sandwich = y is not None and bool(run) and (x + y).is_zero
    if y is not None and not run:
        r = _exp_merge(y, x)
        if r is not None:
            return _mul_string(s[:i], r)
    elif sandwich:
        r = _exp_sandwich(y, Expr._raw({run: S.One}))
        if r is not None:
            return _mul_string(s[:i], r)
    # move the exponential to the left
    coms = {}
    for j in range(j0, len(s)):
        b = Expr._raw({s[j:]: S.One})
        coms[j] = k = (x * b - b * x).simplify()
        if k.is_zero:
            return _mul_string_after(s[:j], op, b)
    for j in range(j0, len(s)):
        k = coms[j]
        if _iszero(x * k - k * x):
            return _mul_string_after(s[:j], op, Expr._raw({s[j:]: S.One}) - k)
    if sandwich:
        b = Expr._raw({run: S.One})
        a = (y * b + b * y).simplify()
        if a.is_zero:
            return _mul_string(s[:i], b * _exp_expr(-2 * y))
        if _iszero(y * a + a * y):
            return _mul_string(s[:i], (b + a) * _exp_expr(-2 * y))
    return {s + (op,): S.One}


def _insert_vac(s, op):
    """Append the placeholder of the reference state, |0> or <0|.

    X|0> vanishes if the operator string X annihilates the reference state,
    <0|X|0> is the expectation value, and e^(C+A) B|0> =
    e^([A,C]/2) e^C (e^A B e^(-A))|0> if A annihilates the reference state,
    [A, C] is a scalar and the commutator series of e^A B e^(-A) closes.
    """
    if op.t == 1 or not s:
        return {s + (op,): S.One}
    i = len(s) - 1
    while i >= 0 and s[i].std:
        i -= 1
    run = s[i + 1:]
    if i >= 0 and s[i].sp.kind == VAC and s[i].t == 1:
        from .vev import _vev_string
        v = _vev_string(run)
        return {} if v == 0 else {s[:i]: v}
    if run and _annihilates_reference(run):
        return {}
    if i >= 0 and s[i].sp.kind == EXP:
        cpart, apart = _split_reference(s[i].idx[0])
        if not apart.is_zero:
            k = (apart * cpart - cpart * apart).simplify()
            if k.is_scalar:
                sw = _exp_sandwich(apart, Expr._raw({run: S.One})) if run else Expr(1)
                if sw is not None:
                    res = {}
                    for t, c in _mul_string(
                            s[:i], _exp_expr(cpart) * sw * sp.exp(k.scalar_part() / 2)).items():
                        for u, d in _insert(t, op).items():
                            _accumulate(res, u, c * d)
                    return res
    return {s + (op,): S.One}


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
            term = set(c.free_symbols)
            for o in s[1:] if s and s[0].sp.kind == SUM else s:
                for i in o.idx:
                    if i is not None and not isinstance(i, int):
                        term |= i.free_symbols
            if s and s[0].sp.kind == SUM:
                term -= set(s[0].idx)  # summation indices
            syms |= term
        return syms

    def _summed(self):
        """True if the expression contains symbolic sums."""
        return any(s and s[0].sp.kind == SUM for s in self.terms)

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
        return self.map_coeffs(lambda c: sp.simplify(_rootsofunity(c), **kwargs))

    def expand(self, **kwargs):
        return self.map_coeffs(lambda c: sp.expand(c, **kwargs))

    def factor(self, **kwargs):
        return self.map_coeffs(lambda c: sp.factor(c, **kwargs))

    def subs(self, *args, **kwargs):
        """Substitute in coefficients and in operator indices."""
        res = Expr._raw({})
        for s, c in self.terms.items():
            if s and s[0].sp.kind == SUM:
                from .sums import _subs_term
                term = {}
                _subs_term(term, s, c, args, kwargs)
                res = res + Expr._raw(term)
                continue
            c2 = sp.sympify(c).subs(*args, **kwargs)
            ops = tuple(
                Op(o.sp, o.t, tuple(i if i is None or isinstance(i, int)
                                    else i.subs(*args, **kwargs) for i in o.idx))
                for o in s)
            res = res + Expr._from_string(ops, c2)
        return res

    def xreplace(self, rule):
        """Replace symbols in coefficients and in operator indices. The
        summation indices of symbolic sums are not replaced."""
        res = Expr._raw({})
        for s, c in self.terms.items():
            if s and s[0].sp.kind == SUM:
                free = {k: v for k, v in rule.items() if k not in s[0].idx}
                res = res + Expr._raw({s: c}).subs(free, simultaneous=True)
                continue
            res = res + Expr._from_string(tuple(o.xreplace(rule) for o in s),
                                          sp.sympify(c).xreplace(rule))
        return res

    def equals(self, other):
        """True if self - other vanishes after simplifying the coefficients."""
        return (self - other).simplify().is_zero

    def conj(self):
        """Hermitian conjugate."""
        res = {}
        for s, c in self.terms.items():
            if s and s[0].sp.kind == SUM:
                from .sums import _conj_term
                _conj_term(res, s, c)
                continue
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
            if not c.is_number and self._summed():
                # the scalar can contain the name of a summation index
                return self * Expr(c)
            return Expr._raw({s: v * c for s, v in self.terms.items()})
        res = {}
        if self._summed() or other._summed():
            from .sums import _mul_terms
            for s1, c1 in self.terms.items():
                for s2, c2 in other.terms.items():
                    _mul_terms(res, s1, c1, s2, c2)
            return Expr._raw(res)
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
            if s and s[0].sp.kind == SUM:
                parts.append(f"sum({Expr._raw({s[1:]: c})!r}, "
                             f"[{', '.join(map(str, s[0].idx))}])")
                continue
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


def boson(name, ordering=EMPTY):
    """Declare a family of bosonic operators ``name(CR|AN, j...)``. With
    ``ordering=NONE`` the products are not reordered."""
    return Species(name, BOSON, ordering=ordering)


def majorana(name):
    """Declare a family of Majorana fermions ``name(j...)``: Hermitian
    operators with :math:`\\{\\gamma_i, \\gamma_j\\} = \\delta_{ij}`, so that
    :math:`\\gamma_i^2 = 1/2`."""
    return Species(name, MAJORANA)


def spinoperator(name, size=None):
    """Declare a family of spin operators ``name(j..., t)`` with the
    component ``t`` = ``SPININDEXx``, ``SPININDEXy``, ``SPININDEXz``,
    ``SPININDEXp`` or ``SPININDEXm`` as the last index; ``name(j...)`` is the
    site.

    Without ``size`` the operators obey the su(2) algebra in an unspecified
    representation. With the spin ``size`` s (a positive half-integer or a
    symbol), products of operators on the same site are reduced to the
    normal form :math:`\\sum p(S^z) (S^\\pm)^a` (Pauli algebra in x, y, z for
    s = 1/2). Spin operators commute with all other operators.
    """
    return Species(name, SPIN, size=size)


def _names(args):
    names = []
    for a in args:
        names.extend(str(a).replace(",", " ").split())
    return names


def _declare(args, make):
    objs = tuple(make(n) for n in _names(args))
    return objs[0] if len(objs) == 1 else objs


def snegfermionoperators(*names, spin=sp.Rational(1, 2), ordering=EMPTY):
    """``c, d = snegfermionoperators("c", "d")`` declares fermionic families.

    >>> c, d = snegfermionoperators("c d")
    >>> c(AN, 1, UP) * c(CR, 1, UP)
    1 - c(CR, 1, UP)*c(AN, 1, UP)
    >>> c(CR, 1, UP) * d(CR, 1, UP) + d(CR, 1, UP) * c(CR, 1, UP)
    0
    """
    return _declare(names, lambda n: fermion(n, spin=spin, ordering=ordering))


def snegspinlessfermionoperators(*names, ordering=EMPTY):
    """``f, g = snegspinlessfermionoperators("f g")`` declares families of
    spinless fermions ``f(CR|AN, j...)``; see :func:`spinless_fermion`.

    >>> f = snegspinlessfermionoperators("f")
    >>> antikomutator(f(AN, 1), f(CR, 1)), number(f(1))
    (1, f(CR, 1)*f(AN, 1))
    """
    return _declare(names, lambda n: spinless_fermion(n, ordering=ordering))


def snegbosonoperators(*names, ordering=EMPTY):
    """``a, b = snegbosonoperators("a b")`` declares families of bosonic
    operators ``a(CR|AN, j...)``; see :func:`boson`.

    >>> a = snegbosonoperators("a")
    >>> komutator(a(AN), a(CR)), a(AN) * a(CR)
    (1, 1 + a(CR)*a(AN))
    """
    return _declare(names, lambda n: boson(n, ordering=ordering))


def sneggrassmanconstants(*names):
    """``z, w = sneggrassmanconstants("z w")`` declares Grassmann numbers:
    anticommuting constants, ``z*w == -w*z`` and ``z*z == 0``.

    They anticommute with fermionic operators (fermions, Majorana operators,
    X-operators that change the fermion parity) and commute with all other
    operators; in products they are moved to the left of the operators. The
    conjugate ``conj(z)`` is an independent generator of the algebra, with
    ``conj(z*w) == conj(w)*conj(z)``.
    """
    return _declare(names, lambda n: Expr._from_string((Op(Species(n, GRASSMANN), 0, ()),)))


def _require_auto(what, *exprs):
    """Reject operators without automatic ordering in functions that read
    the structure of canonically ordered products."""
    for x in exprs:
        if not isinstance(x, Expr):
            continue
        for s in x.terms:
            for o in s:
                if o.std and not o.auto:
                    raise ValueError(
                        f"{what} requires operators with automatic ordering; "
                        f"{o.sp.name} is declared with ordering=NONE (see withordering)")


def grassmanQ(x):
    """True if x is a Grassmann number, ``z`` or ``conj(z)``."""
    if not isinstance(x, Expr) or len(x.terms) != 1:
        return False
    (s, c), = x.terms.items()
    return len(s) == 1 and c == 1 and s[0].sp.kind == GRASSMANN


_EXP = Species("exp", EXP)
_VAC = Species("VACUUM", VAC)

#: Placeholder for the reference state ``|0>`` in operator products;
#: ``conj(VACUUM)`` is ``<0|``.
VACUUM = Expr._raw({(Op(_VAC, 0, ()),): S.One})


def exp(x):
    """Exponential function of a scalar or of an operator expression.

    For an operator expression X the result is evaluated if X is nilpotent
    (products of Grassmann numbers) or if :math:`X^2 = t` is a scalar,
    :math:`e^X = \\cosh\\sqrt t + X \\sinh\\sqrt t/\\sqrt t`, as for the
    operators of a spin 1/2. Otherwise ``exp(X)`` is an inert factor of the
    operator products, with these rules (Baker-Hausdorff relations):

    * :math:`e^Y e^X = e^{Y+X}` if :math:`[Y, X] = 0`, and
      :math:`e^{Y+X+[Y,X]/2}` if :math:`[Y, X]` commutes with X and Y;
    * :math:`e^Y B e^{-Y} = \\sum_k \\mathrm{ad}_Y^k B/k!` if the series
      ends, or if :math:`[Y, B]` or :math:`[Y, [Y, B]]` is proportional to
      B; B is the product of the operators between the exponentials;
    * the exponential is moved to the left of operators B with
      :math:`[X, B] = 0`, and :math:`B e^X = e^X (B - [X, B])` if
      :math:`[X, [X, B]] = 0`;
    * :math:`e^Y B e^{-Y} = B e^{-2Y}` if :math:`\\{Y, B\\} = 0`, and
      :math:`(B + \\{Y, B\\}) e^{-2Y}` if :math:`\\{Y, \\{Y, B\\}\\} = 0`.

    Other operators are not moved past an exponential. Use
    :func:`snegSeries` for the power series. Exponentials have no matrix
    representation and no expectation value in this package.
    """
    if isinstance(x, (list, tuple)):
        return type(x)(exp(i) for i in x)
    if isinstance(x, Expr):
        return _exp_expr(x)
    return sp.exp(x)


def _replace_exp(x, f):
    """Replace every inert exponential exp(X) in x by f(X)."""
    res = Expr(0)
    for s, c in as_expr(x).terms.items():
        if not any(o.sp.kind == EXP for o in s):
            res = res + Expr._raw({s: c})
            continue
        marker, ops = (s[:1], s[1:]) if s[0].sp.kind == SUM else ((), s)
        term = Expr(1)
        for o in ops:
            term = term * (as_expr(f(o.idx[0])) if o.sp.kind == EXP else Expr._raw({(o,): S.One}))
        term = term * c
        if marker:
            from .sums import sum as symsum
            term = symsum(term, *marker[0].idx)
        res = res + term
    return res


def snegSeries(f, x=None, n=5):
    """Power series of a function of an operator expression.

    ``snegSeries(f, X, n)`` is the Taylor series of the scalar function f
    around 0 to order n (default 5), with the powers of the operator
    expression X, e.g. ``snegSeries(sympy.cos, X, 4)``.
    ``snegSeries(expr, n)`` replaces the exponentials ``exp(X)`` in an
    operator expression by their series to order n.
    """
    if isinstance(f, Expr):
        order = n if x is None else x
        return _replace_exp(f, lambda X: snegSeries(exp, X, order))
    u = sp.Dummy("u")
    ser = sp.series(f(u), u, 0, n + 1).removeO()
    x = as_expr(x)
    res, power = Expr(0), Expr(1)
    for k in range(n + 1):
        ck = ser.coeff(u, k)
        if ck != 0:
            res = res + ck * power
        if k < n:
            power = power * x
    return res


def _reorder_op(o, ordering):
    """The operator o with the families of ordering NONE replaced by
    families of the same name with the given ordering."""
    if o.sp.kind == DD:
        return Op(o.sp, 0, tuple(_reorder_op(i, ordering) for i in o.idx))
    if o.sp.kind == EXP:
        return Op(o.sp, 0, (withordering(o.idx[0], ordering),))
    if not o.std or o.sp.ordering != NONE:
        return o
    spc = Species(o.sp.name, o.sp.kind, spin=o.sp.spin if o.sp.kind == FERMION else 0,
                  spinless=o.sp.spinless, ordering=ordering)
    return Op(spc, o.t, o.idx)


def withordering(x, ordering=EMPTY):
    """Write the operators of the families declared with ``ordering=NONE``
    as operators of families with the same names and the given ordering,
    ``EMPTY`` (default) or ``SEA``, and bring the products to the canonical
    order.

    Products of operators without automatic ordering are kept as written,
    so that equal operators can have different forms. The result of
    ``withordering`` is unique: two expressions x and y are equal as
    operators if ``withordering(x) == withordering(y)``. The new families
    are equal to those declared by ``fermion(name)`` or ``boson(name)``.
    """
    if isinstance(x, (list, tuple)):
        return type(x)(withordering(i, ordering) for i in x)
    if ordering == NONE:
        raise ValueError("the ordering must be EMPTY or SEA")
    x = as_expr(x)
    res = Expr(0)
    for s, c in x.terms.items():
        if not any(o.sp.kind in (DD, EXP) or (o.std and o.sp.ordering == NONE) for o in s):
            res = res + Expr._raw({s: c})
            continue
        marker, ops = (s[:1], s[1:]) if s[0].sp.kind == SUM else ((), s)
        term = Expr._raw(dict(_normal_order(tuple(_reorder_op(o, ordering) for o in ops)))) * c
        if marker:
            from .sums import sum as symsum
            term = symsum(term, *marker[0].idx)
        res = res + term
    return res


def snegmajoranaoperators(*names):
    """``g = snegmajoranaoperators("g")`` declares families of Majorana
    fermions ``g(j...)``; see :func:`majorana`.

    >>> g = snegmajoranaoperators("g")
    >>> g(1) * g(1), g(2) * g(1), conj(g(1))
    (1/2, -g(1)*g(2), g(1))
    """
    return _declare(names, majorana)


def snegspinoperators(*names, size=None):
    """``S, T = snegspinoperators("S T", size=1)`` declares spin operators;
    see :func:`spinoperator`.

    >>> S = snegspinoperators("S", size=Rational(1, 2))
    >>> S(1, SPININDEXx) * S(1, SPININDEXy), komutator(S(1, SPININDEXz), S(2, SPININDEXz))
    (I/2*S(1, SPININDEXz), 0)
    """
    return _declare(names, lambda n: spinoperator(n, size=size))


_HUBBARDATOM = (("0", "UP", "DO", "2"), (0, 1, 1, 0))


def snegxoperators(name, states="HubbardAtom", parities=None):
    """Declare Hubbard X-operators ``X(j..., a, b)`` :math:`= |a\\rangle\\langle
    b|` for the local states ``states`` with the fermion parities
    ``parities`` (0 or 1). The default ``"HubbardAtom"`` has the states
    ``"0"``, ``"UP"``, ``"DO"``, ``"2"`` of a spin-1/2 orbital.

    On the same site :math:`X^{ab} X^{cd} = \\delta_{bc} X^{ad}`; operators
    on different sites commute or, if both change the fermion parity,
    anticommute. X-operators are independent of all other operators and
    anticommute with fermions when they change the fermion parity.
    """
    if isinstance(states, str):
        if states != "HubbardAtom":
            raise ValueError("the states must be a list or \"HubbardAtom\"")
        states, parities = _HUBBARDATOM
    elif parities is None:
        raise TypeError("the fermion parities of the states are required")
    return Species(name, XOP, states=states, parities=parities)


def snegrealconstants(*names):
    """Real scalar parameters (SymPy symbols with ``real=True``).

    >>> t, U = snegrealconstants("t U")
    >>> conj(sp.I * t * U)
    -I*U*t
    """
    return _declare(names, lambda n: sp.Symbol(n, real=True))


def snegpositiveconstants(*names):
    """Positive scalar parameters (SymPy symbols with ``positive=True``).

    >>> Delta = snegpositiveconstants("Delta")
    >>> sp.sqrt(Delta**2)
    Delta
    """
    return _declare(names, lambda n: sp.Symbol(n, positive=True))


def snegintegerconstants(*names):
    """Integer scalar parameters (SymPy symbols with ``integer=True``).

    >>> n = snegintegerconstants("n")
    >>> sp.exp(2 * sp.pi * sp.I * n)
    1
    """
    return _declare(names, lambda n: sp.Symbol(n, integer=True))


def snegcomplexconstants(*names):
    """Complex scalar parameters (SymPy symbols without assumptions).

    >>> c = snegfermionoperators("c")
    >>> z = snegcomplexconstants("z")
    >>> conj(z * c(CR, 1, UP))
    conjugate(z)*c(AN, 1, UP)
    """
    return _declare(names, lambda n: sp.Symbol(n))


def snegspincomponentindexes(*names):
    """``a, b = snegspincomponentindexes("a b")`` declares symbolic Cartesian
    components of spin operators, with the values 1, 2, 3 (x, y, z), for use
    as ``S(j, a)``. A sum over such an index that does not occur in the
    summand gives a factor 3, and commutators of spin operators with
    symbolic components are written with :class:`levicivita`."""
    out = []
    for a in names:
        out.extend(str(a).replace(",", " ").split())
    objs = tuple(SpinComponentIndex(n) for n in out)
    return objs[0] if len(objs) == 1 else objs


def snegfreeindexes(*names):
    """Symbolic operator indices (real SymPy symbols), e.g. momenta.

    >>> c = snegfermionoperators("c")
    >>> k, q = snegfreeindexes("k q")
    >>> c(AN, k, UP) * c(CR, q, UP)
    KroneckerDelta(k, q) - c(CR, q, UP)*c(AN, k, UP)
    """
    return _declare(names, lambda n: sp.Symbol(n, real=True))


# --- algebraic functions ------------------------------------------------------

def nc(*args):
    """Non-commutative product ``nc(a, b, ...)``; ``nc()`` is 1.

    If the last argument is a Fock-space vector, the operators are applied
    to it.

    >>> c = snegfermionoperators("c")
    >>> nc(c(AN, 1, UP), c(CR, 1, UP)) == c(AN, 1, UP) * c(CR, 1, UP)
    True
    """
    from .fock import State, ap
    if args and isinstance(args[-1], State):
        return ap(nc(*args[:-1]), args[-1])
    res = Expr(1)
    for a in args:
        res = res * as_expr(a)
    return res


def conj(x):
    """Hermitian conjugate of an operator expression, a scalar or a vector.

    >>> c = snegfermionoperators("c")
    >>> conj(sp.I * c(CR, 1, UP) * c(AN, 2, DO))
    -I*c(CR, 2, DO)*c(AN, 1, UP)
    """
    from .fock import State
    if isinstance(x, (Expr, State)):
        return x.conj()
    if isinstance(x, (list, tuple)):
        return type(x)(conj(i) for i in x)
    return sp.conjugate(sp.sympify(x))


def pow(a, n):
    """Integer power of an operator expression, ``pow(a, 2) == a*a``.

    >>> c = snegfermionoperators("c")
    >>> pow(number(c(1)), 2) == number(c(1)) + 2 * hubbard(c(1))
    True
    """
    return as_expr(a) ** n


def _symbolic_spins(x):
    return any(o.sp.kind == SPIN and not isinstance(o.idx[-1], int)
               for s in x.terms for o in s)


def _spin_commutator(x, y, used):
    """Commutator of two spin operators of one family, at least one of them
    with a symbolic component: [S^a_i, S^b_j] = i delta_ij sum_c eps_abc S^c_i
    with a new summation index c."""
    from .sums import _fresh, sum as symsum
    d = _site_delta(x.idx[:-1], y.idx[:-1])
    if d == 0:
        return Expr(0)
    site = x.idx[:-1]

    def cartesian(t):
        # S^+- = S^x +- i S^y
        if t == 4 or t == 5:
            return [(S.One, 1), (sp.I if t == 4 else -sp.I, 2)]
        return [(S.One, t)]
    used = set(used) | {q.name for q in x.free_symbols | y.free_symbols}
    res = Expr(0)
    for c1, t1 in cartesian(x.idx[-1]):
        for c2, t2 in cartesian(y.idx[-1]):
            if isinstance(t1, int) and isinstance(t2, int):
                for coef, t3 in _SPINCMT.get((t1, t2), ()):
                    res = res + Expr._raw({(Op(x.sp, 0, site + (t3,)),): c1 * c2 * coef})
                continue
            # The new index is named after the first of the symbolic
            # components in alphabetical order, so that [x, y] == -[y, x].
            root = min((q for q in (t1, t2) if not isinstance(q, int)), key=lambda q: q.name)
            new = _fresh(root, set(used))
            res = res + symsum(Expr._raw({(Op(x.sp, 0, site + (new,)),):
                                          sp.I * c1 * c2 * levicivita(t1, t2, new)}), new)
    return res * d


def _komutator_leibniz(a, b):
    """[X, Y] = sum_ij x_1 ... x_(i-1) y_1 ... y_(j-1) [x_i, y_j] y_(j+1) ... x_(i+1) ...
    for the products X = x_1 x_2 ... and Y = y_1 y_2 ... of single operators."""
    from .sums import _separate, sum as symsum
    used = {q.name for q in a.free_symbols | b.free_symbols}
    used |= {q.name for x in (a, b) for s in x.terms if s and s[0].sp.kind == SUM
             for q in s[0].idx}
    res = Expr(0)
    for s1, c1 in a.terms.items():
        for s2, c2 in b.terms.items():
            b1, o1, d1, b2, o2, d2 = _separate(s1, c1, s2, c2)
            tot = Expr(0)
            for i, x in enumerate(o1):
                for j, y in enumerate(o2):
                    if (x.sp.kind == SPIN and x.sp == y.sp
                            and not (isinstance(x.idx[-1], int) and isinstance(y.idx[-1], int))):
                        com = _spin_commutator(x, y, used)
                    else:
                        ex, ey = Expr._raw({(x,): S.One}), Expr._raw({(y,): S.One})
                        com = ex * ey - ey * ex
                    if com.is_zero:
                        continue
                    tot = tot + (Expr._from_string(o1[:i]) * Expr._from_string(o2[:j]) * com
                                 * Expr._from_string(o2[j + 1:]) * Expr._from_string(o1[i + 1:]))
            tot = tot * (d1 * d2)
            res = res + (symsum(tot, b1 + b2) if b1 or b2 else tot)
    return res


def komutator(a, b):
    """Commutator [a, b] = a b - b a.

    Products of spin operators with symbolic components on a common site are
    not reordered automatically. If such operators occur, the commutator is
    built from the commutators of the single operators,
    :math:`[S^a_i, S^b_j] = i \\delta_{ij} \\sum_c \\varepsilon_{abc} S^c_i`.

    >>> c = snegfermionoperators("c")
    >>> komutator(number(c(1)), c(CR, 1, UP))
    c(CR, 1, UP)
    """
    a, b = as_expr(a), as_expr(b)
    if _symbolic_spins(a) or _symbolic_spins(b):
        return _komutator_leibniz(a, b)
    return a * b - b * a


def antikomutator(a, b):
    """Anticommutator {a, b} = a b + b a.

    >>> c = snegfermionoperators("c")
    >>> antikomutator(c(AN, 1, UP), c(CR, 1, UP)), antikomutator(c(AN, 1, UP), c(CR, 2, UP))
    (1, 0)
    """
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
        if o.sp.kind in _BARRIER:
            # The operators to its left do not act on the reference state.
            # A normal-ordered product ends with its annihilation operators.
            return o.sp.kind == DD and any(
                i.role == 1 and i.sp.kind not in seen for i in o.idx)
        if o.std and o.sp.kind not in seen:
            seen.add(o.sp.kind)
            if o.role == 1:
                return True
            if len(seen) == len(_CANONICAL):
                break
    return False


def zeroonvac(x):
    """Drop the terms that vanish when applied to the reference state.

    A term is dropped if its rightmost fermion operator or its rightmost
    boson operator annihilates the reference state. For canonically ordered
    products this finds all such terms; products of operators without
    automatic ordering (``ordering=NONE``) can keep terms that vanish.

    >>> c = snegfermionoperators("c")
    >>> zeroonvac(c(CR, 1, UP) + number(c(1)) + c(AN, 1, UP) * c(CR, 1, UP))
    1 + c(CR, 1, UP)
    """
    x = as_expr(x)
    return Expr._raw({s: c for s, c in x.terms.items()
                      if not _annihilates_reference(s)})
