# SPDX-License-Identifier: GPL-2.0-or-later
"""Dirac bras and kets for degrees of freedom other than fermions: spins,
phonons with a cutoff, and other local states.

``ket(i, j, ...)`` is the ket :math:`|i, j, \\ldots\\rangle` and ``bra(...)``
the corresponding bra. Each argument is a slot for one degree of freedom;
``None`` leaves a slot unspecified, so that ``ket(1, None)`` and
``ket(None, 2)`` refer to different factors of a product space. In operator
products:

* bras and kets commute with all other operators and are moved to the right;
* :math:`\\langle b|k\\rangle` is evaluated as a product of Kronecker deltas
  if the same slots are specified in both;
* adjacent kets (or bras) that specify different slots are combined,
  ``ket(1, None)*ket(None, 2) == ket(1, 2)``, and so are operators
  :math:`|k_1\\rangle\\langle b_1|\\, |k_2\\rangle\\langle b_2|` that act on
  different slots.

States that contain kets are represented in the operator form, as products
of creation operators and kets, with the matrices computed by
``matrixrepresentationop`` and ``makematricesbzop``, or as occupation-number
vectors with a ket as the last entry, ``vc(1, 0, ket(Rational(1, 2)))``,
with ``matrixrepresentationvc`` and ``makematricesbzvc``.
"""

from __future__ import annotations

import sympy as sp
from sympy import S

from . import core
from .core import KET, SPIN, Expr, Op, Orbital, Species, as_expr
from .fock import State, mergebasis
from .ops import (VMV, spinmatrixM, spinmatrixP, spinmatrixX, spinmatrixY, spinmatrixZ)

__all__ = [
    "ket", "bra", "addbraketrule", "clearbraketrules", "spinket", "spinbra", "spinketbraX", "spinketbraY", "spinketbraZ",
    "spinketbraP", "spinketbraM", "spinketbraI", "spinketbraOPS", "spinketbraXYZ",
    "spinketbraspinspin", "spinbasis", "basistensorproduct", "directproductbasis",
    "QSZaddspinket", "spinketbrarules", "ketbratensorproduct",
    "fixspinket", "SU2basistensorproduct", "qscombinefnc", "qsspincombinefnc",
    "quickDBL", "quickDBLSZ",
    "phononbasis", "phononnumber", "phononplus", "phononminus", "phononx", "phononid",
    "transformtoPH",
]

_KET = Species("ket", KET)


def ket(*slots):
    """The ket :math:`|i, j, \\ldots\\rangle`; ``None`` marks an unspecified slot.

    >>> bra(1) * ket(1), bra(1) * ket(2), ket(1, None) * ket(None, 2)
    (1, 0, ket(1, 2))
    """
    return Expr._raw({(Op(_KET, 0, slots),): S.One})


def bra(*slots):
    """The bra :math:`\\langle i, j, \\ldots|`."""
    return Expr._raw({(Op(_KET, 1, slots),): S.One})


def _clear_braket_caches():
    from . import fock
    core._insert.cache_clear()
    core._product.cache_clear()
    fock._ketcache.clear()


def addbraketrule(rule):
    """Define scalar products of bras and kets (SNEG: ``braketrule``).

    ``rule(b, k)`` is called with the tuples of the slots of a bra and a
    ket, :math:`\\langle b_1, b_2, \\ldots | k_1, k_2, \\ldots\\rangle`
    (``None`` for an unspecified slot, string labels as ``str``, numbers
    and symbols as SymPy expressions), and returns the scalar product, or
    ``None`` if the rule does not apply to this pair. The rule that was
    added last is tried first. If no rule applies, the scalar product is
    the product of the Kronecker deltas of the specified slots
    (orthonormal states).

    The rules are used wherever a bra meets a ket with the same specified
    slots: in operator products, in ``ap`` on vectors with kets, in
    ``scalarproductvc`` and in the matrix representations. They are global;
    expressions that were evaluated before keep their values. Remove the
    rules with :func:`clearbraketrules`.

    Example, coherent states of a harmonic oscillator written as
    ``ket("coh", alpha)``::

        @addbraketrule
        def overlap(b, k):
            if b[0] == "coh" and k[0] == "coh":
                return sympy.exp(-abs(b[1])**2/2 - abs(k[1])**2/2
                                 + sympy.conjugate(b[1])*k[1])
    """
    if not callable(rule):
        raise TypeError("the rule must be a function of the slots of the bra and the ket")
    core._BRAKETRULES.insert(0, rule)
    _clear_braket_caches()
    return rule


def clearbraketrules():
    """Remove the rules defined with :func:`addbraketrule`."""
    del core._BRAKETRULES[:]
    _clear_braket_caches()


def _build(fn, value, pos):
    return fn(*[value if p else None for p in pos])


def _spin(s):
    s = sp.nsimplify(sp.sympify(s))
    if not (s.is_number and s >= 0 and (2 * s).is_Integer):
        raise ValueError(f"the spin {s} must be an integer or a half-integer")
    return s


def _projections(s):
    return [s - k for k in range(int(2 * s) + 1)]


def spinket(s, pos=(1,)):
    """Kets :math:`|m\\rangle`, m = s, ..., -s, of a spin s. ``pos`` is a
    list of 0 and 1 that selects the slot of the spin, e.g. ``(0, 1)`` for
    the second of two slots."""
    return [_build(ket, m, pos) for m in _projections(_spin(s))]


def spinbra(s, pos=(1,)):
    """Bras :math:`\\langle m|`, m = s, ..., -s, of a spin s."""
    return [_build(bra, m, pos) for m in _projections(_spin(s))]


def _spinketbra(matrix, s, pos):
    s = _spin(s)
    return VMV(spinket(s, pos), matrix(s).tolist(), spinbra(s, pos))


def spinketbraX(s, pos=(1,)):
    """:math:`S^x` of a spin s in the bra-ket representation.

    >>> spinketbraX(Rational(1, 2))
    1/2*ket(-1/2)*bra(1/2) + 1/2*ket(1/2)*bra(-1/2)
    """
    return _spinketbra(spinmatrixX, s, pos)


def spinketbraY(s, pos=(1,)):
    """:math:`S^y` of a spin s in the bra-ket representation."""
    return _spinketbra(spinmatrixY, s, pos)


def spinketbraZ(s, pos=(1,)):
    """:math:`S^z` of a spin s in the bra-ket representation.

    >>> spinketbraZ(Rational(1, 2))
    -1/2*ket(-1/2)*bra(-1/2) + 1/2*ket(1/2)*bra(1/2)
    """
    return _spinketbra(spinmatrixZ, s, pos)


def spinketbraP(s, pos=(1,)):
    """:math:`S^+` of a spin s in the bra-ket representation."""
    return _spinketbra(spinmatrixP, s, pos)


def spinketbraM(s, pos=(1,)):
    """:math:`S^-` of a spin s in the bra-ket representation."""
    return _spinketbra(spinmatrixM, s, pos)


def spinketbraI(s, pos=(1,)):
    """Identity operator of a spin s in the bra-ket representation."""
    return _spinketbra(lambda x: sp.eye(int(2 * x) + 1), s, pos)


def spinketbraOPS(s, pos=(1,)):
    """The operators :math:`(S^x, S^y, S^z, S^+, S^-)` of a spin s."""
    return [f(s, pos) for f in (spinketbraX, spinketbraY, spinketbraZ, spinketbraP,
                                spinketbraM)]


def spinketbraXYZ(s, pos=(1,)):
    """The operators :math:`(S^x, S^y, S^z)` of a spin s in the bra-ket
    representation.

    >>> sx, sy, sz = spinketbraXYZ(1)
    >>> komutator(sx, sy) == sp.I * sz
    True
    """
    return [f(s, pos) for f in (spinketbraX, spinketbraY, spinketbraZ)]


def spinketbraspinspin(spins):
    """:math:`\\mathbf{S}_1 \\cdot \\mathbf{S}_2` of two spins ``(s1, s2)`` in
    the first and the second slot."""
    s1, s2 = spins
    a = spinketbraXYZ(s1, (1, 0))
    b = spinketbraXYZ(s2, (0, 1))
    return sum((x * y for x, y in zip(a, b)), Expr(0)).expand()


def _tensor(a, b):
    """Product of two basis states. One of them can be an occupation-number
    vector, to which the other one (bras and kets) is applied."""
    if isinstance(b, State):
        return as_expr(a) * b
    if isinstance(a, State):
        return as_expr(b) * a
    return as_expr(a) * as_expr(b)


def basistensorproduct(bz1, bz2, qnfn=None):
    """Tensor product of two bases: all products of the states, with the
    quantum numbers ``qnfn(qn1, qn2)`` (default: the concatenation of the
    two tuples). Subspaces with equal quantum numbers are merged. The
    states are in operator form; one of the bases can consist of
    occupation-number vectors, to which the kets of the other are added."""
    if qnfn is None:
        def qnfn(q1, q2):
            return tuple(q1) + tuple(q2)
    return mergebasis([(tuple(qnfn(q1, q2)), [_tensor(a, b) for a in v1 for b in v2])
                       for q1, v1 in bz1 for q2, v2 in bz2])


def directproductbasis(bz1, bz2, qnfn=None):
    """As :func:`basistensorproduct`, without merging the subspaces."""
    if qnfn is None:
        def qnfn(q1, q2):
            return tuple(q1) + tuple(q2)
    return [(tuple(qnfn(q1, q2)), [_tensor(a, b) for a in v1 for b in v2])
            for q1, v1 in bz1 for q2, v2 in bz2]


def fixspinket(k, s, sz):
    """The spin ket ``ket(sz)`` of the multiplet of spin s, obtained from
    the highest-weight ket ``ket(s)``: the entry of kets with a single slot
    is lowered by s - sz. Kets with several slots are not changed."""
    n = sp.nsimplify(sp.sympify(s) - sp.sympify(sz))
    if not (n.is_Integer and n >= 0):
        raise ValueError(f"fixspinket: s - sz = {n} must be a non-negative integer")
    res = Expr(0)
    for string, c in as_expr(k).terms.items():
        ops = tuple(Op(o.sp, 0, (o.idx[0] - n,))
                    if o.sp.kind == KET and o.t == 0 and len(o.idx) == 1 else o for o in string)
        res = res + Expr._from_string(ops, c)
    return res


def qscombinefnc(s, qn1, qn2):
    """Quantum numbers (Q1 + Q2, S) of coupled multiplets; see
    :func:`SU2basistensorproduct`."""
    return (qn1[0] + qn2[0], s)


def qsspincombinefnc(s, qn1, qn2):
    """Quantum numbers (Q1, S) for a basis coupled to a spin."""
    return (qn1[0], s)


def SU2basistensorproduct(bz1, bz2, spin1, spin2, qnfn, fix1, fix2):
    """Couple the SU(2) multiplets of two bases to multiplets of the total
    spin with Clebsch-Gordan coefficients; the result is the basis of the
    highest-weight states of the coupled multiplets.

    The states of ``bz1`` and ``bz2`` are highest-weight states
    :math:`|S, S_z = S\\rangle` in operator form, e.g. from ``qsbasis`` or
    ``[spinbasis(S)[0]]`` (spin kets). ``spin1(qn)`` and ``spin2(qn)`` give
    the spin of a subspace from its quantum numbers, ``qnfn(S, qn1, qn2)``
    the quantum numbers of the coupled states (:func:`qscombinefnc`:
    (Q1 + Q2, S); :func:`qsspincombinefnc`: (Q1, S)), and ``fix(state, s,
    m)`` the member with :math:`S_z = m` of the multiplet of a
    highest-weight state (``fixspin`` for fermions, :func:`fixspinket` for
    spin kets). For each pair of states,

    .. math:: |S, S\\rangle = \\sum_{m_1 + m_2 = S} \\langle S_1 m_1; S_2 m_2
              | S\\, S\\rangle\\, |S_1 m_1\\rangle |S_2 m_2\\rangle, \\qquad
              S = |S_1 - S_2|, \\ldots, S_1 + S_2 .
    """
    from sympy.physics.quantum.cg import CG
    pairs = []
    for qn1, v1 in bz1:
        s1 = sp.nsimplify(sp.sympify(spin1(qn1)))
        for qn2, v2 in bz2:
            s2 = sp.nsimplify(sp.sympify(spin2(qn2)))
            for a in v1:
                for b in v2:
                    s = abs(s1 - s2)
                    while s <= s1 + s2:
                        state = Expr(0)
                        for m1 in _projections(s1):
                            m2 = s - m1
                            if abs(m2) > s2:
                                continue
                            cg = CG(s1, m1, s2, m2, s, s).doit()
                            if cg != 0:
                                state = state + cg * (as_expr(fix1(a, s1, m1))
                                                      * as_expr(fix2(b, s2, m2)))
                        pairs.append((tuple(qnfn(s, qn1, qn2)), [state.expand()]))
                        s += 1
    return mergebasis(pairs)


def quickDBL(orbitals1, orbitals2, generator):
    """Product basis of two subsystems with the quantum numbers (X1, X2),
    the first quantum numbers of the bases ``generator(orbitals1)`` and
    ``generator(orbitals2)`` in creation-operator form (``qbasis``,
    ``quickSU2basis``, ...). The current Fock space is set to that of all
    orbitals."""
    from .fock import makebasis
    bz1, bz2 = generator(list(orbitals1)), generator(list(orbitals2))
    makebasis(list(orbitals1) + list(orbitals2))
    bz1 = mergebasis([((qn[0],), v) for qn, v in bz1])
    bz2 = mergebasis([((qn[0],), v) for qn, v in bz2])
    return directproductbasis(bz1, bz2)


def quickDBLSZ(orbitals1, orbitals2, generator):
    """Product basis of two subsystems with the quantum numbers
    (X1, X2, Sz) from bases with the quantum numbers (X, Sz), e.g.
    ``qszbasis`` or ``quickISOSZbasis``; Sz is the sum of the two
    projections."""
    from .fock import makebasis
    bz1, bz2 = generator(list(orbitals1)), generator(list(orbitals2))
    makebasis(list(orbitals1) + list(orbitals2))
    return mergebasis(directproductbasis(bz1, bz2, lambda q1, q2: (q1[0], q2[0], q1[1] + q2[1])))


def spinbasis(s, pos=(1,)):
    """Basis of one spin, ``[((m,), [ket(m)]), ...]`` with m = s, ..., -s, or
    of several spins ``[s1, s2, ...]`` (one slot each), with the subspaces
    labelled by the total :math:`S^z` in increasing order.

    >>> spinbasis(Rational(1, 2))
    [((1/2,), [ket(1/2)]), ((-1/2,), [ket(-1/2)])]
    """
    if isinstance(s, (list, tuple)):
        n = len(s)
        if n == 1:
            return spinbasis(s[0])
        bases = [spinbasis(x, tuple(int(i == k) for i in range(n))) for k, x in enumerate(s)]
        res = bases[0]
        for b in bases[1:]:
            res = basistensorproduct(res, b, lambda q1, q2: (q1[0] + q2[0],))
        return res
    s = _spin(s)
    return [((m,), [_build(ket, m, pos)]) for m in _projections(s)]


def QSZaddspinket(bz, spins):
    """Add the kets of one or several spins to a basis with the quantum
    numbers (Q, Sz), in operator form (e.g. from ``qszbasis``) or with
    occupation-number vectors (``qszbasisvc``); the projections of the
    spins are added to Sz."""
    spinbz = spinbasis(list(spins) if isinstance(spins, (list, tuple)) else spins)
    return basistensorproduct(spinbz, bz, lambda q1, q2: (q2[0], q2[-1] + q1[0]))


def spinketbrarules(sites):
    """Rules that replace the spin operators of the listed sites
    ``[S(1), S(2), ...]`` by their bra-ket representation, for use with
    ``replaceops``; site k corresponds to the k-th slot of the kets of
    ``spinbasis([s1, s2, ...])`` and ``QSZaddspinket``. Each operator
    includes the identity of the other slots."""
    sites = list(sites)
    for x in sites:
        if not (isinstance(x, Orbital) and x.species.kind == SPIN):
            raise TypeError(f"{x!r} is not a spin site such as S(1)")
        if x.species.size is None or not x.species.size.is_number:
            raise ValueError(f"the spin {x.species.name} needs a declared numerical size")
    n = len(sites)
    sizes = [x.species.size for x in sites]

    def pos(k):
        return tuple(int(i == k) for i in range(n))
    rules = {}
    for k, x in enumerate(sites):
        ident = Expr(1)
        for l in range(n):
            if l != k:
                ident = ident * spinketbraI(sizes[l], pos(l))
        for t, op in enumerate(spinketbraOPS(sizes[k], pos(k)), start=1):
            key = Expr._raw({(Op(x.species, 0, x.idx + (t,)),): S.One})
            rules[key] = (op * ident).expand()
    return rules


def _width(x):
    return max([0] + [len(o.idx) for s in as_expr(x).terms for o in s if o.sp.kind == KET])


def _pad(x, left, right):
    res = Expr(0)
    for s, c in as_expr(x).terms.items():
        ops = tuple(Op(o.sp, o.t, (None,) * left + o.idx + (None,) * right)
                    if o.sp.kind == KET else o for o in s)
        res = res + Expr._from_string(ops, c)
    return res


def ketbratensorproduct(*xs):
    """Tensor product of operator expressions written with bras and kets:
    the slots of each further factor are appended to those of the preceding
    ones."""
    res = as_expr(xs[0])
    for x in xs[1:]:
        w1, w2 = _width(res), _width(x)
        res = _pad(res, 0, w2) * _pad(x, w1, 0)
    return res


# --- phonons with a cutoff -------------------------------------------------------------

def _cutoffs(nph):
    return [int(n) for n in nph] if isinstance(nph, (list, tuple)) else None


def phononbasis(nph):
    """Kets :math:`|n\\rangle`, n = 0, ..., nph, of an oscillator with at most
    ``nph`` quanta, or :math:`|n_1, n_2, \\ldots\\rangle` for a list of cutoffs."""
    cut = _cutoffs(nph)
    if cut is None:
        return [ket(i) for i in range(int(nph) + 1)]
    res = [()]
    for n in cut:
        res = [r + (i,) for r in res for i in range(n + 1)]
    return [ket(*r) for r in res]


def _mode(single, i, cutoffs):
    cut = _cutoffs(cutoffs)
    if not (isinstance(i, int) and 1 <= i <= len(cut)):
        raise ValueError(f"the mode index {i} must be an integer from 1 through {len(cut)}")
    return ketbratensorproduct(*[single(n) if k == i else phononid(n)
                                 for k, n in enumerate(cut, start=1)])


def phononid(nph):
    """Identity operator of an oscillator with the cutoff ``nph``."""
    return sum((ket(i) * bra(i) for i in range(int(nph) + 1)), Expr(0))


def phononnumber(*args):
    """Number operator of an oscillator, ``phononnumber(nph)``, or of the
    mode i of several, ``phononnumber(i, [nph1, nph2, ...])``.

    >>> phononnumber(2)
    ket(1)*bra(1) + 2*ket(2)*bra(2)
    >>> komutator(phononminus(2), phononplus(2))
    ket(0)*bra(0) + ket(1)*bra(1) - 2*ket(2)*bra(2)
    """
    if len(args) == 2:
        return _mode(phononnumber, *args)
    return sum((i * ket(i) * bra(i) for i in range(int(args[0]) + 1)), Expr(0))


def phononplus(*args):
    """Raising operator :math:`a^\\dagger` within the cutoff."""
    if len(args) == 2:
        return _mode(phononplus, *args)
    return sum((sp.sqrt(i + 1) * ket(i + 1) * bra(i) for i in range(int(args[0]))), Expr(0))


def phononminus(*args):
    """Lowering operator :math:`a` within the cutoff."""
    if len(args) == 2:
        return _mode(phononminus, *args)
    return sum((sp.sqrt(i) * ket(i - 1) * bra(i) for i in range(1, int(args[0]) + 1)), Expr(0))


def phononx(*args):
    """Displacement operator :math:`a^\\dagger + a` within the cutoff."""
    return phononplus(*args) + phononminus(*args)


def transformtoPH(bz, cutoffs):
    """Direct product of a basis (in operator form or with
    occupation-number vectors) with the phonon basis
    ``phononbasis(cutoffs)``; the quantum numbers are kept."""
    kets = phononbasis(cutoffs)
    return mergebasis([(qn, [_tensor(v, k) for v in vecs]) for k in kets for qn, vecs in bz])
