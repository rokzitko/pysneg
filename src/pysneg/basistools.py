# SPDX-License-Identifier: GPL-2.0-or-later
"""Tools for bases: decomposition, orthogonalisation and transformations.

Bases are lists of pairs ``(quantum numbers, [vectors])`` as produced by
``qsbasisvc`` and the other generators, either with occupation-number
vectors ("vc" functions) or with creation operators acting on the vacuum
("op" functions).
"""

from __future__ import annotations

import itertools

import sympy as sp

from .core import (AN, CR, DO, FERMION, Expr, Op, Orbital, _orbital, _single_op, as_expr,
                   zeroonvac)
from .fock import (State, ap, bzop2bzvc, bzvc2bzop, current_space,
                   dropemptysubspaces, mbfunc, mergebasis, normvc, qbasisvc, qsbasisvc,
                   qszbasisvc, scalarproductvc)
from .ops import _spins, isospinminus, spinminus
from .vev import normop, scalarproductop

__all__ = [
    "basis", "direct", "interleave", "keyselect", "keymerge",
    "goodopQ", "op2ndx", "ndx2op",
    "decomposevc", "decomposeop", "orthogvc", "orthogop",
    "orthogbasisvc", "orthogbasisop", "transformfunc", "transformbasis",
    "transformQStoIS", "quickISObasis", "quickISOSZbasis", "quickSU2basis",
    "lrmap", "maporbitals", "transformtoLR", "transformtoLRvc",
    "mapbasis", "appendquantumnumber", "spinlessbasis", "remove1state", "removestates",
    "spindown", "fixspin", "snegold2newrules",
]


# --- small utilities --------------------------------------------------------

def basis(orbital):
    """States of a single orbital as products of creation operators.

    For a spin-1/2 orbital: ``[1, c†_up, c†_do, c†_do c†_up]``.
    """
    ops = mbfunc(orbital)
    out = [Expr(1)]
    for n in range(1, len(ops) + 1):
        for sub in itertools.combinations(ops, n):
            out.append(Expr._from_string(tuple(reversed(sub))))
    return out


def direct(l1, l2):
    """Direct product of two lists of operator expressions: all products
    ``a * b``, with ``a`` from the first and ``b`` from the second list."""
    return [as_expr(a) * as_expr(b) for a in l1 for b in l2]


def interleave(*lists):
    """``interleave([a1, a2], [b1, b2])`` gives ``[a1, b1, a2, b2]``."""
    return [x for group in zip(*lists) for x in group]


def keyselect(pairs, key):
    """The entries ``(key, value)`` of a list with the given key."""
    return [p for p in pairs if p[0] == key]


def _flatten(x):
    if isinstance(x, (list, tuple)):
        for y in x:
            yield from _flatten(y)
    else:
        yield x


def keymerge(pairs):
    """Join the values of the entries ``(key, values)`` with equal keys.
    The keys of the result are sorted."""
    keys = []
    for p in pairs:
        if p[0] not in keys:
            keys.append(p[0])
    try:
        keys.sort()
    except TypeError:
        keys.sort(key=sp.default_sort_key)
    return [(k, list(_flatten([p[1] for p in keyselect(pairs, k)]))) for k in keys]


def goodopQ(op, space=None):
    """True if the operator acts on a mode of the Fock space (the current
    one by default), irrespective of its type (creation or annihilation)."""
    space = current_space() if space is None else space
    o = _single_op(op)
    return (o.sp, o.idx) in space._pos


def op2ndx(op, space=None):
    """Position of the mode of an operator in the Fock space, counted from 0.

    SNEG counts from 1. ``ndx2op(op2ndx(x))`` is the creation operator of
    the mode of ``x``.
    """
    space = current_space() if space is None else space
    return space.position(_single_op(op))


def ndx2op(n, space=None):
    """Creation operator of mode ``n`` (counted from 0) of the Fock space."""
    space = current_space() if space is None else space
    return space.creation_operators()[n]


# --- decomposition and orthogonalisation ------------------------------------

def decomposevc(vec, vectors):
    """Components <b_i|vec> of a vector with respect to orthonormal vectors."""
    return [scalarproductvc(b, vec) for b in vectors]


def decomposeop(vec, vectors):
    """As :func:`decomposevc`, for states in creation-operator form."""
    return [scalarproductop(b, vec) for b in vectors]


def _simp(x):
    x = sp.sympify(x)
    return x if x.is_Rational else sp.simplify(x)


def _orthonormalize(rows):
    """Gram-Schmidt orthonormalisation of coefficient vectors with respect
    to the scalar product sum(conj(a_i) b_i). Linearly dependent vectors are
    dropped. The first vector keeps its direction."""
    out = []
    for v in rows:
        v = [_simp(x) for x in v]
        for u in out:
            ov = sp.Add(*[sp.conjugate(a) * b for a, b in zip(u, v)])
            if ov != 0:
                v = [_simp(b - ov * a) for a, b in zip(u, v)]
        if all(x == 0 for x in v):
            continue
        nrm = sp.sqrt(_simp(sp.Add(*[sp.conjugate(a) * a for a in v])))
        out.append([_simp(x / nrm) for x in v])
    return out


def _combine(coeffs, vectors, zero):
    res = zero
    for c, b in zip(coeffs, vectors):
        if c != 0:
            res = res + b * c
    return res


def orthogvc(vecs, vectors):
    """Orthonormalise the vectors ``vecs``, which lie in the span of the
    orthonormal ``vectors`` (occupation-number representation).

    The Gram-Schmidt procedure is applied in the given order; linearly
    dependent vectors are dropped.
    """
    vecs, vectors = list(vecs), list(vectors)
    if not vecs or not vectors:
        return []
    zero = State(vectors[0].space)
    rows = _orthonormalize([decomposevc(v, vectors) for v in vecs])
    return [_combine(r, vectors, zero).expand() for r in rows]


def orthogop(vecs, vectors):
    """As :func:`orthogvc`, for states in creation-operator form."""
    vecs, vectors = [as_expr(v) for v in vecs], [as_expr(b) for b in vectors]
    if not vecs or not vectors:
        return []
    rows = _orthonormalize([decomposeop(v, vectors) for v in vecs])
    return [_combine(r, vectors, Expr(0)).expand() for r in rows]


def _mapbasis(bz1, bz2, fn):
    if [qn for qn, _ in bz1] != [qn for qn, _ in bz2]:
        raise ValueError("the two bases have different subspaces")
    return [(qn, fn(v1, v2)) for (qn, v1), (_, v2) in zip(bz1, bz2)]


def mapbasis(bz1, bz2, f=None):
    """Basis with the quantum numbers of ``bz1`` and the states
    ``f(states1, states2)`` of the corresponding subspaces of the two
    bases, which must have the same quantum numbers in the same order.
    Default: the averages ``(states1[i] + states2[i])/2``."""
    if f is None:
        def f(v1, v2):
            if len(v1) != len(v2):
                raise ValueError("the subspaces have different numbers of states")
            return [(a + b) / 2 for a, b in zip(v1, v2)]
    return _mapbasis(bz1, bz2, f)


def appendquantumnumber(bz, qn):
    """Append the quantum number ``qn`` to the quantum numbers of every subspace."""
    return [(tuple(q) + (qn,), vecs) for q, vecs in bz]


def spinlessbasis(bz):
    """Project a basis in creation-operator form onto the states without
    spin-down electrons: the terms with a creation operator of spin ``DO``
    are dropped, states that vanish are removed, subspaces with equal
    quantum numbers are merged and empty subspaces dropped. The quantum
    numbers are not changed."""
    def keep(s):
        return not any(o.sp.kind == FERMION and not o.sp.spinless and o.t == CR
                       and o.sp.spin == sp.Rational(1, 2) and o.idx and o.idx[-1] == DO
                       for o in s)
    out = []
    for qn, vecs in bz:
        new = [Expr._raw({s: c for s, c in as_expr(v).terms.items() if keep(s)}) for v in vecs]
        out.append((qn, [v for v in new if not v.is_zero]))
    return dropemptysubspaces(mergebasis(out))


def remove1state(vecs, state):
    """Orthonormal basis of the orthogonal complement of the normalised
    vector ``state`` in the span of the orthonormal vectors ``vecs``
    (occupation-number representation)."""
    vecs = list(vecs)
    if not vecs:
        return []
    return orthogvc([v - scalarproductvc(state, v) * state for v in vecs], vecs)


def removestates(vecs, states):
    """Apply :func:`remove1state` for each of the ``states``, which must be
    normalised and mutually orthogonal."""
    vecs = list(vecs)
    for s in states:
        vecs = remove1state(vecs, s)
    return vecs


def spindown(v):
    """Normalised :math:`S^- v` for a state in creation-operator form, where
    :math:`S^-` is the total spin-lowering operator of the spin-1/2 levels
    that appear in v (0 if the result vanishes). Repeated application to
    the highest-weight state of a multiplet gives its other members with
    the standard phases. See also ``spindownvc``."""
    v = as_expr(v)
    levels = []
    for s in v.terms:
        for o in s:
            if o.sp.kind != FERMION:
                continue
            if o.sp.spinless or o.sp.spin != sp.Rational(1, 2):
                raise TypeError("spindown requires spin-1/2 fermion operators")
            orb = Orbital(o.sp, o.idx[:-1])
            if orb not in levels:
                levels.append(orb)
    sminus = sum((spinminus(orb) for orb in levels), Expr(0))
    b = zeroonvac(sminus * v)
    return b if b.is_zero else (b / normop(b)).simplify()


def fixspin(v, s, sz):
    """The member with the spin projection ``sz`` of the multiplet of spin
    ``s`` whose highest-weight state (:math:`S_z = s`) is v, a state in
    creation-operator form: :func:`spindown` applied s - sz times."""
    n = sp.nsimplify(sp.sympify(s) - sp.sympify(sz))
    if not (n.is_Integer and n >= 0):
        raise ValueError(f"fixspin: s - sz = {n} must be a non-negative integer")
    for _ in range(int(n)):
        v = spindown(v)
    return v


def snegold2newrules(old, new, M):
    """Rules that express the operators of the old levels by those of new
    levels defined by the unitary matrix M, :math:`n_i = \\sum_j M_{ij}
    o_j`, for the annihilation operators: a dict for ``replaceops`` with

    .. math:: o_j \\to \\sum_i (M^{-1})_{ji}\\, n_i , \\qquad
              o_j^\\dagger \\to \\sum_i (M^{-1})^*_{ji}\\, n_i^\\dagger .

    ``old`` and ``new`` are lists of levels of equal length, e.g.
    ``[c(1), c(2)]`` and ``[e(), o()]``. For fermions with spin the
    transformation is applied to each spin projection.
    """
    old, new = [_orbital(o) for o in old], [_orbital(o) for o in new]
    M = sp.Matrix(M)
    n = len(old)
    if len(new) != n or M.shape != (n, n):
        raise ValueError("mismatching lengths of the lists of levels and of the matrix")
    dev = (M * M.H - sp.eye(n)).applyfunc(sp.simplify)
    if any(e.is_zero is False for e in dev):
        raise ValueError("the transformation is not unitary")
    Minv = M.inv().applyfunc(sp.simplify)
    spins = _spins(old[0].species)
    if any(_spins(o.species) != spins for o in old + new):
        raise ValueError("all levels must have the same spin")
    rules = {}
    for j, o in enumerate(old):
        for sg in spins:
            def opr(orb, t):
                return orb(t) if sg is None else orb(t, sg)
            rules[opr(o, AN)] = sum((Minv[j, i] * opr(new[i], AN) for i in range(n)), Expr(0))
            rules[opr(o, CR)] = sum((sp.conjugate(Minv[j, i]) * opr(new[i], CR)
                                     for i in range(n)), Expr(0))
    return rules


def orthogbasisvc(bz1, bz0):
    """Orthonormalise each subspace of the basis ``bz1`` with respect to the
    corresponding subspace of the orthonormal basis ``bz0``."""
    return _mapbasis(bz1, bz0, orthogvc)


def orthogbasisop(bz1, bz0):
    """As :func:`orthogbasisvc`, for bases in creation-operator form."""
    return _mapbasis(bz1, bz0, orthogop)


def transformfunc(states, op):
    """Apply an operator to orthonormal vectors, project the results on
    their span and orthonormalise."""
    states = list(states)
    return orthogvc([ap(op, s).simplify() for s in states], states)


def transformbasis(bz, op):
    """Apply :func:`transformfunc` to each subspace; empty subspaces are dropped."""
    return dropemptysubspaces([(qn, transformfunc(vecs, op)) for qn, vecs in bz])


# --- (Q, ...) -> (I, ...) -----------------------------------------------------

def _remove_states(vecs, states):
    """Project the normalised ``states`` out of the span of ``vecs``."""
    for s in states:
        if not vecs:
            return []
        vecs2 = [v - s * scalarproductvc(s, v) for v in vecs]
        vecs = orthogvc(vecs2, vecs)
    return vecs


def _transform1(bz, tminus):
    (subspace, states), rest = bz[0], list(bz[1:])
    isubspace = (sp.Rational(subspace[0]) / 2,) + tuple(subspace[1:])
    lowered = states
    i = 1
    while True:
        lowered = [ap(tminus, s).expand() for s in lowered]
        lowered = [s for s in lowered if not s.is_zero]
        if not lowered:
            break
        lowered = [(s / normvc(s)).expand() for s in lowered]
        target = (subspace[0] - 2 * i,) + tuple(subspace[1:])
        pos = [n for n, (qn, _) in enumerate(rest) if tuple(qn) == target]
        if not pos:
            break
        for n in pos:
            rest[n] = (rest[n][0], _remove_states(rest[n][1], lowered))
        i += 1
    return (isubspace, states), rest


def transformQStoIS(bz, tminus):
    """Transform a basis with good charge, (Q, ...), to a basis with good
    isospin, (I, ...), in the occupation-number representation.

    ``tminus`` is the isospin lowering operator. The subspaces with the
    largest Q contain highest-weight states of the isospin SU(2) group.
    Their multiplets are generated with ``tminus`` and projected out of the
    subspaces with lower Q, until only highest-weight states remain. The
    first quantum number of the result is I = Q/2; the others are kept, so
    the function applies to (Q, S), (Q, Sz) and (Q) bases alike.
    """
    bz = list(reversed(bz))
    new = []
    while bz:
        isv, bz = _transform1(bz, tminus)
        new.append(isv)
    return dropemptysubspaces(new)


def _quickiso(orbitals, nn, generator):
    orbitals = list(orbitals)
    nn = [0] * len(orbitals) if nn is None else list(nn)
    if len(nn) != len(orbitals):
        raise ValueError("nn must give one sublattice index per orbital")
    tminus = sum((isospinminus(o, n) for o, n in zip(orbitals, nn)), Expr(0))
    return bzvc2bzop(transformQStoIS(generator(orbitals), tminus))


def quickISObasis(orbitals, nn=None):
    """Basis with good isospin and spin, (I, S), in creation-operator form.

    ``nn`` lists the sublattice index (0 or 1) of each orbital; it sets the
    sign :math:`(-1)^n` in the isospin operators (see ``isospin``). The
    isospin is a symmetry on bipartite lattices at half filling when
    neighbouring orbitals have different indices. Default: all 0.
    """
    return _quickiso(orbitals, nn, qsbasisvc)


def quickISOSZbasis(orbitals, nn=None):
    """Basis with good isospin and spin projection, (I, Sz); see :func:`quickISObasis`."""
    return _quickiso(orbitals, nn, qszbasisvc)


def quickSU2basis(orbitals, nn=None):
    """Basis with good isospin, (I); see :func:`quickISObasis`."""
    return _quickiso(orbitals, nn, qbasisvc)


# --- reflection (parity) ------------------------------------------------------

def _modes(x):
    if isinstance(x, (list, tuple)):
        return [m for y in x for m in _modes(y)]
    return mbfunc(x)


def lrmap(orbitals):
    """Map of the modes under the reflection that reverses the list of
    orbitals: the first is exchanged with the last, and so on.

    An element of the list can itself be a list of orbitals, which are then
    mapped element by element: ``lrmap([[a(), b()], [c(), d()]])`` exchanges
    a with c and b with d. The result is a dict for :func:`maporbitals`.
    """
    orbitals = list(orbitals)
    l1 = [m for o in orbitals for m in _modes(o)]
    l2 = [m for o in reversed(orbitals) for m in _modes(o)]
    if len(l1) != len(l2):
        raise ValueError("the reflection must map orbitals to orbitals of the same kind")
    return {(m1.sp, m1.idx): (m2.sp, m2.idx) for m1, m2 in zip(l1, l2)}


def maporbitals(x, mapping):
    """Replace the modes of all operators in an expression, list or basis
    according to ``mapping`` (as returned by :func:`lrmap`). Creation and
    annihilation operators are both replaced; modes that do not appear in
    the mapping are kept."""
    if isinstance(x, (list, tuple)):
        return type(x)(maporbitals(y, mapping) for y in x)
    x = as_expr(x)
    res = Expr(0)
    for s, c in x.terms.items():
        ops = []
        for o in s:
            sp_, idx = mapping.get((o.sp, o.idx), (o.sp, o.idx))
            ops.append(Op(sp_, o.t, idx))
        res = res + Expr._from_string(tuple(ops), c)
    return res


def _qnkey(pair):
    return tuple(sp.Rational(q) for q in pair[0])


def _to_parity(bz, bz2, orthog):
    sym = _mapbasis(bz, bz2, lambda v1, v2: [(a + b) / 2 for a, b in zip(v1, v2)])
    asym = _mapbasis(bz, bz2, lambda v1, v2: [(a - b) / 2 for a, b in zip(v1, v2)])
    out = []
    for part, parity in ((sym, 1), (asym, -1)):
        part = dropemptysubspaces(orthog(part, bz))
        out.extend((tuple(qn) + (sp.Integer(parity),), vecs) for qn, vecs in part)
    return sorted(out, key=_qnkey)


def transformtoLR(bz, orbitals, extra=None):
    """Basis with good parity under the reflection ``lrmap(orbitals)``.

    ``bz`` is a basis in creation-operator form. Each subspace is split
    into its even and odd part, and the parity (+1 or -1) is appended to
    the quantum numbers. ``extra`` is an optional dict of further mode
    replacements that accompany the reflection.
    """
    mapping = dict(lrmap(orbitals))
    if extra:
        mapping.update(extra)
    bz = [(qn, [as_expr(v) for v in vecs]) for qn, vecs in bz]
    bz2 = [(qn, maporbitals(vecs, mapping)) for qn, vecs in bz]
    return _to_parity(bz, bz2, orthogbasisop)


def transformtoLRvc(bz, orbitals, vac=None, extra=None):
    """As :func:`transformtoLR`, with the result in the occupation-number
    representation; ``bz`` is given in creation-operator form."""
    mapping = dict(lrmap(orbitals))
    if extra:
        mapping.update(extra)
    bz = [(qn, [as_expr(v) for v in vecs]) for qn, vecs in bz]
    bz2 = [(qn, maporbitals(vecs, mapping)) for qn, vecs in bz]
    return _to_parity(bzop2bzvc(bz, vac), bzop2bzvc(bz2, vac), orthogbasisvc)
