# SPDX-License-Identifier: GPL-2.0-or-later
"""Matrix representations of operators in finite bases."""

from __future__ import annotations

import sympy as sp
from sympy import S

from .core import as_expr
from .fock import State, _apply_compiled, _compile, scalarproductvc
from .vev import vev

__all__ = [
    "matrixrepresentationvc", "matrixrepresentationvcsparse",
    "matrixrepresentationop", "makematricesbzvc", "makematricesbzop",
    "matrixrepresentationvcfast", "makeallmatricesbzvc", "makeallmatricesbzop",
]


def _concrete(key):
    """True if the basis vector has no ket or a ket with numerical entries
    in all slots; such vectors are orthonormal."""
    return not isinstance(key, tuple) or all(
        i is not None and getattr(i, "is_number", False) for i in key[1].idx)


def _entries(op, bras, kets):
    """Non-zero matrix elements {(i, j): <bra_i| op |ket_j>}."""
    bras, kets = list(bras), list(kets)
    if not bras or not kets:
        return {}, len(bras), len(kets)
    for v in bras + kets:
        if not isinstance(v, State):
            raise TypeError("the basis must consist of occupation-number vectors; "
                            "use matrixrepresentationop for bases in operator form")
    space = kets[0].space
    for v in bras + kets:
        if v.space != space:
            raise ValueError("the basis vectors belong to different Fock spaces")
    compiled = _compile(op, space)
    entries = {}
    if any(not _concrete(k) for v in bras + kets for k in v.terms):
        # kets with symbolic or unspecified entries are not orthonormal
        for j, k in enumerate(kets):
            x = State(space, _apply_compiled(compiled, k.terms))
            for i, b in enumerate(bras):
                v = scalarproductvc(b, x)
                if v != 0:
                    entries[(i, j)] = v
        return entries, len(bras), len(kets)
    # For each basis vector |m> of the Fock space: the bras that contain it.
    index = {}
    for i, b in enumerate(bras):
        for m, c in b.terms.items():
            index.setdefault(m, []).append((i, sp.conjugate(c)))
    for j, k in enumerate(kets):
        for m, x in _apply_compiled(compiled, k.terms).items():
            for i, bc in index.get(m, ()):
                v = entries.get((i, j), S.Zero) + bc * x
                if v == 0:
                    entries.pop((i, j), None)
                else:
                    entries[(i, j)] = v
    return entries, len(bras), len(kets)


def matrixrepresentationvc(op, basis, basis2=None):
    """Matrix of an operator in a basis of occupation-number vectors.

    ``matrixrepresentationvc(op, l)`` has the elements ``<l_i| op |l_j>``;
    ``matrixrepresentationvc(op, l1, l2)`` has ``<l1_i| op |l2_j>``. The result
    is a SymPy ``Matrix`` with exact (symbolic) entries.

    >>> c = snegfermionoperators("c")
    >>> space = makebasis([c(1)])
    >>> print(matrixrepresentationvc(spinx(c(1)), [vc(1, 0), vc(0, 1)]))
    Matrix([[0, 1/2], [1/2, 0]])
    """
    entries, nr, nc_ = _entries(op, basis, basis if basis2 is None else basis2)
    m = sp.zeros(nr, nc_)
    for (i, j), v in entries.items():
        m[i, j] = v
    return m


def matrixrepresentationvcsparse(op, basis, basis2=None, subs=None, dtype=None):
    """Numerical sparse matrix (``scipy.sparse.csr_matrix``) of an operator.

    All parameters must have numerical values; ``subs`` is an optional dict
    of substitutions applied to the matrix elements, e.g. ``{t: 1.0, U: 4.0}``.
    The result is real if all elements are real, otherwise complex, unless
    ``dtype`` is given.

    >>> c = snegfermionoperators("c")
    >>> m = matrixrepresentationvcsparse(number(c(1)), nonebasisvc([c(1)])[0][1])
    >>> m.shape, m.diagonal().tolist()
    ((4, 4), [0.0, 1.0, 1.0, 2.0])
    """
    import numpy as np
    from scipy.sparse import csr_matrix

    entries, nr, nc_ = _entries(op, basis, basis if basis2 is None else basis2)
    rows, cols, vals = [], [], []
    for (i, j), v in entries.items():
        if subs:
            v = v.subs(subs)
        try:
            z = complex(v)
        except TypeError:
            raise ValueError(
                f"matrix element ({i}, {j}) = {v} is not numerical; pass the "
                "parameter values in subs or use matrixrepresentationvc") from None
        rows.append(i)
        cols.append(j)
        vals.append(z)
    vals = np.array(vals, dtype=complex)
    if dtype is None:
        dtype = float if np.all(vals.imag == 0) else complex
    if dtype is float:
        vals = vals.real
    return csr_matrix((vals.astype(dtype), (rows, cols)), shape=(nr, nc_))


def matrixrepresentationop(op, basis, basis2=None):
    """Matrix ``<0| a_i^dag op b_j |0>`` for bases given as operators acting on
    the reference state.

    >>> c = snegfermionoperators("c")
    >>> print(matrixrepresentationop(spinz(c(1)), [c(CR, 1, UP), c(CR, 1, DO)]))
    Matrix([[1/2, 0], [0, -1/2]])
    """
    basis = [as_expr(b) for b in basis]
    basis2 = basis if basis2 is None else [as_expr(b) for b in basis2]
    op = as_expr(op)
    kets = [op * b for b in basis2]
    return sp.Matrix(len(basis), len(basis2),
                     lambda i, j: vev(basis[i].conj() * kets[j]))


def makematricesbzvc(op, basis):
    """Matrices of an operator within each invariant subspace of a basis:
    a list of pairs (quantum numbers, matrix).

    >>> c = snegfermionoperators("c")
    >>> t, U = snegrealconstants("t U")
    >>> H = -t * hop(c(1), c(2)) + U * (hubbard(c(1)) + hubbard(c(2)))
    >>> mats = dict(makematricesbzvc(H, qsbasisvc([c(1), c(2)])))
    >>> print(mats[(0, 0)])
    Matrix([[U, -sqrt(2)*t, 0], [-sqrt(2)*t, 0, -sqrt(2)*t], [0, -sqrt(2)*t, U]])
    >>> print(mats[(0, 1)])
    Matrix([[0]])
    """
    return [(qn, matrixrepresentationvc(op, vecs).applyfunc(sp.simplify))
            for qn, vecs in basis]


def makematricesbzop(op, basis):
    """As :func:`makematricesbzvc`, for a basis in operator form.

    >>> c = snegfermionoperators("c")
    >>> makematricesbzop(spinz(c(1)), qszbasis([c(1)]))[1:3]
    [((0, -1/2), Matrix([[-1/2]])), ((0, 1/2), Matrix([[1/2]]))]
    """
    return [(qn, matrixrepresentationop(op, vecs).applyfunc(sp.simplify))
            for qn, vecs in basis]


#: SNEG has a separate faster routine; here the two are the same function.
matrixrepresentationvcfast = matrixrepresentationvc


def _allpairs(op, basis, rep):
    out = []
    for qn1, vecs1 in basis:
        for qn2, vecs2 in basis:
            m = rep(op, vecs1, vecs2).applyfunc(sp.simplify)
            if not m.is_zero_matrix:
                out.append(((qn1, qn2), m))
    return out


def makeallmatricesbzvc(op, basis):
    """Matrices of an operator between all pairs of subspaces of a basis:
    a list of pairs ``((qn1, qn2), matrix)`` with the elements
    ``<qn1, i| op |qn2, j>``. Pairs with a vanishing matrix are omitted. Use it
    for operators that change the quantum numbers."""
    return _allpairs(op, basis, matrixrepresentationvc)


def makeallmatricesbzop(op, basis):
    """As :func:`makeallmatricesbzvc`, for a basis in operator form."""
    return _allpairs(op, basis, matrixrepresentationop)
