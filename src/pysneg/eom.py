# SPDX-License-Identifier: GPL-2.0-or-later
"""Equations of motion, Green's functions, sum rules and the Lindblad equation.

Retarded Green's functions are written in the notation of Zubarev,

.. math:: G_{AB}(z) = \\langle\\langle A; B \\rangle\\rangle_z
          = -i \\int_0^\\infty dt\\, e^{izt} \\langle [A(t), B]_\\eta \\rangle,

with the anticommutator (:math:`\\eta = +1`) if A is odd in the fermion
operators and the commutator (:math:`\\eta = -1`) otherwise. The equation of
motion is :math:`z \\langle\\langle A; B \\rangle\\rangle = \\langle [A, B]_\\eta
\\rangle + \\langle\\langle [A, H]; B \\rangle\\rangle`, and the spectral
function :math:`A_{AB}(\\omega) = -\\mathrm{Im}\\, G_{AB}(\\omega + i0)/\\pi`
has the moments :math:`\\int \\omega^n A_{AB}(\\omega)\\, d\\omega =
\\langle [L^n A, B]_\\eta \\rangle` with :math:`L A = [A, H]`.
"""

from __future__ import annotations

import collections

import sympy as sp
from sympy import S

from .core import Expr, _require_auto, antikomutator, as_expr, komutator
from .exactdiag import _fermion_parity, fockmatrix
from .quadratic import _number, avg

__all__ = [
    "liouvillian", "spectralmoments", "eomclosure", "greensfunction",
    "lindbladadjoint", "lindbladclosure", "lindbladmatrix",
]


def _bracket(a, b, odd):
    return antikomutator(a, b) if odd else komutator(a, b)


def liouvillian(a, h, n):
    """The list :math:`[A, [A, H], [[A, H], H], \\ldots]` with up to n
    commutators.

    >>> f = snegspinlessfermionoperators("f")
    >>> eps = snegrealconstants("epsilon")
    >>> liouvillian(f(AN), eps * number(f()), 2)
    [f(AN), epsilon*f(AN), epsilon**2*f(AN)]
    """
    out = [as_expr(a).expand()]
    for _ in range(n):
        out.append(komutator(out[-1], h).expand())
    return out


def spectralmoments(a, b, h, n, average=avg):
    """Moments :math:`\\langle [L^k A, B]_\\eta \\rangle`, k = 0, ..., n, of
    the spectral function of :math:`\\langle\\langle A; B \\rangle\\rangle`.

    ``average`` is a function that returns the expectation value of an
    operator expression; the default :func:`~pysneg.quadratic.avg` gives the
    moments in terms of symbolic expectation values. Examples: ``vev``, or
    ``lambda x: thermalaverage(x, H, orbitals, T)``.
    """
    _require_auto("spectralmoments", a, b, h)
    odd = _fermion_parity(a)
    return [sp.expand(sp.sympify(average(_bracket(x, b, odd).expand())))
            for x in liouvillian(a, h, n)]


def _close(a, rhs, maxoperators):
    """Closure under the linear map rhs: the operator strings O_i generated
    from A and the matrix M with rhs(O_i) = Sum_j M_ij O_j."""
    basis, index, rows = [], {}, {}
    queue = collections.deque()

    def add(s):
        if s not in index:
            if len(basis) >= maxoperators:
                raise ValueError(
                    f"the equations of motion do not close within {maxoperators} operators")
            index[s] = len(basis)
            basis.append(s)
            queue.append(s)

    coef = as_expr(a).expand()
    for s, _ in coef.items():
        add(s)
    while queue:
        m = queue.popleft()
        r = as_expr(rhs(Expr._raw({m: S.One}))).expand()
        rows[m] = r.terms
        for s, _ in r.items():
            add(s)
    n = len(basis)
    M = sp.Matrix(n, n, lambda i, j: rows[basis[i]].get(basis[j], S.Zero))
    return ([Expr._raw({s: S.One}) for s in basis], M,
            [coef.terms.get(s, S.Zero) for s in basis])


def eomclosure(a, h, maxoperators=100):
    """Closed set of equations of motion generated from A.

    Returns ``(ops, M, a)``: the operator monomials :math:`O_i` generated
    from A by repeated commutation with H, the matrix M with
    :math:`[O_i, H] = \\sum_j M_{ij} O_j`, and the coefficients with
    :math:`A = \\sum_i a_i O_i`. A ``ValueError`` is raised if more than
    ``maxoperators`` monomials are generated, as happens for interacting
    Hamiltonians on large systems.

    >>> c = snegfermionoperators("c")
    >>> eps, U = snegrealconstants("epsilon U")
    >>> ops, M = eomclosure(c(AN, UP), eps * number(c()) + U * hubbard(c()))[:2]
    >>> ops
    [c(AN, UP), c(CR, DO)*c(AN, DO)*c(AN, UP)]
    >>> print(M)
    Matrix([[epsilon, U], [0, U + epsilon]])
    """
    _require_auto("eomclosure", a, h)
    _fermion_parity(a)
    return _close(a, lambda o: komutator(o, h), maxoperators)


def _resolvent(z, M, avec, nv):
    """a . (z - M)^-1 . nv"""
    n = M.shape[0]
    if n == 0:
        return S.Zero
    exact = not (M.has(sp.Float) or any(sp.sympify(x).has(sp.Float) for x in avec))
    if not exact and all(x.is_number for x in M):
        # Inexact M: eigendecomposition.
        import numpy as np
        vals, v = np.linalg.eig(np.array(M.tolist(), dtype=complex))
        vinv = np.linalg.inv(v)
        res = S.Zero
        for j in range(n):
            left = sum(sp.sympify(avec[i]) * _number(complex(v[i, j])) for i in range(n))
            right = sum(_number(complex(vinv[j, k])) * sp.sympify(nv[k]) for k in range(n))
            w = sp.expand(left * right)
            if w.is_number:
                w = _number(w) if abs(complex(w)) > 1e-12 else 0
            if w != 0:
                res += w / (z - _number(complex(vals[j])))
        return res
    x = _solve((z * sp.eye(n) - M).T, sp.Matrix(avec))
    g = sum(x[i] * nv[i] for i in range(n))
    if exact and not any(sp.sympify(x).has(sp.Float) for x in nv):
        return sp.cancel(sp.together(g))
    return sp.together(g)


def _solve(A, b):
    """Exact solution of A x = b. The elimination is done in the field of
    rational functions of the symbols (SymPy's DomainMatrix), which avoids
    the growth of unsimplified intermediate expressions."""
    from sympy.polys.matrices import DomainMatrix
    try:
        dA = DomainMatrix.from_Matrix(A.row_join(b)).to_field()
        return dA[:, :-1].lu_solve(dA[:, -1:]).to_Matrix()
    except Exception:  # domains that the polynomial code cannot handle
        return A.LUsolve(b, iszerofunc=lambda e: sp.cancel(e) == 0)


def greensfunction(a, b, h, z, average=avg, maxoperators=100):
    """Green's function :math:`\\langle\\langle A; B \\rangle\\rangle_z` from
    the closed equations of motion.

    With the closure ``(ops, M, a)`` of :func:`eomclosure`, the result is
    :math:`G_{AB}(z) = a \\cdot (z - M)^{-1} \\cdot N`, where
    :math:`N_i = \\langle [O_i, B]_\\eta \\rangle`. The expectation values are
    computed with the function ``average`` (see :func:`spectralmoments`);
    by default they remain symbolic. The result is exact for the given
    averages; it requires that the equations of motion close.

    >>> f = snegspinlessfermionoperators("f")
    >>> eps = snegrealconstants("epsilon")
    >>> z = snegcomplexconstants("z")
    >>> greensfunction(f(AN), f(CR), eps * number(f()), z)
    1/(-epsilon + z)
    """
    _require_auto("greensfunction", a, b, h)
    odd = _fermion_parity(a)
    ops, M, avec = eomclosure(a, h, maxoperators)
    nv = [sp.expand(sp.sympify(average(_bracket(o, b, odd).expand()))) for o in ops]
    return _resolvent(z, M, avec, nv)


# --- open systems: Lindblad master equation -------------------------------------

def _jumps(jumps):
    try:
        return [(g, l) for g, l in jumps]
    except (TypeError, ValueError):
        raise ValueError("the jump operators must be given as a list "
                         "[(g1, L1), (g2, L2), ...]") from None


def _adjoint(a, h, jumps):
    a = as_expr(a)
    res = komutator(h, a) * sp.I
    for g, l in jumps:
        l = as_expr(l)
        ld = l.conj()
        res = res + (ld * a * l - (ld * l * a + a * ld * l) / 2) * g
    return res.expand()


def lindbladadjoint(a, h, jumps):
    """Right-hand side of the equation of motion of the operator A in the
    Heisenberg picture,

    .. math:: \\dot A = i[H, A] + \\sum_k g_k \\left( L_k^\\dagger A L_k
              - \\tfrac12 \\{ L_k^\\dagger L_k, A \\} \\right),

    for the Lindblad master equation :math:`\\dot\\rho = -i[H, \\rho] +
    \\sum_k g_k (L_k \\rho L_k^\\dagger - \\tfrac12 \\{L_k^\\dagger L_k,
    \\rho\\})`. The jump operators are given as a list of pairs
    ``[(g1, L1), (g2, L2), ...]``. The expression holds for jump operators
    and observables of either fermion parity.

    >>> f = snegspinlessfermionoperators("f")
    >>> gamma = snegpositiveconstants("gamma")
    >>> eps = snegrealconstants("epsilon")
    >>> lindbladadjoint(number(f()), eps * number(f()), [(gamma, f(AN))])
    -gamma*f(CR)*f(AN)
    """
    return _adjoint(a, h, _jumps(jumps))


def lindbladclosure(a, h, jumps, maxoperators=100):
    """Closed equations for expectation values under the Lindblad equation.

    Returns ``(ops, M, a)`` with :math:`d\\langle O_i \\rangle/dt = \\sum_j
    M_{ij} \\langle O_j \\rangle` and :math:`A = \\sum_i a_i O_i`; the
    identity operator can be one of the :math:`O_i`.
    """
    jumps = _jumps(jumps)
    _require_auto("lindbladclosure", a, h, *[l for g, l in jumps])
    return _close(a, lambda o: _adjoint(o, h, jumps), maxoperators)


def lindbladmatrix(h, jumps, orbitals=None, subs=None):
    """Matrix of the Lindblad superoperator, :math:`\\dot\\rho = \\mathcal{L}
    \\rho`, acting on the density matrix flattened row by row.

    ``lindbladmatrix(h, jumps)`` takes square matrices of equal dimension d
    for the Hamiltonian and the jump operators. SymPy matrices give a SymPy
    matrix; numerical arrays give a sparse matrix (``scipy.sparse``) of
    dimension :math:`d^2`.

    ``lindbladmatrix(H, jumps, orbitals)`` takes operator expressions and
    builds the matrices in the Fock space of the fermionic orbitals (see
    :func:`~pysneg.exactdiag.fockmatrix`); all parameters must be numbers
    (``subs`` is an optional dict of substitutions).
    """
    jumps = _jumps(jumps)
    if orbitals is not None:
        h = fockmatrix(h, orbitals, subs)
        jumps = [(complex(sp.sympify(g).subs(subs or {})), fockmatrix(l, orbitals, subs))
                 for g, l in jumps]
    if isinstance(h, sp.MatrixBase):
        d = h.shape[0]
        mats = [sp.Matrix(l) for _, l in jumps]
        if any(m.shape != (d, d) for m in [h] + mats):
            raise ValueError("the Hamiltonian and the jump operators must be square "
                             "matrices of equal dimensions")
        one = sp.eye(d)
        kron = sp.kronecker_product
        res = -sp.I * (kron(h, one) - kron(one, h.T))
        for (g, _), l in zip(jumps, mats):
            nn = l.H * l
            res = res + g * (kron(l, l.conjugate()) - (kron(nn, one) + kron(one, nn.T)) / 2)
        return res
    import numpy as np
    from scipy import sparse
    h = sparse.csr_matrix(np.asarray(h, dtype=complex))
    d = h.shape[0]
    mats = [sparse.csr_matrix(np.asarray(l, dtype=complex)) for _, l in jumps]
    if any(m.shape != (d, d) for m in [h] + mats):
        raise ValueError("the Hamiltonian and the jump operators must be square "
                         "matrices of equal dimensions")
    one = sparse.identity(d, dtype=complex, format="csr")
    res = -1j * (sparse.kron(h, one) - sparse.kron(one, h.T))
    for (g, _), l in zip(jumps, mats):
        nn = l.conj().T @ l
        res = res + complex(g) * (sparse.kron(l, l.conj())
                                  - (sparse.kron(nn, one) + sparse.kron(one, nn.T)) / 2)
    return sparse.csr_matrix(res)
