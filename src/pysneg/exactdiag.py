# SPDX-License-Identifier: GPL-2.0-or-later
"""Exact diagonalisation in the Fock space, and the Schrieffer-Wolff
transformation for matrices."""

from __future__ import annotations

import math

import sympy as sp

from .core import Expr, as_expr
from .fock import FockSpace, _all_vectors
from .matrices import matrixrepresentationvcsparse

__all__ = ["fockmatrix", "thermalaverage", "lehmann", "schriefferwolffmatrix"]


# --- finite temperature -------------------------------------------------------

def fockmatrix(op, orbitals, subs=None):
    """Dense numerical matrix (NumPy array) of an operator in the full Fock
    space of the orbitals. The basis vectors are ordered as the binary
    numbers formed by the occupations, vc(0, ..., 0) first."""
    space = orbitals if isinstance(orbitals, FockSpace) else FockSpace(orbitals)
    return matrixrepresentationvcsparse(op, _all_vectors(space), subs=subs).toarray()


def _eigen(h, orbitals, subs):
    import numpy as np
    hm = fockmatrix(h, orbitals, subs)
    if not np.allclose(hm, hm.conj().T):
        raise ValueError("the Hamiltonian is not Hermitian")
    return np.linalg.eigh(hm)


def _weights(e, temperature, tol):
    import numpy as np
    if temperature == 0:
        g = (e < e.min() + tol).astype(float)
        return g / g.sum()
    w = np.exp(-(e - e.min()) / temperature)
    return w / w.sum()


def thermalaverage(x, h, orbitals, temperature, subs=None, tol=1e-10):
    """Thermal average :math:`\\mathrm{Tr}(e^{-H/T} X)/\\mathrm{Tr}\\, e^{-H/T}`
    in the Fock space of the orbitals, by exact diagonalisation.

    The trace runs over all particle numbers, so the chemical potential is
    part of ``h``. For ``temperature = 0`` the result is the ground-state
    expectation value; degenerate ground states (within ``tol``) enter with
    equal weights. All parameters of ``h`` must be numbers; ``subs`` is an
    optional dict of substitutions. The Boltzmann constant is 1.

    The average is linear in ``x``: if the coefficients of ``x`` are not
    numbers, the result is the corresponding combination of the averages of
    its operator strings, a SymPy expression.

    >>> c = snegfermionoperators("c")
    >>> H = -1.0 * number(c()) + 2.0 * hubbard(c())
    >>> round(thermalaverage(number(c()), H, [c()], 0.5), 6)
    1.0
    """
    import numpy as np
    vals, vecs = _eigen(h, orbitals, subs)
    w = _weights(vals, temperature, tol)

    def average(op):
        xm = fockmatrix(op, orbitals, subs)
        res = complex(np.sum(w * np.einsum("in,ij,jn->n", vecs.conj(), xm, vecs)))
        return res.real if abs(res.imag) <= tol * max(1.0, abs(res.real)) else res

    x = as_expr(x)
    if subs:
        x = x.subs(subs)
    if all(c.is_number for c in x.terms.values()):
        return average(x)
    return sum((c * average(Expr._raw({s: sp.S.One})) for s, c in x.items()), sp.S.Zero)


def _fermion_parity(x):
    """1 if every term of x has an odd number of fermion operators, 0 if
    every term has an even number."""
    par = {sum(1 for o in s if o.sp.is_fermion) % 2 for s in as_expr(x).terms}
    if len(par) > 1:
        raise ValueError("the operator has no definite fermion parity")
    return par.pop() if par else 0


def lehmann(a, b, h, orbitals, temperature, subs=None, tol=1e-9):
    """Poles and weights of the retarded Green's function
    :math:`\\langle\\langle A; B \\rangle\\rangle_z = \\sum_j w_j/(z - \\omega_j)`
    (Zubarev notation), by exact diagonalisation.

    With the eigenstates :math:`H|n\\rangle = E_n|n\\rangle` and their
    thermal weights :math:`\\rho_n`, the poles are at
    :math:`\\omega = E_n - E_m` with the weights
    :math:`\\langle m|A|n\\rangle \\langle n|B|m\\rangle (\\rho_m \\pm \\rho_n)`.
    The upper sign (anticommutator Green's function) applies if A is odd in
    the fermion operators, the lower sign (commutator) if it is even.
    Poles closer than ``tol`` are merged, and poles with a weight below
    ``tol`` are omitted. Returns a list of pairs (omega, w),
    sorted by omega. For ``A = c``, ``B = c^dagger`` the weights are the
    spectral weights, which add up to 1.

    >>> c = snegfermionoperators("c")
    >>> H = -0.5 * number(c()) + 2.0 * hubbard(c())
    >>> lehmann(c(AN, UP), c(CR, UP), H, [c()], 0.5)
    [(-0.5, 0.5657849979615658), (1.5, 0.4342150020384342)]
    """
    import numpy as np
    odd = _fermion_parity(a)
    vals, vecs = _eigen(h, orbitals, subs)
    rho = _weights(vals, temperature, tol)
    am = vecs.conj().T @ fockmatrix(a, orbitals, subs) @ vecs
    bm = vecs.conj().T @ fockmatrix(b, orbitals, subs) @ vecs
    occ = rho[:, None] + rho[None, :] if odd else rho[:, None] - rho[None, :]
    w = (am * bm.T * occ).ravel()
    om = (vals[None, :] - vals[:, None]).ravel()
    # Only the sum over the transitions between two degenerate levels is
    # independent of the choice of their eigenvectors, so the threshold is
    # applied to the weight of the merged pole. Here only the contributions
    # at the level of rounding errors are left out.
    keep = np.abs(w) > 1e-6 * tol
    order = np.argsort(om[keep], kind="stable")
    om, w = om[keep][order], w[keep][order]
    out = []
    i = 0
    while i < len(om):
        j = i + 1
        while j < len(om) and abs(om[j] - om[j - 1]) < tol:
            j += 1
        weight = complex(w[i:j].sum())
        if abs(weight) > tol:
            weight = weight.real if abs(weight.imag) <= tol else weight
            out.append((float(om[i:j].mean()), weight))
        i = j
    return out


# --- Schrieffer-Wolff transformation for matrices ----------------------------

def _compositions(n):
    """Ordered tuples of positive integers with sum n."""
    if n == 0:
        return [()]
    return [(k,) + rest for k in range(1, n + 1) for rest in _compositions(n - k)]


def _is_zero(x):
    x = sp.sympify(x)
    if x.is_number:
        return bool(x.is_zero) or complex(x) == 0
    return x == 0 or sp.cancel(x) == 0 or sp.simplify(x) == 0


def schriefferwolffmatrix(H0, V, pind, n, generator=False):
    """Canonical Schrieffer-Wolff transformation for matrices.

    The Hamiltonian is :math:`H = H_0 + V`, and P is the subspace spanned
    by the basis states with the indices ``pind`` (counted from 0), Q its
    complement. :math:`H_0` must not couple P and Q. The anti-Hermitian
    generator :math:`S = S_1 + S_2 + \\ldots` (:math:`S_m` of order m in V)
    is block-off-diagonal and chosen so that
    :math:`H_\\mathrm{eff} = e^{S} H e^{-S}` does not couple P and Q.

    Returns the list of the P blocks of the contributions of order
    0, 1, ..., n to :math:`H_\\mathrm{eff}`. The second-order term is the
    familiar :math:`\\tfrac12 P [S_1, V] P` with
    :math:`(S_1)_{ij} = V_{ij}/(E_i - E_j)` between P and Q. With
    ``generator=True`` the result is the pair (contributions, [S_1, ..., S_n]).

    The matrices can be symbolic (SymPy), in which case :math:`H_0` must be
    diagonal, or numerical; for a numerical non-diagonal :math:`H_0` the P
    and Q blocks are diagonalised first, and the results are given in the
    original basis. Numerical input gives NumPy arrays.
    """
    import numpy as np

    h0, v = sp.Matrix(H0), sp.Matrix(V)
    d = h0.rows
    pind = list(pind)
    if (h0.shape != (d, d) or v.shape != (d, d) or len(set(pind)) != len(pind)
            or not all(isinstance(i, int) and 0 <= i < d for i in pind)):
        raise ValueError("H0 and V must be square matrices of equal dimension, and "
                         "the indices must be distinct and in range")
    if n < 0:
        raise ValueError("the order n must not be negative")
    inp = set(pind)
    q = [i for i in range(d) if i not in inp]
    if not all(_is_zero(h0[i, j]) and _is_zero(h0[j, i]) for i in pind for j in q):
        raise ValueError("H0 couples the subspaces P and Q")
    numeric = all(x.is_number for x in h0) and all(x.is_number for x in v)
    diagonal = all(_is_zero(h0[i, j]) for i in range(d) for j in range(d) if i != j)
    if not diagonal and not numeric:
        raise ValueError("a symbolic H0 must be diagonal")

    if numeric:
        h0n = np.array(h0.tolist(), dtype=complex)
        vt = np.array(v.tolist(), dtype=complex)
        u = None
        if diagonal:
            e = np.diag(h0n).copy()
        else:
            u = np.zeros((d, d), dtype=complex)
            e = np.zeros(d, dtype=complex)
            for blk in (pind, q):
                if blk:
                    hb = h0n[np.ix_(blk, blk)]
                    vals, vecs = np.linalg.eigh((hb + hb.conj().T) / 2)
                    e[blk] = vals
                    u[np.ix_(blk, blk)] = vecs
            vt = u.conj().T @ vt @ u
        mask = np.array([[(i in inp) != (j in inp) for j in range(d)] for i in range(d)])
        scale = max(1.0, float(np.abs(e).max()) if d else 1.0)

        def solve(x):
            den = e[:, None] - e[None, :]
            active = mask & (np.abs(x) > 1e-14 * scale)
            if np.any(active & (np.abs(den) < 1e-12 * scale)):
                raise ZeroDivisionError("resonance: states of P and Q that are coupled "
                                        "by the perturbation are degenerate")
            out = np.zeros_like(x)
            out[active] = x[active] / den[active]
            return out

        def kom(a, b):
            return a @ b - b @ a

        def offdiag(x):
            return np.where(mask, x, 0)

        def pblock(x):
            return x[np.ix_(pind, pind)]

        def back(x):
            if u is None:
                return x
            up = u[np.ix_(pind, pind)]
            return up @ x @ up.conj().T

        def backfull(x):
            return x if u is None else u @ x @ u.conj().T

        def finish(x):
            return x.real.copy() if np.all(np.abs(x.imag) < 1e-14 * scale) else x

        zero = np.zeros((d, d), dtype=complex)
        diag_e = np.diag(e)
    else:
        e = [h0[i, i] for i in range(d)]
        vt = v

        def tg(x):
            return x.applyfunc(sp.cancel)

        def solve(x):
            out = sp.zeros(d, d)
            for i in range(d):
                for j in range(d):
                    if (i in inp) == (j in inp) or _is_zero(x[i, j]):
                        continue
                    den = e[i] - e[j]
                    if _is_zero(den):
                        raise ZeroDivisionError("resonance: states of P and Q that are "
                                                "coupled by the perturbation are degenerate")
                    out[i, j] = sp.cancel(x[i, j] / den)
            return out

        def kom(a, b):
            return tg(a * b - b * a)

        def offdiag(x):
            return sp.Matrix(d, d, lambda i, j: x[i, j] if (i in inp) != (j in inp) else 0)

        def pblock(x):
            return x.extract(pind, pind)

        def back(x):
            return x

        backfull = finish = back
        zero = sp.zeros(d, d)
        diag_e = sp.diag(*e)

    S, C, R = {}, {}, {1: vt}
    cache = {}

    def nested(comp, tag, base):
        """[S_c1, [S_c2, ... [S_ck, base]]]"""
        if not comp:
            return base
        key = (comp, tag)
        if key not in cache:
            cache[key] = kom(S[comp[0]], nested(comp[1:], tag, base))
        return cache[key]

    heff = [finish(back(pblock(diag_e)))]
    for m in range(1, n + 1):
        if m > 1:
            tot = zero
            for c in _compositions(m):
                if len(c) > 1:
                    tot = tot + nested(c[:-1], ("C", c[-1]), C[c[-1]]) / math.factorial(len(c))
            for c in _compositions(m - 1):
                tot = tot + nested(c, "V", vt) / math.factorial(len(c))
            R[m] = tot if numeric else tg(tot)
        heff.append(finish(back(pblock(R[m]))))
        if m < n or generator:
            od = offdiag(R[m])
            C[m] = -od
            S[m] = solve(od)
    if generator:
        return heff, [finish(backfull(S[m])) for m in range(1, n + 1)]
    return heff
