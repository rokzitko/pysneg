# SPDX-License-Identifier: GPL-2.0-or-later
"""Quadratic forms, Bogoliubov transformations and mean-field theory.

A quadratic Hamiltonian of n modes :math:`a_i` is written in the
Bogoliubov-de Gennes (BdG) form

.. math:: H = \\tfrac12 \\Psi^\\dagger M \\Psi + E_0, \\qquad
          \\Psi = (a_1, \\ldots, a_n, a_1^\\dagger, \\ldots, a_n^\\dagger).

For fermions :math:`M = \\begin{pmatrix} h & \\Delta \\\\ \\Delta^\\dagger & -h^T
\\end{pmatrix}` with :math:`\\Delta^T = -\\Delta`; for bosons
:math:`M = \\begin{pmatrix} A & B \\\\ B^* & A^* \\end{pmatrix}` with
:math:`B^T = B`. A Bogoliubov transformation :math:`\\Psi = T \\Phi`,
:math:`\\Phi = (\\gamma_1, \\ldots, \\gamma_n, \\gamma_1^\\dagger, \\ldots)`, with
:math:`T = \\begin{pmatrix} U & V^* \\\\ V & U^* \\end{pmatrix}` gives
:math:`H = \\sum_m \\epsilon_m \\gamma_m^\\dagger \\gamma_m + E_\\mathrm{gs}`, where
:math:`E_\\mathrm{gs} = E_0 - \\tfrac12 \\sum_m \\epsilon_m` for fermions and
:math:`E_0 + \\tfrac12 \\sum_m \\epsilon_m` for bosons.

Modes are given as a list whose elements are operator families or orbitals
(``c(1)`` stands for the two modes :math:`c_{1\\uparrow}`,
:math:`c_{1\\downarrow}`, in this order), or functions ``t -> expression``
of ``t = CR, AN`` for modes that are linear combinations of operators.
"""

from __future__ import annotations

import warnings

import sympy as sp
from sympy import S

from .core import (AN, BOSON, CR, FERMION, Expr, Orbital, Species, _acmt, _cmt,
                   _orbital, _require_auto, _single_op, antikomutator, as_expr,
                   komutator)
from .ops import _spins

__all__ = [
    "Avg", "avg", "replaceavg", "replaceops",
    "quadraticoperator", "quadraticform", "bogoliubov", "bogoliubovrules",
    "gaussianaverage", "meanfield", "meanfieldsolve",
]

_TOL = 1e-10


# --- expectation values as symbols --------------------------------------------

class Avg(sp.Symbol):
    """The expectation value :math:`\\langle o_1 o_2 \\cdots \\rangle` of a
    canonically ordered operator string, as a SymPy symbol. Created by
    :func:`avg`; the operators are in the attribute ``ops``."""

    __slots__ = ("ops",)

    def __new__(cls, ops):
        ops = tuple(ops)
        obj = sp.Symbol.__new__(cls, "<" + "*".join(map(repr, ops)) + ">")
        obj.ops = ops
        return obj

    def __getnewargs_ex__(self):
        return ((self.ops,), {})

    def __reduce_ex__(self, protocol):
        return (Avg, (self.ops,))

    @property
    def operator(self):
        """The operator string as an expression."""
        return Expr._raw({self.ops: S.One})

    def _eval_conjugate(self):
        return avg(self.operator.conj())

    def _latex(self, printer):
        from .latex import snegtex
        return r"\langle " + snegtex(self.operator) + r" \rangle"


def _nosums(x, name):
    """Functions that work with explicit sets of modes reject symbolic sums."""
    x = as_expr(x)
    if x._summed():
        raise ValueError(f"symbolic sums are not supported by {name}; use bdghamiltonian for "
                         "momentum-space Hamiltonians or sumCluster for finite clusters")
    return x


def avg(x):
    """Expectation value of an operator expression in an unspecified state.

    ``avg`` is linear: the result is a SymPy expression in which every
    operator string is represented by a symbol (:class:`Avg`), e.g.
    ``avg(number(d()))`` is ``<d(CR, DO)*d(AN, DO)> + <d(CR, UP)*d(AN, UP)>``.
    The expectation value of a single fermion operator is 0, and
    ``conjugate(avg(x)) == avg(conj(x))``. Use :func:`replaceavg` to insert
    values.

    >>> c = snegfermionoperators("c")
    >>> avg(2 * number(c(1), UP) + 3)
    2*<c(CR, 1, UP)*c(AN, 1, UP)> + 3
    """
    res = S.Zero
    for s, c in _nosums(x, "avg").items():
        if not s:
            res += c
        elif len(s) == 1 and s[0].sp.is_fermion:
            continue
        else:
            res += c * Avg(s)
    return res


def _map_scalar(x, f):
    if isinstance(x, Expr):
        return x.map_coeffs(f)
    if isinstance(x, sp.MatrixBase):
        return x.applyfunc(f)
    if isinstance(x, dict):
        return {k: _map_scalar(v, f) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_map_scalar(y, f) for y in x)
    return f(sp.sympify(x))


def replaceavg(x, average):
    """Replace the expectation-value symbols in ``x`` by numbers.

    ``average`` is a function of an operator expression that returns its
    expectation value, e.g. ``vev`` or
    ``lambda o: thermalaverage(o, H, orbitals, T)``, or a dict that maps the
    symbols to values. ``x`` can be a scalar, an operator expression, a
    matrix or a list of these.
    """
    def f(c):
        syms = [s for s in c.free_symbols if isinstance(s, Avg)]
        if not syms:
            return c
        if isinstance(average, dict):
            rules = {s: average[s] for s in syms if s in average}
        else:
            rules = {s: average(s.operator) for s in syms}
        return c.xreplace({s: sp.sympify(v) for s, v in rules.items()})
    return _map_scalar(x, f)


def replaceops(x, rules):
    """Replace single operators in an expression by operator expressions.

    ``rules`` is a dict ``{operator: expression}`` whose keys are single
    operators, e.g. the result of :func:`bogoliubovrules`, or a function
    that maps an operator to its replacement (or None), e.g. the result of
    ``fourierrules``. Operators without a rule are kept.
    """
    from .spin import mapoperators
    if callable(rules):
        return mapoperators(x, rules)
    rules = {_single_op(k): as_expr(v) for k, v in rules.items()}
    return mapoperators(x, rules.get)


# --- modes ----------------------------------------------------------------------

def _modes(specs):
    """List of functions t -> expression, one for each mode."""
    if isinstance(specs, (Species, Orbital)):
        specs = [specs]
    modes = []
    for s in specs:
        if isinstance(s, (Species, Orbital)):
            orb = _orbital(s)
            if orb.species.is_fermion and not orb.species.spinless:
                for sigma in _spins(orb.species):
                    modes.append(lambda t, orb=orb, sigma=sigma: orb(t, sigma))
            else:
                modes.append(lambda t, orb=orb: orb(t))
        elif callable(s):
            modes.append(lambda t, s=s: as_expr(s(t)))
        else:
            raise TypeError(f"invalid mode {s!r}")
    if not modes:
        raise ValueError("the list of modes is empty")
    return modes


def _statistics(modes):
    kinds = {sp_.kind for m in modes for sp_ in m(AN).species()}
    if kinds == {FERMION}:
        return FERMION
    if kinds == {BOSON}:
        return BOSON
    raise ValueError("the modes must be all fermionic or all bosonic")


def _setup(specs):
    modes = _modes(specs)
    return modes, _statistics(modes)


def _stat_name(kind):
    k = str(kind).lower()
    if k not in (FERMION, BOSON):
        raise ValueError('the statistics must be "fermion" or "boson"')
    return k


def _eta(stat, n):
    return [1] * n + ([-1] * n if stat == BOSON else [1] * n)


def _is_small(x, scale=1.0):
    """Vanishes exactly, or within rounding errors for inexact numbers."""
    x = sp.sympify(x)
    if x.is_number and x.has(sp.Float):
        return abs(complex(x)) < _TOL * scale
    return x == 0 or sp.simplify(x) == 0


def _chop(x):
    """Drop terms whose coefficients are rounding errors of inexact numbers."""
    return x.map_coeffs(lambda c: 0 if c.is_number and c.has(sp.Float)
                        and abs(complex(c)) < _TOL else c)


def _single_terms(x, stat):
    """List of (operator, coefficient) if x is a sum of single fermion
    (boson) operators with automatic ordering, otherwise None."""
    out = []
    for s, v in x.terms.items():
        if len(s) != 1 or not s[0].auto or s[0].sp.kind != stat:
            return None
        out.append((s[0], v))
    return out


def _scalar(x, what):
    x = as_expr(x)
    if not x.is_scalar:
        raise ValueError(what.format(x))
    return x.scalar_part()


# --- quadratic operators and quadratic forms -----------------------------------

def quadraticoperator(M, modes, E0=0):
    """Operator defined by a matrix.

    For a :math:`2n \\times 2n` matrix the result is the BdG form
    :math:`\\tfrac12 \\Psi^\\dagger M \\Psi + E_0`; for an :math:`n \\times n`
    matrix it is :math:`\\sum_{ij} M_{ij} a_i^\\dagger a_j + E_0`.
    """
    modes = _modes(modes)
    n = len(modes)
    M = sp.Matrix(M)
    res = Expr(E0)
    if M.shape == (2 * n, 2 * n):
        psi = [m(AN) for m in modes] + [m(CR) for m in modes]
        psid = [m(CR) for m in modes] + [m(AN) for m in modes]
        for i in range(2 * n):
            for j in range(2 * n):
                if M[i, j] != 0:
                    res = res + psid[i] * psi[j] * (M[i, j] / 2)
    elif M.shape == (n, n):
        for i in range(n):
            for j in range(n):
                if M[i, j] != 0:
                    res = res + modes[i](CR) * modes[j](AN) * M[i, j]
    else:
        raise ValueError(f"the matrix dimension {M.shape} does not match {n} modes")
    return res.expand()


def quadraticform(H, modes, bdg=True, linear=False, check=True):
    """Matrix of a Hamiltonian that is quadratic in the given modes.

    Returns ``(M, E0)`` with :math:`H = \\tfrac12 \\Psi^\\dagger M \\Psi + E_0`
    (see the module documentation for the structure of the
    :math:`2n \\times 2n` matrix M). With ``bdg=False`` the Hamiltonian must
    conserve the particle number, and the result is ``(h, E0)`` with
    :math:`H = \\sum_{ij} h_{ij} a_i^\\dagger a_j + E_0`. For bosons,
    ``linear=True`` admits terms :math:`\\sum_i (f_i a_i^\\dagger + g_i a_i)`
    and returns ``(M, f, E0)``.

    The matrix elements are obtained as
    :math:`M_{pq} = \\eta_p \\eta_q [\\Psi_p, [H, \\Psi_q^\\dagger]]_\\mp` with
    the anticommutator and :math:`\\eta = 1` for fermions and the commutator
    and :math:`\\eta = (1, \\ldots, 1, -1, \\ldots, -1)` for bosons. A
    ``ValueError`` is raised if H is not a quadratic form of the modes; a
    warning is issued if the form is not Hermitian (``check=True``).

    >>> f = snegspinlessfermionoperators("f")
    >>> t, eps = snegrealconstants("t epsilon")
    >>> M, E0 = quadraticform(eps * number(f(1)) - t * hop(f(1), f(2)), [f(1), f(2)])
    >>> print(M[:2, :2])
    Matrix([[epsilon, -t], [-t, 0]])
    >>> E0
    epsilon/2
    """
    _require_auto("quadraticform", H)
    modes, stat = _setup(modes)
    n = len(modes)
    H = _nosums(H, "quadraticform").expand()
    psi = [m(AN) for m in modes] + [m(CR) for m in modes]
    psid = [m(CR) for m in modes] + [m(AN) for m in modes]
    eta = _eta(stat, n)
    bracket = komutator if stat == BOSON else antikomutator
    # The scalar term commutes with all operators; in a mean-field Hamiltonian
    # it is a long sum of products of averages
    Hop = Expr._raw({s: v for s, v in H.terms.items() if s})
    cols = [komutator(Hop, p).expand() for p in psid]
    # Sums of single operators: the bracket then follows from the elementary
    # (anti)commutators, without products of expressions
    elementary = _cmt if stat == BOSON else _acmt
    lpsi = [_single_terms(p, stat) for p in psi]
    M = sp.zeros(2 * n, 2 * n)
    for j in range(2 * n):
        lcol = _single_terms(cols[j], stat)
        for i in range(2 * n):
            if lcol is not None and lpsi[i] is not None:
                M[i, j] = sp.expand(eta[i] * eta[j] * sum(
                    (a * b * elementary(o1, o2) for o1, a in lpsi[i] for o2, b in lcol),
                    S.Zero))
                continue
            M[i, j] = _scalar(
                (bracket(psi[i], cols[j]) * (eta[i] * eta[j])).expand(),
                "the Hamiltonian contains terms that are not quadratic in the "
                "modes (higher-order terms or products with other operators): {}")
    rest = _chop((H - quadraticoperator(M, modes)).expand())
    f = [S.Zero] * n
    g = [S.Zero] * n
    if stat == FERMION:
        if not rest.is_scalar:
            if any(len(s) == 1 for s in rest.terms):
                raise ValueError("the Hamiltonian contains terms linear in the fermion operators")
            raise ValueError("the Hamiltonian contains terms that are not quadratic "
                             f"forms of the given modes: {rest}")
    else:
        msg = "the Hamiltonian contains terms that are not quadratic forms of the given modes: {}"
        f = [_scalar(_chop(komutator(m(AN), rest).expand()), msg) for m in modes]
        g = [_scalar(_chop(komutator(rest, m(CR)).expand()), msg) for m in modes]
        for i, m in enumerate(modes):
            rest = rest - m(CR) * f[i] - m(AN) * g[i]
        rest = _chop(rest.expand())
        if not rest.is_scalar:
            raise ValueError(msg.format(rest))
        if any(x != 0 for x in f + g) and not linear:
            raise ValueError("the Hamiltonian contains terms linear in the boson "
                             "operators; use linear=True")
    E0 = rest.scalar_part()
    if check:
        dev = list(M - M.H) + [gi - sp.conjugate(fi) for fi, gi in zip(f, g)]
        if not all(_is_small(x) for x in dev):
            warnings.warn("the quadratic form is not Hermitian", stacklevel=2)
    if not bdg:
        if any(x != 0 for x in M[:n, n:]):
            raise ValueError("the Hamiltonian contains anomalous terms; use bdg=True")
        h = M[:n, :n]
        E0 = sp.expand(E0 + (1 if stat == BOSON else -1) * h.trace() / 2)
        M = h
    return (M, f, E0) if linear else (M, E0)


# --- Bogoliubov transformation --------------------------------------------------

def _numeric(M):
    """NumPy array of a matrix of numbers, or None if it contains symbols."""
    import numpy as np
    if isinstance(M, np.ndarray):
        return M.astype(complex)
    M = sp.Matrix(M)
    if not all(x.is_number for x in M):
        return None
    return np.array(M.tolist(), dtype=complex)


def _phconj(x, n):
    """Particle-hole conjugate C x = tau_x x^* of a column vector."""
    import numpy as np
    return np.concatenate([x[n:].conj(), x[:n].conj()])


def _columns(cols, n):
    import numpy as np
    return np.array(list(cols) + [_phconj(x, n) for x in cols]).T


def _bogoliubov_fermion(M, n, tol0, mom=False):
    import numpy as np
    M = (M + M.conj().T) / 2
    vals, vecs = np.linalg.eigh(M)
    tol = tol0 * max(1.0, np.max(np.abs(vals)))
    pos = [i for i, v in enumerate(vals) if v > tol]
    neg = [i for i, v in enumerate(vals) if v < -tol]
    zero = [i for i, v in enumerate(vals) if abs(v) <= tol]
    if len(pos) > n or len(neg) > n:
        raise ValueError(f"the matrix does not have {n} eigenvalues of each sign")
    if mom:
        # zero modes are assigned to the particle columns first
        part = pos + zero[:n - len(pos)]
        hole = neg + zero[n - len(pos):]
        part.sort(key=lambda i: vals[i])
        hole.sort(key=lambda i: -vals[i])
        return vals[part + hole], vecs[:, part + hole]
    cols = [vecs[:, i] for i in pos]
    eps = [vals[i] for i in pos]
    if zero:
        # Zero modes: a basis invariant under C, combined into pairs.
        w = []
        for i in zero:
            x = vecs[:, i]
            for v in (x + _phconj(x, n), 1j * (x - _phconj(x, n))):
                for u in w:
                    v = v - u * np.vdot(u, v)
                nrm = np.linalg.norm(v)
                if nrm > 1e-6:
                    w.append(v / nrm)
        if len(w) != len(zero):
            raise ValueError("the zero modes of the matrix do not respect its "
                             "particle-hole symmetry")
        for j in range(len(zero) // 2):
            cols.append((w[2 * j] + 1j * w[2 * j + 1]) / np.sqrt(2))
            eps.append(0.0)
    order = np.argsort(eps, kind="stable")
    return np.array(eps)[order], _columns([cols[i] for i in order], n)


def _bogoliubov_boson(M, n, tol0, mom=False):
    # Colpa, Physica A 93, 327 (1978): M = K^dagger K, W = K eta K^dagger,
    # T = K^-1 U |L|^(1/2) with the eigenvectors U and eigenvalues L of W.
    import numpy as np
    M = (M + M.conj().T) / 2
    if np.min(np.linalg.eigvalsh(M)) <= tol0 * max(1.0, np.max(np.abs(M))):
        raise ValueError("the bosonic BdG matrix is not positive definite "
                         "(dynamical instability or zero modes)")
    eta = np.diag(_eta(BOSON, n)).astype(float)
    K = np.linalg.cholesky(M).conj().T
    Ki = np.linalg.inv(K)
    W = K @ eta @ K.conj().T
    vals, vecs = np.linalg.eigh((W + W.conj().T) / 2)
    pos = [i for i, v in enumerate(vals) if v > 0]
    neg = [i for i, v in enumerate(vals) if v < 0]
    if len(pos) != n or len(neg) != n:
        raise ValueError("the bosonic BdG matrix is not positive definite "
                         "(dynamical instability or zero modes)")
    if mom:
        order = sorted(pos, key=lambda i: vals[i]) + sorted(neg, key=lambda i: -vals[i])
        eps = np.abs(vals[order])
        return eps, Ki @ vecs[:, order] @ np.diag(np.sqrt(eps))
    eps = vals[pos]
    cols = (Ki @ vecs[:, pos] @ np.diag(np.sqrt(eps))).T
    return eps, _columns(list(cols), n)


def _bogoliubov_symbolic(M, n, boson, mom=False):
    """Blocks of the graph of nonzero matrix elements, each with at most two
    indexes. Returns (eps, T, conjugate of T); the conjugate is formed
    assuming real diagonal elements and real energies. With mom, all 2n
    eigenvectors are returned as columns (particle columns, then hole
    columns) with the diagonal elements of T^dagger M T."""
    M = sp.Matrix(M)
    N = 2 * n
    comp = list(range(N))

    def find(i):
        while comp[i] != i:
            i = comp[i]
        return i

    for i in range(N):
        for j in range(i + 1, N):
            if not (M[i, j] == 0 or sp.simplify(M[i, j]) == 0):
                comp[find(j)] = find(i)
    blocks = {}
    for i in range(N):
        blocks.setdefault(find(i), []).append(i)
    blocks = sorted(blocks.values())
    big = [b for b in blocks if len(b) > 2]
    if big:
        raise ValueError("symbolic BdG matrices are supported only if they decompose "
                         f"into blocks of at most two modes; the block {big[0]} is larger")

    def unit(k):
        v = sp.zeros(N, 1)
        v[k] = 1
        return v

    def kind(k):
        return "p" if k < n else "h"

    cols = []       # (kind, label, energy, x, x^*)
    for c in blocks:
        if len(c) == 1:
            i, = c
            cols.append((kind(i), i, M[i, i], unit(i), unit(i)))
            continue
        i, j = c
        a, b, d = M[i, i], M[j, j], M[i, j]
        dc = sp.conjugate(d)
        if kind(i) == kind(j) or not boson:
            s, dl = (a + b) / 2, (a - b) / 2
            e = sp.sqrt(dl ** 2 + d * dc)
            u, v = sp.sqrt((e + dl) / (2 * e)), 1 / sp.sqrt(2 * e * (e + dl))
            k1, k2 = (kind(i), kind(j)) if kind(i) == kind(j) else ("p", "h")
            cols.append((k1, i, s + e, u * unit(i) + v * dc * unit(j), u * unit(i) + v * d * unit(j)))
            cols.append((k2, j, s - e, -v * d * unit(i) + u * unit(j), -v * dc * unit(i) + u * unit(j)))
        else:
            s, dl = (a - b) / 2, (a + b) / 2
            e = sp.sqrt(dl ** 2 - d * dc)
            u, v = sp.sqrt((dl + e) / (2 * e)), -1 / sp.sqrt(2 * e * (dl + e))
            cols.append(("p", i, s + e, u * unit(i) + v * dc * unit(j), u * unit(i) + v * d * unit(j)))
            cols.append(("h", j, e - s, v * d * unit(i) + u * unit(j), v * dc * unit(i) + u * unit(j)))
    part = sorted((c for c in cols if c[0] == "p"), key=lambda c: c[1])
    if len(part) != n:
        raise ValueError(f"the matrix does not have {n} quasiparticle modes")
    if mom:
        both = part + sorted((c for c in cols if c[0] == "h"), key=lambda c: c[1])
        return ([c[2] for c in both], sp.Matrix.hstack(*[c[3] for c in both]),
                sp.Matrix.hstack(*[c[4] for c in both]))

    def rot(v):
        return sp.Matrix(list(v[n:]) + list(v[:n]))

    T = sp.Matrix.hstack(*[c[3] for c in part], *[rot(c[4]) for c in part])
    Tc = sp.Matrix.hstack(*[c[4] for c in part], *[rot(c[3]) for c in part])
    return [c[2] for c in part], T, Tc


def _ph_symmetric(M, n, boson):
    import numpy as np
    num = _numeric(M)
    if num is not None:
        tx = np.roll(num.conj(), (n, n), axis=(0, 1))
        return np.max(np.abs(tx + (-1 if boson else 1) * num)) < _TOL * max(1.0, np.max(np.abs(num)))
    M = sp.Matrix(M)
    tx = sp.Matrix(2 * n, 2 * n, lambda i, j: sp.conjugate(M[(i + n) % (2 * n), (j + n) % (2 * n)]))
    return all(_is_small(x) for x in tx + (-1 if boson else 1) * M)


def _bogoliubov(M, stat, tol, mom=False):
    """(eps, T, conjugate of T); NumPy arrays for numerical matrices. With
    mom, M is a Bloch BdG matrix H(k)."""
    import numpy as np
    shape = np.shape(M) if isinstance(M, np.ndarray) else sp.Matrix(M).shape
    if shape[0] != shape[1] or shape[0] % 2:
        raise ValueError("the BdG matrix must be a square matrix of even dimension")
    n = shape[0] // 2
    boson = stat == BOSON
    if not mom and not _ph_symmetric(M, n, boson):
        raise ValueError("the matrix does not have the particle-hole symmetry of the "
                         "BdG matrix of the modes (a, a^dagger); for Bloch BdG matrices "
                         "H(k) use momentum=True")
    num = _numeric(M)
    if num is None:
        return _bogoliubov_symbolic(M, n, boson, mom)
    eps, T = (_bogoliubov_boson if boson else _bogoliubov_fermion)(num, n, tol, mom)
    return eps, T, T.conj()


def bogoliubov(M, modes, tol=1e-10, momentum=False):
    """Bogoliubov transformation of a quadratic Hamiltonian.

    ``bogoliubov(M, "fermion")`` or ``bogoliubov(M, "boson")`` takes the BdG
    matrix M of the modes :math:`\\Psi = (a, a^\\dagger)` and returns
    ``(eps, T)``: the quasiparticle energies :math:`\\epsilon_m \\ge 0` in
    increasing order and the matrix T with :math:`\\Psi = T \\Phi`, so that
    :math:`T^\\dagger M T = \\mathrm{diag}(\\epsilon, -\\epsilon)` (fermions,
    T unitary) or :math:`\\mathrm{diag}(\\epsilon, \\epsilon)` (bosons,
    :math:`T^\\dagger \\eta T = \\eta`).

    ``bogoliubov(H, modes)`` takes an operator expression and the list of
    modes and returns ``(eps, T, Egs)`` with the ground-state energy Egs.

    Matrices of numbers are diagonalised numerically (NumPy arrays are
    returned). Symbolic matrices are supported if they decompose into blocks
    of at most two indices, e.g. the BCS problem; the energies are then
    listed in the order of the modes and are not sorted, and a mode of
    negative energy is not exchanged with its hole partner. Egs is then the
    energy of the state annihilated by all quasiparticle operators, which is
    the ground state only if all energies are non-negative.

    With ``momentum=True``, M is a Bloch BdG matrix :math:`H(k)` of
    :math:`\\Psi_k = (c_k, c_{-k}^\\dagger)` from
    :func:`~pysneg.momentum.bdghamiltonian`, whose particle-hole symmetry
    relates k and -k. All 2n columns of T are then eigenvectors of
    :math:`H(k)` (fermions) or of :math:`\\eta H(k)` (bosons), and ``eps``
    lists the 2n diagonal elements of :math:`T^\\dagger H(k) T`: the
    energies of :math:`\\gamma_k` in increasing order, followed by
    :math:`-\\epsilon(-k)` (fermions) or :math:`\\epsilon(-k)` (bosons).

    >>> c = snegfermionoperators("c")
    >>> eps = snegrealconstants("epsilon")
    >>> Delta = snegpositiveconstants("Delta")
    >>> energies, T, Egs = bogoliubov(eps * number(c()) + Delta * bcs(c()), [c()])
    >>> energies
    [sqrt(Delta**2 + epsilon**2), sqrt(Delta**2 + epsilon**2)]
    >>> Egs
    epsilon - sqrt(Delta**2 + epsilon**2)
    """
    if isinstance(modes, str):
        eps, T, _ = _bogoliubov(M, _stat_name(modes), tol, bool(momentum))
        return eps, T
    if momentum:
        raise ValueError("momentum=True requires a Bloch BdG matrix and the statistics "
                         '("fermion" or "boson")')
    modes, stat = _setup(modes)
    Mq, E0 = quadraticform(M, modes)
    eps, T, _ = _bogoliubov(Mq, stat, tol)
    egs = E0 + (1 if stat == BOSON else -1) * sum(eps) / 2
    return eps, T, _number(egs)


def _number(x, tol=_TOL):
    """A Python float (or complex) for numerical results, SymPy otherwise."""
    x = sp.sympify(x)
    if not (x.is_number and x.has(sp.Float)):
        return x
    z = complex(x)
    return z.real if abs(z.imag) <= tol * max(1.0, abs(z.real)) else z


def bogoliubovrules(T, modes, qp):
    """Replacement rules for the Bogoliubov transformation :math:`\\Psi = T \\Phi`.

    ``qp`` is the family of the quasiparticle operators, bosons or spinless
    fermions; the quasiparticle m (counted from 1) is ``qp(CR, m)``,
    ``qp(AN, m)``. ``qp`` can also be a list of modes. The modes must be
    single operators. Returns a dict for :func:`replaceops`:
    :math:`a_i \\to \\sum_m (T_{i,m} \\gamma_m + T_{i,n+m} \\gamma_m^\\dagger)`
    and the conjugate relation for :math:`a_i^\\dagger`.
    """
    modes, stat = _setup(modes)
    n = len(modes)
    T = sp.Matrix(T)
    if T.shape != (2 * n, 2 * n):
        raise ValueError(f"the matrix dimension {T.shape} does not match {n} modes")
    if isinstance(qp, Species):
        if not (qp.is_boson or qp.spinless):
            raise ValueError("the quasiparticle operators must be bosons or spinless fermions")
        gm = [lambda t, m=m: qp(t, m) for m in range(1, n + 1)]
    else:
        gm = _modes(qp)
    if len(gm) != n:
        raise ValueError(f"the quasiparticle operators do not give {n} modes")
    rules = {}
    for i, mode in enumerate(modes):
        for t, row in ((AN, i), (CR, n + i)):
            _single_op(mode(t))
            rules[mode(t)] = sum((gm[m](AN) * T[row, m] + gm[m](CR) * T[row, n + m]
                                  for m in range(n)), Expr(0))
    return rules


# --- Gaussian states --------------------------------------------------------------

def _occupation(stat, eps, temperature):
    if temperature == 0:
        return 0
    x = sp.exp(sp.sympify(eps) / temperature)
    return 1 / (x - 1) if stat == BOSON else 1 / (x + 1)


def _correlation(M, stat, temperature, tol=_TOL, mom=False):
    """Correlation matrix G_pq = <Psi_p Psi_q^dagger> at the given temperature.

    For fermions with a numerical M, G = (1 + exp(-M/T))^-1 directly (zero
    modes are half occupied at T = 0). Otherwise G = T D T^dagger with the
    occupations of the columns of T; at T = 0 symbolic quasiparticle
    energies of particle columns are assumed positive. With mom, M is a
    Bloch BdG matrix H(k)."""
    import numpy as np
    num = _numeric(M)
    if stat == FERMION and num is not None:
        num = (num + num.conj().T) / 2
        vals, vecs = np.linalg.eigh(num)
        if temperature == 0:
            g = np.where(vals > tol, 1.0, np.where(vals < -tol, 0.0, 0.5))
        else:
            g = 1.0 / (1.0 + np.exp(-vals / float(temperature)))
        return vecs @ np.diag(g) @ vecs.conj().T
    eps, T, Tc = _bogoliubov(M, stat, tol, mom)
    n = len(eps) // 2 if mom else len(eps)
    if num is not None:
        occ = np.zeros(len(eps)) if temperature == 0 else 1.0 / (np.exp(eps / float(temperature)) - 1.0)
        d = np.concatenate([1 + occ[:n], occ[n:]] if mom else [1 + occ, occ])
        return T @ np.diag(d) @ T.conj().T
    occ = [_occupation(stat, e, temperature) for e in eps]
    if not mom:
        d = [(1 + o if stat == BOSON else 1 - o) for o in occ] + occ
    elif stat == BOSON:
        d = [1 + o for o in occ[:n]] + occ[n:]
    elif temperature == 0:
        d = [1] * n + [0] * n
    else:
        d = [1 - o for o in occ]
    return T * sp.diag(*d) * Tc.T


def _index(modes):
    """Positions (p, q) of every mode operator as Psi_p and as Psi_q^dagger."""
    n = len(modes)
    idx = {}
    for i, m in enumerate(modes):
        try:
            idx[_single_op(m(AN))] = (i, n + i)
            idx[_single_op(m(CR))] = (n + i, i)
        except ValueError:
            raise ValueError("the modes must be single operators") from None
    return idx


def _parity(o):
    return 1 if o.sp.is_fermion else 0


def _wick(ops, con):
    """Wick's theorem with the contraction function con(o1, o2)."""
    if not ops:
        return 1
    if len(ops) % 2:
        return 0
    first = ops[0]
    res = 0
    sign = 1
    for j in range(1, len(ops)):
        c = con(first, ops[j])
        if not _zero(c):
            res = res + (sign if _parity(ops[j]) else 1) * c * _wick(ops[1:j] + ops[j + 1:], con)
        if _parity(ops[j]):
            sign = -sign
    return res


def _zero(c):
    return isinstance(c, (int, float, complex, sp.Basic)) and c == 0


def _bloch_index(modes):
    """Positions (p, q) of the operators of Psi_k = (c_k, c_-k^dagger): the
    operator is Psi_p or Psi_q^dagger (None otherwise)."""
    idx = {}
    for i, m in enumerate(modes):
        try:
            psi, psid = _single_op(m(AN)), _single_op(m(CR))
        except ValueError:
            raise ValueError("the modes must be single operators") from None
        idx[psi] = (i, idx.get(psi, (None, None))[1])
        idx[psid] = (idx.get(psid, (None, None))[0], i)
    return idx


def _gaussian(expr, idx, G, eta=None, boson=False):
    def con(o1, o2):
        (p1, q1), (p2, q2) = idx[o1], idx[o2]
        if p1 is not None and q2 is not None:
            return G[p1, q2]
        if q1 is not None and p2 is not None:
            # <Psi_q^dagger Psi_p> = delta_pq - G_pq (fermions) or
            # G_pq - eta_p delta_pq (bosons)
            if boson:
                return G[p2, q1] - (eta[p2] if p2 == q1 else 0)
            return (1 if p2 == q1 else 0) - G[p2, q1]
        return 0

    res = S.Zero
    for s, c in _nosums(expr, "gaussianaverage").terms.items():
        missing = [o for o in s if o not in idx]
        if missing:
            raise ValueError(f"the operator {missing[0]!r} is not one of the modes")
        res += c * _wick(s, con)
    return _number(res)


def gaussianaverage(expr, M, modes, temperature, tol=1e-10, momentum=None, indexposition=1):
    """Expectation value in the thermal state of a quadratic Hamiltonian.

    ``M`` is the BdG matrix of the modes (as returned by
    :func:`quadraticform`) or the quadratic Hamiltonian itself. The average
    of ``expr``, an expression of any order in the mode operators or a list
    of such expressions, is obtained with Wick's theorem from the
    correlation matrix :math:`G_{pq} = \\langle \\Psi_p \\Psi_q^\\dagger
    \\rangle` at the given temperature (:math:`k_B = 1`; ``temperature=0``
    is the ground state, with zero modes of fermions half occupied). The
    modes must be single operators.

    With ``momentum=k`` (a declared momentum index), the system is
    translation invariant: ``M`` is the Bloch BdG matrix :math:`H(k)` from
    :func:`~pysneg.momentum.bdghamiltonian` or the momentum-space
    Hamiltonian, and ``modes`` are orbital templates as in that function
    (with the momentum at the index position ``indexposition``). The
    averages are taken in the thermal state of :math:`\\tfrac12 \\Psi_k^\\dagger
    H(k) \\Psi_k` with :math:`\\Psi_k = (c_k, c_{-k}^\\dagger)`; ``expr``
    contains operators with the momenta k and -k.

    >>> f = snegspinlessfermionoperators("f")
    >>> round(gaussianaverage(number(f()), 0.5 * number(f()), [f()], 0.25), 6)
    0.119203
    """
    import numpy as np
    if momentum is None:
        modes, stat = _setup(modes)
        n = len(modes)
        if isinstance(M, Expr):
            M = quadraticform(M, modes)[0]
        idx = _index(modes)
    else:
        from .momentum import _bdgmodes, bdghamiltonian
        from .sums import momentumindexQ
        if not momentumindexQ(momentum):
            raise TypeError(f"{momentum!r} must be a declared momentum index")
        orbitals = list(modes)
        modes = _bdgmodes(orbitals, momentum, indexposition)
        n = len(modes) // 2
        stat = _statistics(modes[:n])
        if isinstance(M, Expr):
            M = bdghamiltonian(M, orbitals, momentum, indexposition=indexposition)[0]
        idx = _bloch_index(modes)
    shape = np.shape(M) if isinstance(M, np.ndarray) else sp.Matrix(M).shape
    if shape != (2 * n, 2 * n):
        raise ValueError(f"the matrix dimension {shape} does not match {n} modes")
    G = _correlation(M, stat, temperature, tol, momentum is not None)
    eta, boson = _eta(stat, n), stat == BOSON
    if isinstance(expr, (list, tuple)):
        return [_gaussian(e, idx, G, eta, boson) for e in expr]
    return _gaussian(expr, idx, G, eta, boson)


# --- mean-field decoupling --------------------------------------------------------

def _channel(ch):
    def hartree(o1, o2):
        return o1.t != o2.t and o1.sp == o2.sp and o1.idx == o2.idx

    named = {
        "hartree": hartree,
        "fock": lambda o1, o2: o1.t != o2.t and not hartree(o1, o2),
        "pairing": lambda o1, o2: o1.t == o2.t,
        "normal": lambda o1, o2: o1.t != o2.t,
        "all": lambda o1, o2: True,
    }
    if isinstance(ch, str):
        try:
            return named[ch.lower()]
        except KeyError:
            raise ValueError(
                f'unknown channel {ch!r}; use "Hartree", "Fock", "Pairing", "Normal", '
                '"All", a list of these, or a function') from None
    if isinstance(ch, (list, tuple)):
        fs = [_channel(c) for c in ch]
        return lambda o1, o2: any(f(o1, o2) for f in fs)
    if callable(ch):
        return ch
    raise ValueError(f"unknown channel {ch!r}")


def meanfield(H, channel="All"):
    """Mean-field decoupling of the terms with four or more operators.

    A product of 2m operators is replaced by
    :math:`\\sum_{i<j} s_{ij} W(\\text{rest})\\, o_i o_j - (m-1) W(\\text{all})`,
    where W is the Wick expansion in terms of the pair averages
    :math:`\\langle o_a o_b \\rangle`, written as :func:`avg` symbols, and
    :math:`s_{ij}` is the fermionic sign of moving :math:`o_i o_j` to the
    front. The average of the result in a Gaussian state equals the Wick
    average of the product.

    ``channel`` restricts the pairs that are contracted: ``"Hartree"``
    (:math:`\\langle o^\\dagger o \\rangle` of the same mode), ``"Fock"``
    (:math:`\\langle o_a^\\dagger o_b \\rangle` of different modes),
    ``"Pairing"`` (:math:`\\langle o o \\rangle`,
    :math:`\\langle o^\\dagger o^\\dagger \\rangle`), ``"Normal"`` (Hartree
    and Fock), ``"All"``, a list of these, or a function of two operators
    (objects with the attributes ``sp``, ``t``, ``idx``) that returns True
    for the pairs to contract. Terms with an odd number of operators are not
    decoupled (a warning is issued).

    >>> c = snegfermionoperators("c")
    >>> U = snegrealconstants("U")
    >>> meanfield(U * hubbard(c()), "Hartree")
    -<c(CR, DO)*c(AN, DO)>*<c(CR, UP)*c(AN, UP)>*U + <c(CR, UP)*c(AN, UP)>*U*c(CR, DO)*c(AN, DO) + <c(CR, DO)*c(AN, DO)>*U*c(CR, UP)*c(AN, UP)
    """
    allowed = _channel(channel)

    def con(o1, o2):
        if o1.sp.kind == o2.sp.kind and allowed(o1, o2):
            return avg(Expr._from_string((o1, o2)))
        return 0

    # The coefficients of each operator string are collected and added at
    # the end: adding them one by one to a growing sum takes a time
    # quadratic in the number of terms (the constant term of a pairing
    # interaction between n levels has n^2 products of averages).
    parts = {}
    for s, c in _nosums(H, "meanfield").expand().terms.items():
        if len(s) <= 2:
            parts.setdefault(s, []).append(c)
            continue
        if len(s) % 2:
            warnings.warn(f"terms with an odd number of operators are not decoupled: {Expr._raw({s: c})}",
                          stacklevel=2)
            parts.setdefault(s, []).append(c)
            continue
        m = len(s) // 2
        term = Expr(-(m - 1) * _wick(s, con))
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                rest = s[:i] + s[i + 1:j] + s[j + 1:]
                w = _wick(rest, con)
                if _zero(w):
                    continue
                pi = sum(_parity(o) for o in s[:i])
                pj = sum(_parity(o) for o in s[:i] + s[i + 1:j])
                sign = (-1) ** (_parity(s[i]) * pi + _parity(s[j]) * pj)
                term = term + Expr._from_string((s[i], s[j]), sp.sympify(sign * w))
        for s2, c2 in (term * c).terms.items():
            parts.setdefault(s2, []).append(c2)
    res = {}
    for s, cs in parts.items():
        v = sp.Add(*cs)
        if v != 0:
            res[s] = v
    return Expr._raw(res).expand()


# --- self-consistent solution -----------------------------------------------------

def _fixed_number(M, n, nn, temperature, nmat):
    """Correlation matrix at fixed fermion number: chemical potential by
    bisection, or by filling the lowest levels for number-conserving
    Hamiltonians at T = 0. Returns (G, mu)."""
    import numpy as np
    if temperature == 0 and np.max(np.abs(M[:n, n:])) == 0:
        h = M[:n, :n]
        vals, vecs = np.linalg.eigh((h + h.conj().T) / 2)
        occ = np.zeros(n)
        if nn > 0:
            ef = vals[nn - 1]
            scale = 1e-10 * max(1.0, abs(ef))
            shell = np.abs(vals - ef) <= scale
            nb = int(np.sum(vals < ef - scale))
            occ[:nb] = 1.0
            occ[shell] = (nn - nb) / np.sum(shell)
            if nn - nb != np.sum(shell):
                warnings.warn("the level at the Fermi energy is degenerate and partially "
                              "filled; its states are occupied equally (ensemble average)",
                              stacklevel=3)
        homo = vals[nn - 1] if nn > 0 else vals[0] - 1
        lumo = vals[nn] if nn < n else vals[n - 1] + 1
        # <a_i^dagger a_j> = Sum_nu occ_nu conj(V_i nu) V_j nu
        num = vecs.conj() @ np.diag(occ) @ vecs.T
        G = np.zeros((2 * n, 2 * n), dtype=complex)
        G[:n, :n] = np.eye(n) - num.T
        G[n:, n:] = num
        return G, (homo + lumo) / 2

    def count(mu):
        return np.real(np.trace(_correlation(M - mu * nmat, FERMION, temperature)[n:, n:]))

    hi = np.max(np.abs(np.linalg.eigvals(M))) + 1 + 50 * float(temperature)
    lo = -hi
    for _ in range(100):
        mid = (lo + hi) / 2
        if count(mid) < nn:
            lo = mid
        else:
            hi = mid
    mid = (lo + hi) / 2
    return _correlation(M - mid * nmat, FERMION, temperature), mid


def _initial(init):
    """Initial values {Avg: value}. A key c*avg gives avg -> value/c, and the
    conjugate average gets the conjugate value unless it is given."""
    out = {}
    for key, v in (init or {}).items():
        c, a = sp.sympify(key).as_coeff_Mul()
        if not isinstance(a, Avg):
            raise ValueError(f"the initial value {key} does not refer to an average")
        out[a] = complex(v) / complex(c)
    for a, v in list(out.items()):
        c, b = sp.conjugate(a).as_coeff_Mul()
        if isinstance(b, Avg) and b not in out:
            out[b] = v.conjugate() / complex(c)
    return out


def meanfieldsolve(Hmf, modes, init=None, temperature=0, mixing=0.5, tol=1e-10,
                   maxiter=1000, particlenumber=None):
    """Self-consistent solution of a mean-field Hamiltonian on a finite set
    of modes.

    ``Hmf`` is quadratic in the modes, with coefficients that contain
    :func:`avg` symbols, as returned by :func:`meanfield`; all other
    parameters must be numbers. Starting from the values in ``init`` (a dict
    ``{avg(...): value}``; 0 for the averages not listed), the averages are
    recomputed in the thermal state of ``Hmf`` and mixed linearly,
    ``new = old + mixing*(computed - old)``, until the largest change is
    below ``tol``. A symmetry-broken solution requires a nonzero initial
    value of its order parameter.

    ``particlenumber`` fixes the number of fermions by a chemical potential
    (at T = 0 and without pairing: by filling the lowest levels).

    Returns a dict with the keys ``"Averages"`` (dict of the converged
    values), ``"Energy"`` (:math:`\\langle H_\\mathrm{mf} \\rangle`, including
    the constant terms of the decoupling), ``"QuasiparticleEnergies"``,
    ``"ChemicalPotential"`` (None unless the particle number is fixed),
    ``"Iterations"`` and ``"Converged"``.
    """
    import numpy as np
    modes, stat = _setup(modes)
    n = len(modes)
    if particlenumber is not None:
        if stat == BOSON:
            raise ValueError("a fixed particle number is supported only for fermions")
        if not 0 <= particlenumber <= n:
            raise ValueError(f"the particle number {particlenumber} must lie between 0 "
                             f"and the number of fermion modes {n}")
    M, E0 = quadraticform(Hmf, modes)
    syms = M.free_symbols | sp.sympify(E0).free_symbols
    avgs = sorted((s for s in syms if isinstance(s, Avg)), key=lambda s: s.name)
    other = [s for s in syms if not isinstance(s, Avg)]
    if other:
        raise ValueError("the mean-field Hamiltonian contains symbols other than "
                         f"the averages: {other}")
    init0 = _initial(init)
    extra = [k for k in (init or {}) if sp.sympify(k).as_coeff_Mul()[1] not in avgs]
    if extra:
        warnings.warn(f"the initial values {extra} do not refer to averages in the Hamiltonian",
                      stacklevel=2)
    idx = _index(modes)
    for a in avgs:
        missing = [o for o in a.ops if o not in idx]
        if missing:
            raise ValueError(f"the operator {missing[0]!r} is not one of the modes")
    # lambdify replaces each argument whose name is not a Python identifier
    # separately, with a traversal of the whole matrix for each of them; the
    # averages are therefore renamed here in one pass (M and E0 contain no
    # other symbols)
    xs = sp.symbols(f"x:{len(avgs)}")
    ren = dict(zip(avgs, xs))
    fM = sp.lambdify(xs, M.xreplace(ren), "numpy")
    fE = sp.lambdify(xs, sp.sympify(E0).xreplace(ren), "numpy")
    nmat = np.diag([1.0] * n + [-1.0] * n)

    def matrix(vals):
        return np.array(fM(*vals), dtype=complex).reshape(2 * n, 2 * n)

    def corr(m):
        if particlenumber is None:
            return _correlation(m, stat, temperature), None
        return _fixed_number(m, n, particlenumber, temperature, nmat)

    def evaluate(G):
        def con(o1, o2):
            return G[idx[o1][0], idx[o2][1]]
        return np.array([_wick(a.ops, con) for a in avgs], dtype=complex)

    vals = np.array([init0.get(a, 0.0) for a in avgs], dtype=complex)
    it, diff = 0, np.inf
    while diff > tol and it < maxiter:
        G, mu = corr(matrix(vals))
        new = evaluate(G)
        diff = float(np.max(np.abs(new - vals))) if len(avgs) else 0.0
        vals = vals + mixing * (new - vals)
        it += 1
    if diff > tol:
        warnings.warn(f"no convergence after {it} iterations; the last change was {diff}",
                      stacklevel=2)
    Mn = matrix(vals)
    G, mu = corr(Mn)
    if stat == BOSON:
        energy = (np.trace(Mn @ G) - np.trace(Mn @ nmat)) / 2
    else:
        energy = (np.trace(Mn) - np.trace(Mn @ G)) / 2
    energy = complex(fE(*vals)) + energy
    eps = None
    if diff <= tol:
        eps = _bogoliubov(Mn if mu is None else Mn - mu * nmat, stat, _TOL)[0]

    def chop(z):
        z = complex(z)
        if abs(z.imag) <= 1e-10:
            z = z.real
            return 0.0 if abs(z) <= 1e-10 else z
        return z

    return {
        "Averages": {a: chop(v) for a, v in zip(avgs, vals)},
        "Energy": chop(energy),
        "QuasiparticleEnergies": eps,
        "ChemicalPotential": mu,
        "Iterations": it,
        "Converged": diff <= tol,
    }
