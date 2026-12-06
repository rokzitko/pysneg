# SPDX-License-Identifier: GPL-2.0-or-later
"""Momentum space and lattices.

Lattice sites and crystal momenta are labelled by summation indices declared
with ``sneglatticeindexes`` and ``snegmomentumindexes``. The Bloch phase
:math:`e^{i k \\cdot R}` is written as ``blochphase(k, R)``, which is the
exponential ``exp(I*k*R)``: the product of a momentum label and a lattice
label stands for their scalar product (in one dimension, displacements can
be integers). The convention of the Fourier transformation is

.. math:: c_R = N_s^{-1/2} \\sum_k e^{i k \\cdot R} c_k .

Finite periodic clusters are handled with integer site labels n = 0, ...,
L - 1 (tuples in more than one dimension) and momentum labels m with
:math:`k = (2\\pi m + \\theta)/L`.
"""

from __future__ import annotations

import itertools
import warnings

import sympy as sp
from sympy import I, S

from .core import (AN, BOSON, CR, EMPTY, FERMION, Expr, Op, OpType, Species, _orbital,
                   _require_auto, antikomutator, as_expr, komutator)
from .fock import State, vc2ops
from .ops import _spins
from .spin import mapoperators
from .sums import (LatticeIndex, LatticeVector, ScalarSum, _fresh, _opsymbols, _split,
                   latticeindexQ, momentumindexQ, sum as symsum, sumSimplifyKD)

__all__ = [
    "blochphase", "blochphaseexp", "fourier", "blochhamiltonian", "bdghamiltonian",
    "fourierrules", "clusterhop", "sumCluster", "momentumbasis",
]


def blochphase(k, x):
    """The Bloch phase :math:`e^{i k \\cdot x}` for a momentum k and a
    lattice vector x; lists of components give the scalar product."""
    if isinstance(k, (list, tuple)) and isinstance(x, (list, tuple)):
        if len(k) != len(x):
            raise ValueError("the vectors have different dimensions")
        return sp.exp(I * sp.expand(builtin_sum(a * b for a, b in zip(k, x))))
    return sp.exp(I * sp.expand(sp.sympify(k) * sp.sympify(x)))


def builtin_sum(it):
    res = S.Zero
    for x in it:
        res = res + x
    return res


def blochphaseexp(expr, rules=None):
    """Write Bloch phases in components: ``rules`` is a dict that gives the
    components of momenta and lattice vectors, e.g. ``{k: [kx, ky], a1: [1,
    0]}``, or other substitutions."""
    rules = dict(rules or {})
    vectors = {a: list(b) for a, b in rules.items() if isinstance(b, (list, tuple))}
    scalars = {a: b for a, b in rules.items() if a not in vectors}
    if isinstance(expr, Expr):
        return expr.map_coeffs(lambda c: blochphaseexp(c, rules))
    if isinstance(expr, sp.MatrixBase):
        return expr.applyfunc(lambda c: blochphaseexp(c, rules))
    if isinstance(expr, (list, tuple)):
        return type(expr)(blochphaseexp(x, rules) for x in expr)

    def components(arg):
        out = S.Zero
        for term in sp.Add.make_args(sp.expand(arg)):
            vecs = [f for f in sp.Mul.make_args(term) if f in vectors]
            if len(vecs) == 2:
                a, b = vecs
                if len(vectors[a]) != len(vectors[b]):
                    raise ValueError(f"{a} and {b} have different dimensions")
                term = term / (a * b) * builtin_sum(x * y for x, y in zip(vectors[a], vectors[b]))
            elif vecs:
                raise ValueError(f"cannot form the scalar product in {term}")
            out += term
        return out
    e = sp.sympify(expr)
    if vectors:
        e = e.replace(lambda u: isinstance(u, sp.exp), lambda u: sp.exp(components(u.args[0])))
    return e.subs(scalars) if scalars else e


def _allsymbols(x):
    """Free and bound symbols of an operator expression."""
    syms = set()
    for s, c in as_expr(x).terms.items():
        syms |= _opsymbols(s) | c.atoms(sp.Symbol)
    return syms


def fourier(expr, c, ck, x, k, indexposition=1, inverse=False, simplify=True):
    """Fourier transformation between the site operators ``c`` and the
    momentum operators ``ck``, :math:`c_R = N_s^{-1/2} \\sum_k e^{i k \\cdot R}
    c_k`; ``x`` is a lattice index and ``k`` a momentum index.

    The site or momentum label is the index at ``indexposition`` after
    CR/AN. With ``inverse=True`` the momentum operators are transformed back
    to site operators. Lattice sums and momentum conservation are applied
    unless ``simplify=False``.

    >>> f, fk = snegspinlessfermionoperators("f fk")
    >>> t = snegrealconstants("t")
    >>> Ns = snegpositiveconstants("N_s")
    >>> R = sneglatticeindexes("R", Ns)
    >>> k = snegmomentumindexes("k", Ns)
    >>> fourier(-t * sum(hop(f(R), f(R + 1)), R), f, fk, R, k)
    sum((-t*exp(I*k) - t*exp(-I*k))*fk(CR, k)*fk(AN, k), [k])
    """
    if not latticeindexQ(x):
        raise TypeError(f"{x!r} must be a declared lattice index")
    if not momentumindexQ(k):
        raise TypeError(f"{k!r} must be a declared momentum index")
    frm, to, idx = (ck, c, x) if inverse else (c, ck, k)
    for f in (frm, to):
        if not (isinstance(f, Species) and f.kind in (FERMION, BOSON)):
            raise TypeError(f"only fermionic and bosonic operators can be transformed: {f!r}")
    if idx in _allsymbols(expr):
        raise ValueError(f"the expression already contains the summation index {idx}")
    p = indexposition
    sign = -1 if inverse else 1

    def fn(o):
        if o.sp != frm or len(o.idx) < p:
            return None
        s = o.idx[p - 1]
        phase = sp.exp(sign * (1 if o.t == 1 else -1) * I * sp.expand(idx * s))
        new = Op(to, o.t, o.idx[:p - 1] + (idx,) + o.idx[p:])
        return symsum(Expr._raw({(new,): phase / sp.sqrt(idx.size)}), idx)
    res = mapoperators(expr, fn)
    return sumSimplifyKD(res.expand()) if simplify else res


def _blochmodes(orb, q, p):
    """Modes of an orbital template with the momentum q inserted at the
    index position p: functions t -> operator of t = CR, AN."""
    orb = _orbital(orb)
    sp_ = orb.species
    if sp_.kind not in (FERMION, BOSON):
        raise TypeError(f"invalid orbital template {orb!r}")
    cut = min(p - 1, len(orb.idx))
    pre, post = orb.idx[:cut], orb.idx[cut:]
    if sp_.is_fermion and not sp_.spinless:
        return [lambda t, s=s: sp_(t, *pre, q, *post, s) for s in _spins(sp_)]
    return [lambda t: sp_(t, *pre, q, *post)]


def _scalar_element(x, what):
    x = sumSimplifyKD(as_expr(x).expand())
    if not x.is_scalar or x.scalar_part().has(ScalarSum):
        raise ValueError(f"the matrix element {x!r} of the {what} Hamiltonian still "
                         "contains operators or unevaluated sums")
    return x.scalar_part()


def _statistics(modes):
    kinds = {next(iter(m(CR).species())).kind for m in modes}
    if len(kinds) != 1:
        raise ValueError("the modes must be all fermionic or all bosonic")
    return kinds.pop()


def _newmomenta(k, H, n):
    used = {s.name for s in _allsymbols(H)} | {k.name}
    return [_fresh(k, used) for _ in range(n)]


def blochhamiltonian(H, orbitals, k, indexposition=1, check=True, orbitalpositions=None):
    """Bloch Hamiltonian matrix h(k) of a translation-invariant bilinear
    Hamiltonian, :math:`H = \\sum_k \\sum_{ab} c^\\dagger_{ka} h_{ab}(k)
    c_{kb}`.

    The orbitals are templates, ``ck`` or ``ck(a)``; the momentum is
    inserted at ``indexposition`` after CR/AN, and the spin index of
    fermions varies fastest. ``orbitalpositions=[tau_a, ...]`` gives h in the
    convention :math:`c_{Ra} = N_s^{-1/2} \\sum_k e^{i k \\cdot (R + \\tau_a)}
    c_{ka}`. With ``check=True`` the translation invariance is verified.

    >>> f, fk = snegspinlessfermionoperators("f fk")
    >>> t = snegrealconstants("t")
    >>> Ns = snegpositiveconstants("N_s")
    >>> R = sneglatticeindexes("R", Ns)
    >>> k = snegmomentumindexes("k", Ns)
    >>> Hk = fourier(-t * sum(hop(f(R), f(R + 1)), R), f, fk, R, k)
    >>> sp.simplify(blochhamiltonian(Hk, [fk], k)[0, 0].rewrite(sp.cos))
    -2*t*cos(k)
    """
    _require_auto("blochhamiltonian", H)
    if not momentumindexQ(k):
        raise TypeError(f"{k!r} must be a declared momentum index")
    H = as_expr(H)
    kx, px = _newmomenta(k, H, 2)
    p = indexposition
    counts = [len(_blochmodes(o, kx, p)) for o in orbitals]
    modesk = [m for o in orbitals for m in _blochmodes(o, kx, p)]
    stat = _statistics(modesk)
    heads = {next(iter(m(CR).species())) for m in modesk}
    for s in H.terms:
        if builtin_sum((1 if o.t == 0 else -1) for o in s if o.sp in heads) != 0:
            raise ValueError("the Hamiltonian contains terms that do not conserve the "
                             "particle number, which are not described by h(k); "
                             "use bdghamiltonian")
    bracket = komutator if stat == BOSON else antikomutator

    def element(m1, m2):
        return _scalar_element(bracket(m1(AN), komutator(H, m2(CR))), "Bloch")
    n = len(modesk)
    h = sp.Matrix(n, n, lambda i, j: element(modesk[i], modesk[j]))
    if check:
        modesp = [m for o in orbitals for m in _blochmodes(o, px, p)]
        off = sp.Matrix(n, n, lambda i, j: element(modesk[i], modesp[j]))
        off = off.subs(sp.KroneckerDelta(kx, px), 0).applyfunc(sp.simplify)
        if not off.is_zero_matrix:
            raise ValueError("the Hamiltonian is not translation invariant for the given "
                             f"orbitals; the residual off-diagonal part is {off.subs(kx, k)}")
        if not (h - h.H).applyfunc(sp.simplify).is_zero_matrix:
            warnings.warn("the Bloch Hamiltonian is not Hermitian", stacklevel=2)
    if orbitalpositions is not None:
        if len(orbitalpositions) != len(orbitals):
            raise ValueError("one position per orbital is required")
        tau = [t for t, cnt in zip(orbitalpositions, counts) for _ in range(cnt)]
        h = sp.Matrix(n, n, lambda i, j: blochphase(-kx, tau[i]) * h[i, j]
                      * blochphase(kx, tau[j]))
    return h.xreplace({kx: k})


def _bdgmodes(orbitals, q, p):
    """Modes of Psi_q = (c_q, ..., c^dagger_-q, ...): functions t -> operator
    of t = CR, AN."""
    up = [m for o in orbitals for m in _blochmodes(o, q, p)]
    down = [m for o in orbitals for m in _blochmodes(o, -q, p)]
    return up + [lambda t, m=m: m(OpType(1 - int(t))) for m in down]


def bdghamiltonian(H, orbitals, k, indexposition=1, check=True):
    """BdG Hamiltonian in momentum space: returns ``(H(k), E0)`` with
    :math:`H = \\tfrac12 \\sum_k \\Psi_k^\\dagger H(k) \\Psi_k + E_0` for a
    translation-invariant quadratic Hamiltonian with anomalous terms,
    :math:`\\Psi_k = (c_{k,a}, \\ldots, c^\\dagger_{-k,a}, \\ldots)`. The
    orbital templates are as in :func:`blochhamiltonian`."""
    _require_auto("bdghamiltonian", H)
    if not momentumindexQ(k):
        raise TypeError(f"{k!r} must be a declared momentum index")
    H = as_expr(H)
    kx, px = _newmomenta(k, H, 2)
    p = indexposition

    def modes(q):
        return _bdgmodes(orbitals, q, p)
    mk = modes(kx)
    n = len(mk) // 2
    stat = _statistics(mk[:n])
    heads = {next(iter(m(CR).species())) for m in mk[:n]}
    boson = stat == BOSON
    for s in H.terms:
        if builtin_sum(1 for o in s if o.sp in heads) % 2:
            raise ValueError("the Hamiltonian contains terms with an odd number of operators")
    if not boson and any(h.ordering != EMPTY for h in heads):
        raise ValueError("the constant E0 requires creation operators to the left of "
                         "annihilation operators (ordering EMPTY)")
    eta = [1] * n + ([-1] * n if boson else [1] * n)
    bracket = komutator if boson else antikomutator

    def element(i, j, right):
        return _scalar_element(eta[i] * eta[j] * bracket(mk[i](AN), komutator(H, right[j](CR))),
                               "BdG")
    h = sp.Matrix(2 * n, 2 * n, lambda i, j: element(i, j, mk))
    if check:
        mp = modes(px)
        off = sp.Matrix(2 * n, 2 * n, lambda i, j: element(i, j, mp))
        off = off.replace(
            lambda u: isinstance(u, sp.KroneckerDelta)
            and sp.expand(u.args[0] - u.args[1]) in (kx - px, px - kx),
            lambda u: S.Zero).applyfunc(sp.simplify)
        if not off.is_zero_matrix:
            raise ValueError("the Hamiltonian is not translation invariant for the given "
                             f"orbitals; the residual off-diagonal part is {off.subs(kx, k)}")
        if not (h - h.H).applyfunc(sp.simplify).is_zero_matrix:
            warnings.warn("the BdG Hamiltonian is not Hermitian", stacklevel=2)
    hc = H.scalar_part()
    trace = builtin_sum(h[i, i] for i in range(n))
    E0 = sumSimplifyKD(hc + sp.Rational(-1 if boson else 1, 2) * ScalarSum(trace, kx))
    return h.xreplace({kx: k}), E0


# --- finite periodic clusters ----------------------------------------------------------

def _sites(dims):
    dims = [int(d) for d in dims]
    if len(dims) == 1:
        return list(range(dims[0]))
    return [sp.Tuple(*n) for n in itertools.product(*[range(d) for d in dims])]


def _vec(n):
    return list(n) if isinstance(n, (sp.Tuple, tuple, list)) else [n]


def _twist(twist, d):
    if twist is None:
        return [S.Zero] * d
    if isinstance(twist, (list, tuple)):
        return [sp.sympify(t) for t in twist]
    return [sp.sympify(twist)] * d


def fourierrules(c, ck, dims, indexposition=1, twist=None):
    """Fourier transformation on a finite periodic cluster with ``dims = [L1,
    L2, ...]`` sites: a rule for ``replaceops`` that expresses the site
    operators ``c`` (sites n = 0, ..., L - 1, tuples in more than one
    dimension) by the momentum operators ``ck`` with the labels m,
    :math:`k_a = (2\\pi m_a + \\theta_a)/L_a`. ``twist`` sets twisted boundary
    conditions :math:`c_{n + L_a e_a} = e^{i\\theta_a} c_n`."""
    dims = [int(d) for d in dims]
    d = len(dims)
    tw = _twist(twist, d)
    sites = _sites(dims)
    ntot = len(sites)
    p = indexposition

    def ph(m, n):
        return sp.exp(I * builtin_sum((2 * sp.pi * a + t) * b / L
                                      for a, b, t, L in zip(_vec(m), _vec(n), tw, dims)))

    def rule(o):
        if o.sp != c or len(o.idx) < p or o.idx[p - 1] not in sites:
            return None
        n = o.idx[p - 1]
        res = Expr(0)
        for m in sites:
            phase = ph(m, n) if o.t == 1 else 1 / ph(m, n)
            res = res + Expr._raw({(Op(ck, o.t, o.idx[:p - 1] + (m,) + o.idx[p:]),): S.One}) \
                * (phase / sp.sqrt(ntot))
        return res
    return rule


def clusterhop(T, o1, o2, delta, dims, twist=None):
    """Hopping on a finite periodic cluster, :math:`\\sum_n c^\\dagger_{n,a}\\, T\\,
    d_{n+\\delta,b} + \\mathrm{h.c.}`; the site is the first index of the
    operators ``o1 = c(a)`` and ``o2 = d(b)``. T is a number or a matrix in
    spin space; ``twist`` sets twisted boundary conditions.

    >>> f = snegspinlessfermionoperators("f")
    >>> t = snegrealconstants("t")
    >>> clusterhop(-t, f, f, 1, [3])
    -t*f(CR, 0)*f(AN, 1) - t*f(CR, 0)*f(AN, 2) - t*f(CR, 1)*f(AN, 0) - t*f(CR, 1)*f(AN, 2) - t*f(CR, 2)*f(AN, 0) - t*f(CR, 2)*f(AN, 1)
    """
    dims = [int(d) for d in dims]
    d = len(dims)
    delta = [int(x) for x in _vec(delta)]
    if len(delta) != d:
        raise ValueError(f"the displacement {delta} does not match the cluster dimensions {dims}")
    tw = _twist(twist, d)
    o1, o2 = _orbital(o1), _orbital(o2)

    def modes(orb, n):
        sp_ = orb.species
        if sp_.is_fermion and not sp_.spinless:
            return [sp_(CR, n, *orb.idx, s) for s in _spins(sp_)]
        return [sp_(CR, n, *orb.idx)]
    total = Expr(0)
    for site in _sites(dims):
        target = [a + b for a, b in zip(_vec(site), delta)]
        w = [t // L for t, L in zip(target, dims)]
        fold = [t % L for t, L in zip(target, dims)]
        fold = fold[0] if d == 1 else sp.Tuple(*fold)
        cr1, cr2 = modes(o1, site), modes(o2, fold)
        tm = sp.Matrix(T) if isinstance(T, (list, tuple, sp.MatrixBase)) \
            else sp.sympify(T) * sp.eye(len(cr1))
        tm = tm * sp.exp(I * builtin_sum(a * b for a, b in zip(tw, w)))
        for i, a in enumerate(cr1):
            for j, b in enumerate(cr2):
                term = a * b.conj()
                total = total + term * tm[i, j] + term.conj() * sp.conjugate(tm[i, j])
    return total


def sumCluster(expr, dims, rules=None, indexposition=1):
    """Explicit expression on a finite periodic cluster with ``dims = [L1,
    L2, ...]`` sites for a symbolic expression with sums over lattice and
    momentum indices. The labels of the operators are folded modulo L,
    Kronecker deltas of lattice quantities are evaluated modulo L, and Bloch
    phases become :math:`e^{2\\pi i \\sum_a m_a n_a/L_a}`; ``rules`` gives the
    components of lattice vectors, e.g. ``{a1: [1, 0]}``. The boundary
    conditions are periodic (twisted boundary conditions are handled by
    :func:`fourierrules` and :func:`clusterhop`)."""
    dims = [int(d) for d in dims]
    d = len(dims)
    ntot = 1
    for L in dims:
        ntot *= L
    sites = [tuple(n) for n in itertools.product(*[range(L) for L in dims])]
    rules = dict(rules or {})
    vectors = {a: tuple(sp.sympify(x) for x in _vec(b)) for a, b in rules.items()
               if isinstance(a, (LatticeIndex, LatticeVector))}
    for a, b in vectors.items():
        if len(b) != d:
            raise ValueError(f"{a} must have {d} component(s)")
    scalars = {a: b for a, b in rules.items() if a not in vectors}
    p = indexposition
    kd, bp = sp.Function("_KDmod"), sp.Function("_BPmod")

    def lattice(e):
        return any(isinstance(s, (LatticeIndex, LatticeVector)) for s in e.free_symbols)

    def inert(c):
        c = c.replace(lambda u: isinstance(u, sp.KroneckerDelta) and lattice(u),
                      lambda u: kd(u.args[0] - u.args[1]))
        return c.replace(lambda u: isinstance(u, sp.exp) and lattice(u),
                         lambda u: bp(sp.expand(u.args[0] / I)))

    def components(e, values):
        """Components of a lattice vector expression, or None if it still
        contains symbolic lattice quantities."""
        e = sp.sympify(e)
        known = {**vectors, **values}
        if any(isinstance(s, (LatticeIndex, LatticeVector)) and s not in known
               for s in e.free_symbols):
            return None
        if d > 1 and not e.is_zero and not lattice(e):
            return None
        return [sp.sympify(e.xreplace({s: v[a] for s, v in known.items()})) for a in range(d)]

    def phase(e, values):
        """k.x for the bilinear form e in momenta and lattice vectors."""
        known = {**vectors, **values}
        tot = S.Zero
        for term in sp.Add.make_args(sp.expand(e)):
            vecs = [f for f in term.free_symbols if isinstance(f, (LatticeIndex, LatticeVector))]
            if any(v not in known for v in vecs):
                return None
            if d == 1:
                tot += term.xreplace({v: known[v][0] for v in vecs}) / dims[0]
            elif len(vecs) == 2 and sp.Poly(term, *vecs).is_homogeneous \
                    and sp.Poly(term, *vecs).total_degree() == 2:
                tot += builtin_sum(term.xreplace({v: known[v][a] for v in vecs}) / dims[a]
                                   for a in range(d))
            else:
                return None
        return tot

    def evaluate(c, values):
        def kdval(u):
            v = components(u.args[0], values)
            if v is None or not all(x.is_number for x in v):
                return sp.KroneckerDelta(u.args[0], 0)
            return S.One if all(x % L == 0 for x, L in zip(v, dims)) else S.Zero

        def bpval(u):
            v = phase(u.args[0], values)
            return sp.exp(I * u.args[0]) if v is None else sp.exp(2 * sp.pi * I * v)
        c = c.replace(lambda u: u.func == kd, kdval)
        c = c.replace(lambda u: u.func == bp, bpval)
        return c.subs(scalars) if scalars else c

    def label(x, values):
        if isinstance(x, sp.Tuple):
            v = list(x) if len(x) == d else None
        else:
            v = components(x, values)
        if v is None or not all(i.is_Integer for i in v):
            return x
        v = [int(i) % L for i, L in zip(v, dims)]
        return v[0] if d == 1 else sp.Tuple(*v)

    def scalar(c):
        def expand(u):
            li = [b for b in u.bound if isinstance(b, LatticeIndex)]
            rest = [b for b in u.bound if b not in li]
            body = inert(scalar(u.summand))
            tot = builtin_sum(evaluate(body, dict(zip(li, v)))
                              for v in itertools.product(sites, repeat=len(li)))
            return ScalarSum(tot, *rest) if rest else tot
        return c.replace(lambda u: isinstance(u, ScalarSum)
                         and any(isinstance(b, LatticeIndex) for b in u.bound), expand)
    sizes = {s.size for s in _allsymbols(expr) if isinstance(s, LatticeIndex)}
    for n in sizes:
        if n.is_number and n != ntot:
            warnings.warn(f"the lattice size {n} does not match the cluster {dims}", stacklevel=2)
    sizerules = {n: ntot for n in sizes if n.is_Symbol}
    res = Expr(0)
    for s, c in as_expr(expr).terms.items():
        bound, ops = _split(s)
        li = [b for b in bound if isinstance(b, LatticeIndex)]
        rest = [b for b in bound if b not in li]
        body = inert(scalar(c))
        for v in itertools.product(sites, repeat=len(li)):
            values = dict(zip(li, v))
            coeff = evaluate(body, values).subs(sizerules)
            if coeff == 0:
                continue
            new = []
            for o in ops:
                idx = list(o.idx)
                if o.sp.kind in (FERMION, BOSON) and len(idx) >= p and idx[p - 1] is not None:
                    idx[p - 1] = label(idx[p - 1], values)
                new.append(Op(o.sp, o.t, idx))
            term = Expr._from_string(new, coeff)
            res = res + (symsum(term, rest) if rest else term)
    return res.expand()


def momentumbasis(bz, dims, indexposition=1):
    """Split the subspaces of a basis of momentum-space operators (in
    operator form or as occupation-number vectors) according to the total
    crystal momentum K = sum of the labels m (mod L), which is appended to
    the quantum numbers."""
    dims = [int(d) for d in dims]
    p = indexposition

    def kof(state):
        e = vc2ops(state) if isinstance(state, State) else as_expr(state)
        ks = set()
        for s in e.terms:
            tot = [0] * len(dims)
            for o in s:
                if o.t == 0 and len(o.idx) >= p:
                    tot = [a + int(b) for a, b in zip(tot, _vec(o.idx[p - 1]))]
            ks.add(tuple(a % L for a, L in zip(tot, dims)))
        if len(ks) != 1:
            raise ValueError(f"the basis state {state!r} does not have a definite "
                             "total crystal momentum")
        return ks.pop()
    out = {}
    for qn, vecs in bz:
        for v in vecs:
            out.setdefault(tuple(qn) + kof(v), []).append(v)
    return [(qn, out[qn]) for qn in sorted(out, key=lambda q: tuple(map(sp.Rational, q)))]
