"""Checks against exact identities and known analytical results."""

import itertools
import random

import numpy as np
import pytest
import sympy as sp
from sympy import I, KroneckerDelta, Rational, sqrt

from pysneg import *  # noqa: F403
from pysneg.core import Expr


# --- canonical (anti)commutation relations ---------------------------------

def test_fermion_anticommutators(ns):
    c, d, k, q = ns["c"], ns["d"], ns["k"], ns["q"]
    for s, r in itertools.product((UP, DO), repeat=2):
        assert antikomutator(c(AN, 1, s), c(CR, 1, r)) == (1 if s == r else 0)
        assert antikomutator(c(AN, 1, s), c(AN, 1, r)) == 0
        assert antikomutator(c(CR, 1, s), c(CR, 1, r)) == 0
    assert antikomutator(c(AN, k, UP), c(CR, q, UP)) == KroneckerDelta(k, q)
    assert antikomutator(c(AN, 1, UP), c(CR, 2, UP)) == 0
    # different families anticommute
    assert antikomutator(c(AN, 1, UP), d(CR, 1, UP)) == 0
    assert acmt(c(AN, k, UP), c(CR, q, UP)) == KroneckerDelta(k, q)


def test_boson_commutators(ns):
    a, b, k, q = ns["a"], ns["b"], ns["k"], ns["q"]
    assert komutator(a(AN), a(CR)) == 1
    assert komutator(a(CR), a(AN)) == -1
    assert komutator(a(AN, k), a(CR, q)) == KroneckerDelta(k, q)
    assert komutator(a(AN), b(CR)) == 0
    assert cmt(a(AN, 1), a(CR, 1)) == 1
    # [a, (a^dag)^n] = n (a^dag)^(n-1)
    for n in range(1, 5):
        assert komutator(a(AN), a(CR) ** n) == n * a(CR) ** (n - 1)


def test_bosons_commute_with_fermions(ns):
    a, c = ns["a"], ns["c"]
    for x, y in itertools.product((a(CR), a(AN)), (c(CR, 1, UP), c(AN, 1, UP))):
        assert komutator(x, y) == 0


def test_pauli_principle(ns):
    c, f, k = ns["c"], ns["f"], ns["k"]
    assert c(CR, 1, UP) * c(CR, 1, UP) == 0
    assert c(AN, k, DO) * c(AN, k, DO) == 0
    assert f(CR, 1) * f(CR, 2) * f(CR, 1) == 0
    n = number(c(1), UP)
    assert n * n == n


def test_boundary_cases(ns):
    c, z = ns["c"], ns["z"]
    assert nc() == 1
    assert nc(c(CR, 1, UP)) == c(CR, 1, UP)
    assert nc(2, c(CR, 1, UP), z) == 2 * z * c(CR, 1, UP)
    assert c(CR, 1, UP) * 0 == 0
    assert (c(CR, 1, UP) - c(CR, 1, UP)).is_zero
    assert pow(c(CR, 1, UP), 0) == 1
    assert Expr(0) == 0 and Expr(3) == 3
    assert (I * c(CR, 1, UP)).conj() == -I * c(AN, 1, UP)
    assert 0.5 * c(CR, 1, UP) + 0.5 * c(CR, 1, UP) == 1.0 * c(CR, 1, UP)
    with pytest.raises(ValueError):
        c(CR, 1, UP) ** -1
    with pytest.raises(TypeError):
        c(CR, 1, UP) * "x"


def test_indices_and_substitution(ns):
    c, g, k, q = ns["c"], ns["g"], ns["k"], ns["q"]
    # 3/2 typed in Python is a float; indices are kept exact
    assert g(CR, 1, 3 / 2) == g(CR, 1, Rational(3, 2))
    assert c(CR, sp.Integer(1), UP) == c(CR, 1, UP)
    x = c(AN, k, UP) * c(CR, q, UP)
    assert x.subs({k: 1, q: 1}) == c(AN, 1, UP) * c(CR, 1, UP)
    assert x.subs({k: 1, q: 2}) == c(AN, 1, UP) * c(CR, 2, UP)
    assert x.subs(q, k) == 1 - number(c(k), UP)
    assert x.free_symbols == {k, q}
    assert hash(Expr(2)) == hash(2) and len({c(CR, 1, UP), c(CR, 1, UP)}) == 1
    # CR/AN must be given explicitly: c(0, 1, UP) is an orbital label
    with pytest.raises(TypeError):
        c(0, 1, UP) * c(AN, 1, UP)
    with pytest.raises(TypeError):
        number(c(CR, 1, UP))


def test_scalars_from_sympy_and_numpy_commute(ns):
    c, t = ns["c"], ns["t"]
    op = c(CR, 1, UP) * c(AN, 2, UP)
    assert t * op == op * t
    assert np.float64(2.0) * op == op * 2.0
    assert sum([op, op, op]) == 3 * op


def test_conjugation_is_an_antiautomorphism(ns):
    c, a, z, w = ns["c"], ns["a"], ns["z"], ns["w"]
    x = z * c(CR, 1, UP) * c(AN, 2, DO) + w * a(CR) * c(CR, 2, UP)
    y = c(AN, 1, UP) * a(AN) - 3 * c(CR, 2, DO)
    assert conj(x * y) == conj(y) * conj(x)
    assert conj(conj(x)) == x
    assert conj(ns["t"] * c(CR, 1, UP)) == ns["t"] * c(AN, 1, UP)  # real constant


def test_associativity_on_random_strings(ns):
    c, d, a = ns["c"], ns["d"], ns["a"]
    rng = random.Random(1)
    pool = [c(t, j, s) for t in (CR, AN) for j in (1, 2) for s in (UP, DO)]
    pool += [d(t, s) for t in (CR, AN) for s in (UP, DO)] + [a(CR), a(AN)]
    for _ in range(40):
        x, y, z = (nc(*rng.choices(pool, k=rng.randint(1, 3))) for _ in range(3))
        assert (x * y) * z == x * (y * z)


def test_jacobi_identity(ns):
    c, a = ns["c"], ns["a"]
    x = hop(c(1), c(2)) + a(CR) * c(CR, 1, UP) * c(AN, 2, UP)
    y = hubbard(c(1)) + a(AN)
    z = spinz(c(2)) + number(a())
    jac = (komutator(x, komutator(y, z)) + komutator(y, komutator(z, x))
           + komutator(z, komutator(x, y)))
    assert jac == 0


# --- operator library ----------------------------------------------------------

def test_number_operator(ns):
    c = ns["c"]
    n = number(c(1))
    assert komutator(n, c(CR, 1, UP)) == c(CR, 1, UP)
    assert komutator(n, c(AN, 1, DO)) == -c(AN, 1, DO)
    assert komutator(n, c(CR, 2, UP)) == 0
    assert conj(n) == n


@pytest.mark.parametrize("name", ["c", "g"])
def test_spin_su2_algebra(ns, name):
    orb = ns[name](1)
    sx, sy, sz, ss = spinall(orb)
    assert (komutator(sx, sy) - I * sz).simplify() == 0
    assert (komutator(sy, sz) - I * sx).simplify() == 0
    assert (komutator(sz, sx) - I * sy).simplify() == 0
    for s in (sx, sy, sz):
        assert conj(s).equals(s)
        assert komutator(ss, s).simplify() == 0


def test_spin_on_singly_occupied_orbital(ns):
    c = ns["c"]
    # S^2 = 3/4 on the singly occupied states, 0 otherwise
    assert spinss(c(1)).equals(Rational(3, 4) * projector1(c(1)))
    assert spinplus(c(1)) == c(CR, 1, UP) * c(AN, 1, DO)
    assert spinminus(c(1)) == c(CR, 1, DO) * c(AN, 1, UP)
    assert spinz(c(1)) == (number(c(1), UP) - number(c(1), DO)) / 2


def test_isospin_su2_algebra_and_commutation_with_spin(ns):
    c = ns["c"]
    ix, iy, iz = isospinxyz(c(1))
    assert komutator(ix, iy) == I * iz
    assert komutator(iy, iz) == I * ix
    assert komutator(iz, ix) == I * iy
    assert iz == (number(c(1)) - 1) / 2
    for s, i in itertools.product(spinxyz(c(1)), (ix, iy, iz)):
        assert komutator(s, i) == 0


def test_symmetries_of_the_hubbard_dimer(ns):
    c, t, U = ns["c"], ns["t"], ns["U"]
    h = -t * hop(c(1), c(2)) + U * (hubbard(c(1)) + hubbard(c(2)))
    assert conj(h) == h
    for s in manyspin([c(1), c(2)]):
        assert komutator(h, s).expand() == 0
    assert komutator(h, number(c(1)) + number(c(2))) == 0
    # At half filling (mu = U/2) the bipartite model also conserves isospin.
    hph = h - U / 2 * (number(c(1)) + number(c(2)))
    for i in manyisospin([c(1), c(2)], [0, 1]):
        assert komutator(hph, i).expand() == 0


def test_projectors_resolve_the_identity(ns):
    c = ns["c"]
    p = [projector(c(1), w) for w in (PROJ0, PROJUP, PROJDO, PROJ2)]
    assert sum(p) == 1
    for i, j in itertools.product(range(4), repeat=2):
        assert p[i] * p[j] == (p[i] if i == j else 0)


def test_spin_matrices():
    for S_ in (Rational(1, 2), 1, Rational(3, 2), 2):
        x, y, z = spinmatrixX(S_), spinmatrixY(S_), spinmatrixZ(S_)
        assert sp.simplify(x * y - y * x - I * z) == sp.zeros(*x.shape)
        cas = sp.simplify(x * x + y * y + z * z)
        assert cas == S_ * (S_ + 1) * sp.eye(x.shape[0])


# --- expectation values ------------------------------------------------------------

def test_vacuum_expectation_values(ns):
    c, a, k, q = ns["c"], ns["a"], ns["k"], ns["q"]
    assert vev(c(AN, 1, UP) * c(CR, 1, UP)) == 1
    assert vev(c(CR, 1, UP) * c(AN, 1, UP)) == 0
    assert vev(c(AN, k, UP) * c(CR, q, UP)) == KroneckerDelta(k, q)
    assert vev(c(CR, 1, UP)) == 0
    assert vev(Expr(5)) == 5
    # <0| a^n (a^dag)^n |0> = n!
    for n in range(5):
        assert vev(a(AN) ** n * a(CR) ** n) == sp.factorial(n)


def test_wick_agrees_with_canonical_ordering(ns):
    """Sum over pairings of an unordered string == identity part of its canonical form."""
    from pysneg.core import _single_op
    from pysneg.vev import _wick
    c, a = ns["c"], ns["a"]
    rng = random.Random(7)
    modes = [(c, (j, s)) for j in (1, 2) for s in (UP, DO)] + [(a, ())]
    nonzero = 0
    for trial in range(300):
        if trial % 2:
            # annihilation operators followed by the matching creation operators
            chosen = rng.choices(modes, k=rng.randint(1, 3))
            ops = [fam(AN, *idx) for fam, idx in chosen]
            tail = [fam(CR, *idx) for fam, idx in chosen]
            rng.shuffle(tail)
            ops += tail
        else:
            ops = [fam(rng.choice((CR, AN)), *idx)
                   for fam, idx in rng.choices(modes, k=rng.choice((2, 4, 6)))]
        v = vev(nc(*ops))
        assert _wick(tuple(_single_op(o) for o in ops)) == v
        nonzero += v != 0
    assert nonzero > 50


def test_fermi_sea(ns):
    cs, k, q = ns["cs"], ns["k"], ns["q"]
    assert vev(number(cs(-1), UP)) == 1      # occupied level
    assert vev(number(cs(1), UP)) == 0       # empty level
    assert isannihilation(cs(CR, -1, UP)) and iscreation(cs(AN, -1, UP))
    assert isannihilation(cs(AN, 1, UP)) and iscreation(cs(CR, 1, UP))
    assert isannihilation(cs(AN, k, UP)) is None
    n = vev(cs(CR, k, UP) * cs(AN, q, UP))
    assert n == KroneckerDelta(k, q) * sp.Heaviside(-k)
    # particle-hole excitation energy: <ph| ph> = theta(k) theta(-q)
    ph = cs(CR, k, UP) * cs(AN, q, UP)
    norm = SimplifyKD(vevwick(conj(ph) * ph))
    assert sp.simplify(norm.subs({k: 2, q: -3})) == 1
    assert sp.simplify(norm.subs({k: -2, q: -3})) == 0
    # a numerical level decides the step function of its symbolic partner
    assert vevwick(cs(AN, 1, UP) * cs(CR, k, UP)) == KroneckerDelta(1, k)
    assert vevwick(cs(CR, k, UP) * cs(AN, 1, UP)) == 0
    # with a definite sign of k the canonical order suffices
    kp = sp.Symbol("kp", positive=True)
    assert vev(cs(AN, kp, UP) * cs(CR, kp, UP)) == 1


def test_wick_theorem_for_operators(ns):
    from pysneg.core import _single_op
    c, cs, a, k1, k2 = ns["c"], ns["cs"], ns["a"], ns["k1"], ns["k2"]
    th = sp.Heaviside
    # bilinears in the Fermi sea: normal-ordered part plus contraction
    assert wick(cs(CR, k1, UP) * cs(AN, k2, UP)) == \
        dd(cs(CR, k1, UP), cs(AN, k2, UP)) + KroneckerDelta(k1, k2) * th(-k1)
    w = wick(cs(AN, k1, UP) * cs(CR, k2, UP))
    # delta(k1, k2) theta(k2), which SimplifyKD writes with the first index
    assert SimplifyKD(w - dd(cs(AN, k1, UP), cs(CR, k2, UP))) == KroneckerDelta(k1, k2) * th(k1)
    assert SimplifyKD(w - dd(cs(AN, k1, UP), cs(CR, k2, UP)) - KroneckerDelta(k1, k2) * th(k2)) == 0
    # empty band: the canonical order is the normal order
    assert wick(c(AN, 1, UP) * c(CR, 1, UP)) == 1 - dd(c(CR, 1, UP), c(AN, 1, UP))
    assert wick(c(CR, 1, UP)) == dd(c(CR, 1, UP)) and wick(Expr(5)) == 5
    # a a a^+ a^+ = :a^+ a^+ a a: + 4 :a^+ a: + 2
    assert wick(a(AN) ** 2 * a(CR) ** 2) == dd(a(CR), a(CR), a(AN), a(AN)) + 4 * dd(a(CR), a(AN)) + 2

    # properties of normal-ordered products
    x, y = c(CR, 1, UP), c(AN, 2, UP)
    assert dd() == 1 and dd(3) == 3 and dd(x) != x
    assert dd(x, y) == -dd(y, x) and dd(x, x) == 0                           # fermions anticommute
    assert dd(a(AN), a(CR)) == dd(a(CR), a(AN))                              # bosons commute
    assert dd(a(AN), x) == dd(x, a(AN))
    assert dd(2 * x + y, a(CR)) == 2 * dd(x, a(CR)) + dd(y, a(CR))           # linear
    assert dd(dd(x), y) == dd(x, y) and dd(dd(x, y)) == dd(x, y)             # nested
    assert dd(y * x) == -dd(x, y) and dd(c(AN, 1, UP) * x) == 1 - dd(x, c(AN, 1, UP))
    assert conj(dd(x, y)) == dd(c(CR, 2, UP), c(AN, 1, UP))
    assert dd(cs(CR, k1, UP), cs(AN, k2, UP)).subs(k2, 3) == dd(cs(CR, k1, UP), cs(AN, 3, UP))
    assert dd(cs(CR, k1, UP), cs(CR, k2, UP)).subs(k2, k1) == 0
    assert dd(x, y).free_symbols == set() and dd(cs(CR, k1, UP)).free_symbols == {k1}
    assert vev(dd(x, y)) == 0 and vevwick(dd(cs(CR, k1, UP), cs(AN, k1, UP))) == 0
    # products of normal-ordered products stay as they are
    n1, n2 = dd(cs(CR, k1, UP), cs(AN, k1, UP)), dd(cs(CR, k2, UP), cs(AN, k2, UP))
    (s, coeff), = (n1 * n2).terms.items()
    assert len(s) == 2 and coeff == 1 and n1 * n2 != dd(n1, n2)
    assert n1 * x != x * n1
    # <:n_k: :n_q:> = delta_kq theta(-k) theta(k)
    assert sp.expand(vevwick(n1 * n2) - KroneckerDelta(k1, k2) * th(-k1) * (1 - th(-k2))) == 0
    assert vev(ddexpand(n1 * n2) - cs(CR, k1, UP) * cs(AN, k1, UP) * cs(CR, k2, UP) * cs(AN, k2, UP)
               + th(-k1) * cs(CR, k2, UP) * cs(AN, k2, UP) + th(-k2) * cs(CR, k1, UP) * cs(AN, k1, UP)
               ) == th(-k1) * th(-k2)
    assert snegtex(dd(x, y)) == "{:}c^\\dagger_{1\\uparrow} c_{2\\uparrow}{:}"
    assert repr(dd(x, y)) == "dd(c(CR, 1, UP)*c(AN, 2, UP))"
    with pytest.raises(ValueError):
        dd(ns["S"](1, SPININDEXz))
    with pytest.raises(ValueError):
        wick(ns["S"](1, SPININDEXz))
    with pytest.raises(ValueError):
        wick(n1 * n2)

    # Definition of the normal order for random sequences of operators: those
    # that create excitations of the reference state stand to the left, with
    # the sign of the permutation of the fermions.
    rng = random.Random(11)
    modes = [(c, (1, UP)), (cs, (-1, UP)), (cs, (-1, DO)), (cs, (-2, UP)), (cs, (1, UP)), (a, ())]
    for trial in range(200):
        ops = [fam(rng.choice((CR, AN)), *idx) for fam, idx in rng.choices(modes, k=rng.randint(1, 6))]
        single = [_single_op(o) for o in ops]
        if len(set(single)) < len(single):
            continue
        order = sorted(range(len(ops)), key=lambda i: single[i].role)
        fermions = [i for i in order if single[i].sp.is_fermion]
        sign = (-1) ** sum(1 for m, i in enumerate(fermions) for j in fermions[m + 1:] if i > j)
        assert ddexpand(dd(*ops)) == sign * nc(*[ops[i] for i in order])
        assert wick(nc(*ops)) == dd(nc(*ops))            # the canonical order is the normal order
    # Levels of undetermined sign: contractions. The theorem, its inverse,
    # the expectation value, and the result for numerical levels.
    q1, q2, q3, q4 = sp.symbols("q1:5", real=True)
    modes = [(cs, (q1, UP)), (cs, (q2, UP)), (cs, (q1, DO)), (cs, (q3, UP)), (c, (1, UP)), (a, ())]
    contracted = 0
    for trial in range(150):
        ops = [fam(rng.choice((CR, AN)), *idx) for fam, idx in rng.choices(modes, k=rng.randint(2, 5))]
        x = nc(*ops)
        w = wick(x)
        assert (ddexpand(w) - x).expand().is_zero
        assert sp.expand(ddreplace(w, lambda X: 0).as_scalar() - vevwick(x)) == 0 and vev(w) == vevwick(x)
        contracted += any(coeff.has(th) for coeff in w.terms.values())
        for levels in ({q1: -1, q2: 2, q3: -3}, {q1: 2, q2: 2, q3: -1}, {q1: -2, q2: -2, q3: -2}):
            assert w.subs(levels) == wick(x.subs(levels)) == dd(x.subs(levels))
    assert contracted > 25

    # symbolic levels: the theorem and its inverse, the expectation value
    x = cs(CR, q1, UP) * cs(AN, q2, UP) * cs(CR, q3, UP) * cs(AN, q4, UP)
    w = wick(x)
    assert len(w.terms) == 6 and (ddexpand(w) - x).expand() == 0
    assert sp.expand(ddreplace(w, lambda X: 0).as_scalar() - vevwick(x)) == 0
    # density-density interaction between opposite spins: no exchange terms
    w = wick(cs(CR, q1, UP) * cs(AN, q2, UP) * cs(CR, q3, DO) * cs(AN, q4, DO))
    n_up, n_do = KroneckerDelta(q1, q2) * th(-q1), KroneckerDelta(q3, q4) * th(-q3)
    assert w == (dd(cs(CR, q1, UP), cs(AN, q2, UP), cs(CR, q3, DO), cs(AN, q4, DO))
                 + n_up * dd(cs(CR, q3, DO), cs(AN, q4, DO)) + n_do * dd(cs(CR, q1, UP), cs(AN, q2, UP))
                 + n_up * n_do)
    # band energy: H = sum_k eps_k :c^+_k c_k: + sum_k eps_k theta(-k)
    k, epsf = ns["k"], ns["epsf"]
    H = sum(epsf(k) * cs(CR, k, UP) * cs(AN, k, UP), k)
    assert wick(H) == sum(epsf(k) * dd(cs(CR, k, UP), cs(AN, k, UP)), k) + sum(epsf(k) * th(-k), k)
    assert ddexpand(wick(H)) == H
    assert ddreplace(wick(H), lambda X: 0) == sum(epsf(k) * th(-k), k)
    # sums with normal-ordered products in momentum space
    ck, kk, qq = ns["ck"], ns["kk"], ns["qq"]
    rho = sum(dd(ck(CR, kk + qq, UP), ck(AN, kk, UP)), kk)
    assert sumMomentumCanonical(rho) == rho and conj(rho) == sum(dd(ck(CR, kk, UP), ck(AN, kk + qq, UP)), kk)


def test_simplifykd(ns):
    k, q = ns["k"], ns["q"]
    th = sp.Heaviside
    assert SimplifyKD(th(k) * th(-k)) == 0
    assert SimplifyKD(th(k) + th(-k)) == 1
    assert SimplifyKD(KroneckerDelta(k, q) ** 2) == KroneckerDelta(k, q)
    assert SimplifyKD(KroneckerDelta(k, q) * th(k) * th(-q)) == 0
    assert SimplifyKD(th(k) ** 3) == th(k)
    assert SimplifyKD(KroneckerDelta(1, k) * th(-k)) == 0
    assert SimplifyKD(KroneckerDelta(k, -2) * th(-k) * q) == KroneckerDelta(k, -2) * q
    # delta(k, q) theta(q) = delta(k, q) theta(k), for sums of terms as well
    k1, k2, x = ns["k1"], ns["k2"], ns["x"]
    kd = KroneckerDelta(k, q)
    assert SimplifyKD(kd * (th(k) - th(q))) == 0
    assert SimplifyKD(kd * th(-q) - kd * th(-k)) == 0
    assert SimplifyKD(KroneckerDelta(k, -q) * (th(k) - th(-q))) == 0
    assert SimplifyKD(kd * th(k) * th(q)) == kd * th(k)
    assert SimplifyKD(kd * (th(k) + th(-q))) == kd
    assert SimplifyKD(kd * KroneckerDelta(k1, q) * (th(k) - th(k1))) == 0
    assert SimplifyKD(x * KroneckerDelta(k1, k2) * (th(-k1) - th(-k2))) == 0
    # only step functions are rewritten, and only for a delta of two symbols
    fn = sp.Function("fn")
    assert SimplifyKD(kd * (fn(k) - fn(q))) == kd * (fn(k) - fn(q))
    assert SimplifyKD(KroneckerDelta(k, q + 1) * th(k)) == KroneckerDelta(k, q + 1) * th(k)
    assert SimplifyKD(th(k) - th(q)) == th(k) - th(q)
    cs = ns["cs"]
    assert SimplifyKD(vev(cs(AN, k, UP) * cs(CR, q, UP))) == kd * th(k)


# --- Fock space ------------------------------------------------------------------------

def test_occupation_vectors_agree_with_operator_algebra(ns):
    c = ns["c"]
    orbs = [c(1), c(2), c(3)]
    space = makebasis(orbs)
    ops = space.creation_operators()
    rng = random.Random(3)
    pool = ops + [conj(o) for o in ops]
    for _ in range(100):
        x = nc(*rng.choices(pool, k=rng.randint(1, 4)))
        v = rng.choice(nonebasisvc(orbs)[0][1])
        # x |v>, computed with bit operations and with the operator algebra
        assert vc2ops(ap(x, v)) == zeroonvac(x * vc2ops(v))
        assert ops2vc(vc2ops(v)) == v


def test_basis_dimensions(ns):
    c, f = ns["c"], ns["f"]
    for n in (1, 2, 3, 4):
        orbs = [c(i) for i in range(1, n + 1)]
        assert sum(len(v) for _, v in qszbasisvc(orbs)) == 4 ** n
        assert sum(len(v) for _, v in qbasisvc(orbs)) == 4 ** n
        # every (Q, S) multiplet has 2S + 1 members
        assert sum((2 * qn[1] + 1) * len(v) for qn, v in qsbasisvc(orbs)) == 4 ** n
    b = qszbasisvc([c(1), c(2)])
    assert {qn: len(v) for qn, v in b}[(0, 0)] == 4
    assert sum(len(v) for _, v in qbasisvc([f(1), f(2), f(3)])) == 8


def test_qs_basis_states_are_orthonormal_highest_weight_states(ns):
    c = ns["c"]
    orbs = [c(1), c(2), c(3)]
    basis = qsbasisvc(orbs)
    sx, sy, sz, ss = manyspin(orbs)
    ntot = sum(number(o) for o in orbs)
    allvecs = [(qn, v) for qn, vecs in basis for v in vecs]
    for (q, s), v in allvecs:
        assert ap(ntot, v).equals((q + len(orbs)) * v)
        assert ap(sz, v).equals(s * v)
        assert ap(ss, v).equals(s * (s + 1) * v)
    for (_, v1), (_, v2) in itertools.combinations_with_replacement(allvecs, 2):
        assert sp.simplify(scalarproductvc(v1, v2)) == (1 if v1 is v2 else 0)


def test_basis_generators_reject_unsupported_operators(ns):
    with pytest.raises(TypeError):
        qsbasisvc([ns["f"](1)])
    with pytest.raises(TypeError):
        makebasis([ns["a"]()])
    makebasis([ns["c"](1)])
    with pytest.raises(ValueError):
        ap(ns["c"](CR, 2, UP), vacuum())
    with pytest.raises(ValueError):
        vc(1, 0, 0)


# --- matrix representations ---------------------------------------------------------------

def test_hubbard_dimer_spectrum(ns):
    c, t, U = ns["c"], ns["t"], ns["U"]
    h = -t * hop(c(1), c(2)) + U * (hubbard(c(1)) + hubbard(c(2)))
    mats = dict(makematricesbzvc(h, qsbasisvc([c(1), c(2)])))
    # half filling, singlet sector: U and (U -+ sqrt(U^2 + 16 t^2))/2
    ev = mats[(0, 0)].eigenvals()
    expected = {U, (U - sqrt(U ** 2 + 16 * t ** 2)) / 2, (U + sqrt(U ** 2 + 16 * t ** 2)) / 2}
    assert len(ev) == 3
    for e in ev:
        assert any(sp.simplify(e - x) == 0 for x in expected)
    assert mats[(0, 1)] == sp.Matrix([[0]])             # triplet
    assert set(mats[(-1, Rational(1, 2))].eigenvals()) == {t, -t}   # one electron


def test_sparse_and_dense_matrices_agree(ns):
    c, t, U = ns["c"], ns["t"], ns["U"]
    orbs = [c(1), c(2), c(3)]
    h = -t * (hop(c(1), c(2)) + hop(c(2), c(3))) + U * sum(hubbard(o) for o in orbs)
    states = nonebasisvc(orbs)[0][1]
    vals = {t: 1.0, U: 4.0}
    dense = np.array(matrixrepresentationvc(h, states).subs(vals).tolist(), dtype=float)
    sparse = matrixrepresentationvcsparse(h, states, subs=vals)
    assert sparse.shape == (64, 64) and sparse.dtype == float
    assert np.allclose(sparse.toarray(), dense)
    assert np.allclose(dense, dense.T)
    with pytest.raises(ValueError):
        matrixrepresentationvcsparse(h, states)
    # the spectrum does not depend on the basis
    blocks = [np.array(m.subs(vals).tolist(), dtype=float)
              for _, m in makematricesbzvc(h, qszbasisvc(orbs))]
    ev_blocks = np.sort(np.concatenate([np.linalg.eigvalsh(b) for b in blocks]))
    assert np.allclose(ev_blocks, np.linalg.eigvalsh(dense))


def test_operator_and_vector_bases_give_the_same_matrices(ns):
    c, HH = ns["c"], ns["HH"]
    orbs = [c(1), c(2)]
    for (qn1, m1), (qn2, m2) in zip(makematricesbzvc(HH, qsbasisvc(orbs)),
                                    makematricesbzop(HH, qsbasis(orbs))):
        assert qn1 == qn2 and sp.simplify(m1 - m2) == sp.zeros(*m1.shape)


def test_complex_hopping_gives_a_hermitian_matrix(ns):
    c, z = ns["c"], ns["z"]
    h = genhop(z, c(1), c(2))
    states = [v for _, vecs in qszbasisvc([c(1), c(2)]) for v in vecs]
    m = matrixrepresentationvc(h, states)
    assert m == m.H
    num = matrixrepresentationvcsparse(h, states, subs={z: 1 + 2j})
    assert num.dtype == complex
    assert np.allclose(num.toarray(), num.toarray().conj().T)


# --- output ------------------------------------------------------------------------------------

def test_latex(ns):
    c, f, a, t = ns["c"], ns["f"], ns["a"], ns["t"]
    lt = fermion("ltc")
    assert snegtex(lt(CR, 1, UP)) == "\\mathrm{ltc}^\\dagger_{1\\uparrow}"
    assert snegtex(lt(AN, 1, 2, DO)) == "\\mathrm{ltc}_{1,2\\downarrow}"
    assert snegtex(f(CR, 1) * f(AN, 2)) == "f^\\dagger_{1} f_{2}"
    assert snegtex(a(CR)) == "a^\\dagger" and snegtex(a(AN, 3)) == "a_{3}"
    assert snegtex(-t * c(CR, 1, UP) * c(AN, 2, UP)) == "-t c^\\dagger_{1\\uparrow} c_{2\\uparrow}"
    assert snegtex(Expr(0)) == "0"
    assert repr(c(CR, 1, UP) * c(AN, 2, DO)) == "c(CR, 1, UP)*c(AN, 2, DO)"


# --- basis tools ------------------------------------------------------------

def test_small_utilities(ns):
    c = ns["c"]
    assert interleave([1, 2], [3, 4]) == [1, 3, 2, 4]
    assert keyselect([(1, "a"), (2, "b"), (1, "c")], 1) == [(1, "a"), (1, "c")]
    assert keymerge([(2, ["b"]), (1, ["a"]), (2, ["c", "d"])]) == [(1, ["a"]), (2, ["b", "c", "d"])]
    space = makebasis([c(1), c(2)])
    # modes are counted from 0, in the order (1 up, 1 down, 2 up, 2 down)
    assert op2ndx(c(AN, 2, UP)) == 2 and op2ndx(c(CR, 1, DO), space) == 1
    assert ndx2op(3) == c(CR, 2, DO)
    assert all(op2ndx(ndx2op(n)) == n for n in range(4))
    assert goodopQ(c(AN, 1, UP)) and not goodopQ(c(CR, 3, UP))
    with pytest.raises(ValueError):
        op2ndx(c(CR, 3, UP))
    assert len(basis(c(1))) == 4 and len(direct(basis(c(1)), basis(c(2)))) == 16


def test_floating_point_zero_coefficients(ns):
    c = ns["c"]
    assert Expr(0.0).is_zero
    assert (0.0 * c(CR, 1, UP)).is_zero
    assert matrixhop(np.zeros((2, 2)), c(1), c(2)).is_zero


def test_invertspin(ns):
    c, g, f = ns["c"], ns["g"], ns["f"]
    x = c(CR, 1, UP) * c(AN, 2, DO) + 3 * c(CR, 2, DO) * c(CR, 2, UP)
    assert invertspin(x) == c(CR, 1, DO) * c(AN, 2, UP) + 3 * c(CR, 2, UP) * c(CR, 2, DO)
    assert invertspin(invertspin(x)) == x
    # spin inversion reverses S_z and leaves S.S invariant
    assert invertspin(spinz(c(1))) == -spinz(c(1))
    assert invertspin(spinspin(c(1), c(2))).equals(spinspin(c(1), c(2)))
    assert invertspin(g(CR, Rational(3, 2))) == g(CR, -Rational(3, 2))
    assert invertspin(spinz(g())) == -spinz(g())
    assert invertspin(f(CR, 1)) == f(CR, 1)


def test_matrixhop(ns):
    c, t, z = ns["c"], ns["t"], ns["z"]
    T = sp.Matrix([[t, z], [2, I]])
    h = matrixhop(T, c(1), c(2))
    assert h.conj().equals(h)
    assert matrixhop(sp.eye(2), c(1), c(2)) == hop(c(1), c(2))
    # sigma_x hopping is the spin-flip hopping
    assert matrixhop(PauliX, c(1), c(2)) == spinfliphop(c(1), c(2))
    with pytest.raises(ValueError):
        matrixhop(sp.eye(3), c(1), c(2))
    with pytest.raises(TypeError):
        matrixhop(sp.eye(2), ns["f"](1), ns["f"](2))


def test_orthogonalisation(ns):
    c, x = ns["c"], ns["x"]
    makebasis([c(1), c(2)])
    ref = [vc(1, 0, 0, 0), vc(0, 0, 1, 0), vc(0, 1, 0, 0)]
    vecs = [ref[0] + I * ref[1], x * ref[0] + ref[1] - ref[2], 2 * ref[0] + 2 * I * ref[1],
            ref[2] * 3]
    out = orthogvc(vecs, ref)
    assert len(out) == 3                      # the third vector depends on the first
    # SymPy does not reduce the nested square roots in the overlaps to
    # closed form; evaluate them for two values of the parameter instead.
    for value in (0.7, -2.3):
        for i, u in enumerate(out):
            for j, v in enumerate(out):
                ov = complex(scalarproductvc(u, v).subs(x, value))
                assert ov == pytest.approx(1 if i == j else 0, abs=1e-12)
    assert orthogvc([], ref) == [] and orthogvc([ref[0] - ref[0]], ref) == []
    ops = orthogop([c(CR, 1, UP) + c(CR, 2, UP), c(CR, 1, UP)], [c(CR, 1, UP), c(CR, 2, UP)])
    assert [[sp.simplify(scalarproductop(u, v)) for v in ops] for u in ops] == [[1, 0], [0, 1]]
    with pytest.raises(ValueError):
        orthogbasisvc(qbasisvc([c(1)]), qszbasisvc([c(1)]))


def test_isospin_basis_consists_of_highest_weight_states(ns):
    c = ns["c"]
    orbitals, nn = [c(1), c(2), c(3)], [0, 1, 0]
    iso = quickISObasis(orbitals, nn)
    # multiplets fill the Fock space: sum (2I+1)(2S+1) = 4^3
    assert sum((2 * qn[0] + 1) * (2 * qn[1] + 1) * len(v) for qn, v in iso) == 64
    ix, iy, iz, i2 = manyisospin(orbitals, nn)
    sx, sy, sz, s2 = manyspin(orbitals)
    iplus = (ix + I * iy).expand()
    makebasis(orbitals)
    for (i, s), ops in iso:
        for o in ops:
            v = ops2vc(o)
            assert ap(iplus, v).simplify().is_zero
            assert (ap(iz, v) - v * i).simplify().is_zero
            assert (ap(i2, v) - v * (i * (i + 1))).simplify().is_zero
            assert (ap(s2, v) - v * (s * (s + 1))).simplify().is_zero
    with pytest.raises(ValueError):
        quickISObasis(orbitals, [0, 1])


def test_parity_basis(ns):
    c, d, t, U = ns["c"], ns["d"], ns["t"], ns["U"]
    orbitals = [c(1), d(), c(2)]
    bz = qsbasis(orbitals)
    lr = transformtoLR(bz, orbitals)
    assert sum(len(v) for _, v in lr) == sum(len(v) for _, v in bz)
    mapping = lrmap(orbitals)
    # the reflection is an involution and exchanges the outer orbitals
    assert maporbitals(maporbitals(c(CR, 1, UP) * d(AN, DO), mapping), mapping) == c(CR, 1, UP) * d(AN, DO)
    assert maporbitals(c(CR, 1, UP) * c(AN, 2, DO), mapping) == c(CR, 2, UP) * c(AN, 1, DO)
    for qn, vecs in lr:
        for v in vecs:
            assert (maporbitals(v, mapping) - qn[-1] * v).simplify().is_zero
    # a reflection-symmetric Hamiltonian does not mix the two parities
    H = -t * (hop(c(1), d()) + hop(d(), c(2))) + U * hubbard(d())
    makebasis(orbitals)
    vcbasis = bzop2bzvc(lr)
    assert vcbasis == transformtoLRvc(bz, orbitals)
    for (qn1, qn2), m in makeallmatricesbzvc(H, vcbasis):
        assert qn1 == qn2
    assert lrmap([[c(1), c(2)], [c(3), c(4)]])[(c, (1, UP))] == (c, (3, UP))


# --- exact diagonalisation --------------------------------------------------

def test_thermal_average_of_free_fermions(ns):
    c, d = ns["c"], ns["d"]
    e0, T = 0.3, 0.2
    fermi = 1 / (np.exp(e0 / T) + 1)
    assert thermalaverage(number(d(), UP), e0 * number(d()), [d()], T) == pytest.approx(fermi)
    # two levels coupled by hopping: bonding and antibonding levels at -+1
    H = -hop(c(1), c(2))
    n = thermalaverage(number(c(1)) + number(c(2)), H, [c(1), c(2)], 0.7)
    assert n == pytest.approx(2.0)            # particle-hole symmetry
    kin = thermalaverage(H, H, [c(1), c(2)], 0.7)
    assert kin == pytest.approx(-2 * np.tanh(1 / 1.4))
    # degenerate ground states enter with equal weights at T = 0
    assert thermalaverage(number(d(), UP), -number(d()) + 4 * hubbard(d()), [d()], 0) == pytest.approx(0.5)
    # parameters can be substituted
    eps = ns["eps"]
    assert thermalaverage(number(d()), eps * number(d()), [d()], 0, subs={eps: -1.0}) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        thermalaverage(number(d()), eps * number(d()), [d()], 0)
    with pytest.raises(ValueError):
        thermalaverage(number(d()), d(CR, UP) * d(AN, DO), [d()], 0)


def test_lehmann_representation(ns):
    c, d = ns["c"], ns["d"]
    U, e0, T = 2.0, -0.5, 0.5
    H = e0 * number(d()) + U * hubbard(d())
    # Hubbard atom: poles at e0 and e0 + U with weights 1 - <n_down>, <n_down>
    nd = thermalaverage(number(d(), DO), H, [d()], T)
    poles = lehmann(d(AN, UP), d(CR, UP), H, [d()], T)
    assert len(poles) == 2
    assert poles[0] == pytest.approx((e0, 1 - nd)) and poles[1] == pytest.approx((e0 + U, nd))
    # sum rules: sum w = <{A, B}>, sum w omega = <{[A, H], B}>
    H2 = -hop(c(1), c(2)) + 4 * (hubbard(c(1)) + hubbard(c(2))) - 1.5 * (number(c(1)) + number(c(2)))
    A, B = c(AN, 1, UP), c(CR, 1, UP)
    poles = lehmann(A, B, H2, [c(1), c(2)], 0.4)
    assert sum(w for _, w in poles) == pytest.approx(1.0)
    m1 = thermalaverage(antikomutator(komutator(A, H2), B), H2, [c(1), c(2)], 0.4)
    assert sum(w * om for om, w in poles) == pytest.approx(m1)
    # commutator Green's function of an even operator: sum w = <[A, B]>
    A, B = spinplus(c(1)), spinminus(c(2))
    poles = lehmann(A, B, H2, [c(1), c(2)], 0.4)
    assert sum(w for _, w in poles) == pytest.approx(
        thermalaverage(komutator(A, B), H2, [c(1), c(2)], 0.4), abs=1e-8)
    with pytest.raises(ValueError):
        lehmann(c(AN, 1, UP) + number(c(1)), B, H2, [c(1), c(2)], 0.4)


def test_schrieffer_wolff_for_matrices(ns):
    t, U = ns["t"], ns["U"]
    D, v = sp.symbols("Delta v", positive=True)
    # two levels: E = (D - sqrt(D^2 + 4 v^2))/2
    terms = schriefferwolffmatrix(sp.diag(0, D), [[0, v], [v, 0]], [0], 6)
    exact = sp.series((D - sp.sqrt(D**2 + 4 * v**2)) / 2, v, 0, 8).removeO()
    assert sp.simplify(sum(m[0, 0] for m in terms) - exact) == 0
    # Hubbard dimer at half filling, S_z = 0: the two singly occupied
    # configurations, then the two doubly occupied ones
    h0 = sp.diag(0, 0, U, U)
    V = sp.Matrix([[0, 0, -t, -t], [0, 0, t, t], [-t, t, 0, 0], [-t, t, 0, 0]])
    terms, gens = schriefferwolffmatrix(h0, V, [0, 1], 4, generator=True)
    assert terms[2] == sp.Matrix([[-2, 2], [2, -2]]) * t**2 / U       # J = 4 t^2/U
    assert terms[1].is_zero_matrix and terms[3].is_zero_matrix
    assert sp.simplify(terms[4].eigenvals(multiple=True)[-1] - 16 * t**4 / U**3) in (0, -16 * t**4 / U**3)
    for s in gens:
        assert (s + s.H).applyfunc(sp.simplify).is_zero_matrix        # anti-Hermitian
        assert s.extract([0, 1], [0, 1]).is_zero_matrix               # block-off-diagonal
    # numerical, non-diagonal H0: the series converges to the exact levels
    rng = np.random.default_rng(1)
    a = rng.normal(size=(6, 6))
    a = a + a.T
    h0n = np.zeros((6, 6))
    h0n[:2, :2] = 0.1 * a[:2, :2]
    h0n[2:, 2:] = 3 * np.eye(4) + 0.3 * a[2:, 2:]
    vn = np.zeros((6, 6))
    vn[:2, 2:] = 0.05 * a[:2, 2:]
    vn[2:, :2] = vn[:2, 2:].T
    vn[0, 1] = vn[1, 0] = 0.02
    exact = np.linalg.eigvalsh(h0n + vn)[:2]
    errors = [np.abs(np.linalg.eigvalsh(sum(schriefferwolffmatrix(h0n, vn, [0, 1], n))) - exact).max()
              for n in (2, 4, 6)]
    assert errors[0] > errors[1] > errors[2] and errors[2] < 1e-7
    # the order of the indices of P defines the order of rows and columns
    swapped = schriefferwolffmatrix(h0n, vn, [1, 0], 2)[2]
    assert np.allclose(swapped, schriefferwolffmatrix(h0n, vn, [0, 1], 2)[2][::-1, ::-1])
    with pytest.raises(ZeroDivisionError):
        schriefferwolffmatrix(sp.diag(0, 0), [[0, v], [v, 0]], [0], 2)
    with pytest.raises(ValueError):
        schriefferwolffmatrix(sp.Matrix([[0, v], [v, D]]), [[0, 0], [0, 0]], [0], 2)
    with pytest.raises(ValueError):
        schriefferwolffmatrix(sp.Matrix([[0, 0, 0], [0, D, v], [0, v, D]]), sp.zeros(3, 3), [0], 2)
    with pytest.raises(ValueError):
        schriefferwolffmatrix(sp.diag(0, D), [[0, v], [v, 0]], [0, 0], 2)


def _fock(ops):
    """All product states of the given creation operators (as operators to
    be applied to the vacuum) and their occupation numbers."""
    states, occs = [], list(itertools.product((0, 1), repeat=len(ops)))
    for occ in occs:
        st = Expr(1)
        for o, n in zip(ops, occ):
            if n:
                st = st * o
        states.append(st)
    return states, occs


def test_schrieffer_wolff_for_operators(ns):
    c, d, a = ns["c"], ns["d"], ns["a"]
    t, U, eps, x, y = ns["t"], ns["U"], ns["eps"], ns["x"], ns["y"]
    # Hubbard dimer at half filling: J = 4 t^2/U, and the singlet energy
    # (U - sqrt(U^2 + 16 t^2))/2 = -4 t^2/U + 16 t^4/U^3 - ...
    H0 = U * (hubbard(c(1)) + hubbard(c(2)))
    V = -t * hop(c(1), c(2))
    P = projector1(c(1)) * projector1(c(2))
    heis = P * (spinspin(c(1), c(2)) - Rational(1, 4))
    h, gens = schriefferwolff(H0, V, P, 4, generator=True)
    assert h[0] == 0 and h[1] == 0 and h[3] == 0
    assert h[2] == 4 * t**2 / U * heis
    assert (h[4] + 16 * t**4 / U**3 * heis).simplify() == 0
    u = sp.Symbol("u", positive=True)
    series = sp.series((u - sp.sqrt(u**2 + 16 * t**2)) / 2, t, 0, 6).removeO()
    assert sp.simplify(-4 * t**2 / u + 16 * t**4 / u**3 - series) == 0      # S.S - 1/4 = -1
    S1 = gens[0]
    assert conj(S1) == -S1
    assert komutator(H0, S1) == V - P * V * P - (1 - P) * V * (1 - P)
    assert P * S1 * P == 0
    assert schriefferwolff(H0, V, P, 2)[2] == h[2]
    assert schriefferwolff(H0, V, P, 0) == [0]
    # eigenoperators of the Hubbard atom
    Hat = eps * number(d()) + U * hubbard(d())
    eo = eigenoperators(d(CR, UP), Hat)
    assert sorted((w for w, _ in eo), key=str) == sorted((eps, eps + U), key=str)
    assert sum(o for _, o in eo) == d(CR, UP)
    for w, o in eo:
        assert (komutator(Hat, o) - w * o).simplify() == 0
    # Anderson impurity coupled to one level, with a magnetic field on the
    # impurity as a part of the perturbation (so that the third order does
    # not vanish): the terms agree with the matrix form of the transformation
    HA = Hat + x * number(c(1))
    VA = t * hop(c(1), d())
    VZ = VA + y * (number(d(), UP) - number(d(), DO))
    states, occs = _fock([d(CR, UP), d(CR, DO), c(CR, 1, UP), c(CR, 1, DO)])
    pind = [i for i, o in enumerate(occs) if o[0] + o[1] == 1]
    assert len(pind) == 8
    vals = {eps: -1, U: 3, x: Rational(1, 5), y: Rational(1, 7), t: 1}
    num = lambda e: np.array(sp.Matrix(matrixrepresentationop(e, states)).subs(vals), dtype=float)  # noqa: E731
    ref = schriefferwolffmatrix(num(HA), num(VZ), pind, 3)
    hA = schriefferwolff(HA, VZ, projector1(d()), 3)
    q = [i for i in range(16) if i not in pind]
    for m, r in zip(hA, ref):
        m = num(m)
        assert np.allclose(m[np.ix_(pind, pind)], r, atol=1e-12)
        assert not m[np.ix_(q, pind)].any() and not m[np.ix_(q, q)].any()
    assert np.abs(ref[2]).max() > 0.1 and np.abs(ref[3]).max() > 0.01
    # Kondo exchange coupling: E(triplet) - E(singlet) = J
    h2 = schriefferwolff(HA, VA, projector1(d()), 2)[2]
    two = [c(CR, 1, UP) * d(CR, UP), c(CR, 1, UP) * d(CR, DO), c(CR, 1, DO) * d(CR, UP)]
    M = sp.Matrix(matrixrepresentationop(h2, two))
    J = 2 * t**2 * (1 / (x - eps) + 1 / (eps + U - x))
    assert sp.simplify(M[0, 0] - (M[1, 1] - M[1, 2]) - J) == 0
    assert sp.simplify(J - 2 * U * t**2 / ((x - eps) * (eps + U - x))) == 0
    # boson-assisted hybridisation (the energy denominators contain the
    # boson energy), compared with the matrix form for two electrons and up
    # to two bosons; the rows of the states without bosons are not affected
    # by the truncation
    HB = HA + y * a(CR) * a(AN)
    VB = VA * (a(CR) + a(AN))
    hB = schriefferwolff(HB, VB, projector1(d()), 2)[2]
    pairs = [(s, o) for s, o in zip(states, occs) if sum(o) == 2]
    st = [a(CR)**n / sp.sqrt(sp.factorial(n)) * s for n in range(3) for s, _ in pairs]
    numb = lambda e: np.array(sp.Matrix(matrixrepresentationop(e, st)).subs(vals), dtype=float)  # noqa: E731
    pb = [i for i in range(len(st)) if pairs[i % 6][1][0] + pairs[i % 6][1][1] == 1]
    refb = schriefferwolffmatrix(numb(HB), numb(VB), pb, 2)[2]
    low = [k for k, i in enumerate(pb) if i < 6]
    assert np.allclose(numb(hB)[np.ix_(pb, pb)][low], refb[low], atol=1e-12)
    assert np.abs(refb[low]).max() > 0.1 and np.abs(refb[low][:, len(low):]).max() > 0.1
    # X-operators: the same exchange coupling for the Hubbard dimer
    X = ns["X"]
    hX = schriefferwolff(U * (X(1, "2", "2") + X(2, "2", "2")), fermionstox(V, c, X),
                         (X(1, "UP", "UP") + X(1, "DO", "DO")) * (X(2, "UP", "UP") + X(2, "DO", "DO")), 2)[2]
    assert (hX - fermionstox(h[2], c, X)).simplify() == 0
    # errors
    with pytest.raises(ValueError):
        schriefferwolff(H0, V, number(c(1)), 2)                    # P^2 != P
    with pytest.raises(ValueError):
        schriefferwolff(eps * (number(d()) + number(c(1))), VA, projector1(d()), 2)      # resonance
    with pytest.raises(ValueError):
        schriefferwolff(H0, V, P, -1)


def test_schrieffer_wolff_on_lattices(ns):
    c, t, U, x, R, a1, a2 = ns["c"], ns["t"], ns["U"], ns["x"], ns["R"], ns["a1"], ns["a2"]
    H0 = U * sum(hubbard(c(R)), R)

    def heis(i, j):
        return projector1(c(i)) * projector1(c(j)) * (spinspin(c(i), c(j)) - Rational(1, 4))

    # Heisenberg model with anisotropic exchange on the square lattice
    V = -t * sum(hop(c(R), c(R + a1)) + x * hop(c(R), c(R + a2)), R)
    h = schriefferwolff(H0, V, (c, projector1), 2)
    assert h[0] == 0 and h[1] == 0
    J = 4 * t**2 / U
    sites = list(itertools.product(range(3), repeat=2))
    ref = sum(J * heis((i, j), ((i + 1) % 3, j)) + J * x**2 * heis((i, j), (i, (j + 1) % 3)) for i, j in sites)
    assert (sumCluster(h[2], (3, 3), {a1: (1, 0), a2: (0, 1)}) - ref).simplify() == 0
    # t-J model on a chain: the lattice result on a three-site ring agrees
    # with the transformation for explicit sites on the states without
    # doubly occupied sites
    V1 = -t * sum(hop(c(R), c(R + 1)), R)
    nodouble = lambda o: 1 - hubbard(o)  # noqa: E731
    hl = schriefferwolff(H0, V1, (c, nodouble), 2)
    Pr = nodouble(c(0)) * nodouble(c(1)) * nodouble(c(2))
    he = schriefferwolff(U * (hubbard(c(0)) + hubbard(c(1)) + hubbard(c(2))), clusterhop(-t, c, c, 1, (3,)), Pr, 2)
    states, occs = _fock([c(CR, i, sg) for i in range(3) for sg in (UP, DO)])
    states = [s for s, o in zip(states, occs) if all(o[2 * i] + o[2 * i + 1] < 2 for i in range(3))]
    assert len(states) == 27
    for m, r in zip(hl[1:], he[1:]):
        ml = sp.Matrix(matrixrepresentationop(sumCluster(m, (3,)), states))
        mr = sp.Matrix(matrixrepresentationop(r, states))
        assert not mr.is_zero_matrix and (ml - mr).applyfunc(sp.simplify).is_zero_matrix
    # errors
    with pytest.raises(ValueError):
        schriefferwolff(H0, V1, (c, projector1), 3)                 # rules: up to second order
    with pytest.raises(ValueError):
        schriefferwolff(H0, sum(c(CR, R, UP) + c(AN, R, UP), R), (c, projector1), 2)    # odd V
    with pytest.raises(ValueError):
        schriefferwolff(H0, -t * hop(c(1), c(2)), (c, projector1), 2)                   # no lattice sum


# --- equations of motion, Green's functions, Lindblad equation ---------------

def test_avg_symbols(ns):
    c, d = ns["c"], ns["d"]
    n = avg(number(d()))
    assert len(n.free_symbols) == 2 and all(isinstance(s, Avg) for s in n.free_symbols)
    assert avg(d(CR, UP)) == 0 and avg(3) == 3
    assert avg(d(AN, UP) * d(CR, UP)) == 1 - avg(d(CR, UP) * d(AN, UP))       # canonical order
    assert sp.conjugate(avg(c(CR, 1, UP) * c(AN, 2, UP))) == avg(c(CR, 2, UP) * c(AN, 1, UP))
    assert sp.conjugate(avg(number(d(), UP))) == avg(number(d(), UP))
    s = avg(d(CR, UP) * d(AN, DO))
    assert s.operator == d(CR, UP) * d(AN, DO)
    assert replaceavg(2 * s + 1, lambda o: 0.25) == 1.5
    assert replaceavg(s * number(d()), {s: 3}) == 3 * number(d())
    assert replaceavg(sp.Matrix([[s, 1]]), vev) == sp.Matrix([[0, 1]])


def test_equations_of_motion(ns):
    c, d, f = ns["c"], ns["d"], ns["f"]
    t, U, eps, HH = ns["t"], ns["U"], ns["eps"], ns["HH"]
    z = sp.Symbol("z")
    # resonant level and two-site chain
    assert greensfunction(f(AN), f(CR), eps * number(f()), z) == 1 / (z - eps)
    H2 = eps * (number(f(1)) + number(f(2))) - t * (f(CR, 1) * f(AN, 2) + f(CR, 2) * f(AN, 1))
    g = greensfunction(f(AN, 1), f(CR, 1), H2, z)
    assert sp.simplify(g - (1 / (z - eps - t) + 1 / (z - eps + t)) / 2) == 0
    # Hubbard atom: G = (1 - n)/(z - eps) + n/(z - eps - U), n = <n_down>
    Hat = eps * number(d()) + U * hubbard(d())
    n = avg(number(d(), DO))
    g = greensfunction(d(AN, UP), d(CR, UP), Hat, z)
    assert sp.simplify(g - (1 - n) / (z - eps) - n / (z - eps - U)) == 0
    assert spectralmoments(d(AN, UP), d(CR, UP), Hat, 2) == [
        1, sp.expand(eps + U * n), sp.expand(eps**2 + (2 * eps * U + U**2) * n)]
    # the closure reproduces the commutators: [O_i, H] = sum_j M_ij O_j, A = a . O
    for A, H in ((c(AN, 1, UP), HH), (spinplus(c(1)), HH), (number(d()) + d(CR, UP) * d(AN, DO), Hat)):
        ops, M, a = eomclosure(A, H)
        assert sum((o * x for o, x in zip(ops, a)), Expr(0)) == A
        for i, o in enumerate(ops):
            rhs = sum((ops[j] * M[i, j] for j in range(len(ops))), Expr(0))
            assert (komutator(o, H) - rhs).expand().is_zero
    assert liouvillian(c(AN, 1, UP), HH, 2)[2] == komutator(komutator(c(AN, 1, UP), HH), HH).expand()
    with pytest.raises(ValueError):
        eomclosure(c(AN, 1, UP), HH, maxoperators=5)
    with pytest.raises(ValueError):
        greensfunction(c(AN, 1, UP) + number(c(1)), c(CR, 1, UP), HH, z)


def test_greens_function_agrees_with_lehmann_representation(ns):
    c = ns["c"]
    H = -hop(c(1), c(2)) + 4 * (hubbard(c(1)) + hubbard(c(2))) - 2 * number(c(1)) - number(c(2))
    orbs, T, z = [c(1), c(2)], 0.3, 0.3 + 0.7j

    def th(o):
        return thermalaverage(o, H, orbs, T)

    for A, B in ((c(AN, 1, UP), c(CR, 1, UP)), (c(AN, 1, UP), c(CR, 2, UP)),
                 (spinz(c(1)), spinz(c(2))), (number(c(1)), number(c(2)))):
        exact = sum(w / (z - om) for om, w in lehmann(A, B, H, orbs, T))
        assert complex(greensfunction(A, B, H, z, average=th)) == pytest.approx(exact, abs=1e-9)
        # inexact Hamiltonian: eigendecomposition of the closure matrix
        g = greensfunction(A, B, H * 1.0, sp.Symbol("z"), average=th)
        assert complex(g.subs(sp.Symbol("z"), z)) == pytest.approx(exact, abs=1e-8)
        # moments of the spectral function
        m = spectralmoments(A, B, H, 3, average=th)
        for k in range(4):
            assert complex(m[k]) == pytest.approx(
                sum(w * om**k for om, w in lehmann(A, B, H, orbs, T)), abs=1e-8)
    # thermal averages are linear in the observable
    x = sp.Symbol("x")
    lin = thermalaverage(x * number(c(1)) + 2, H, orbs, T)
    assert lin.free_symbols == {x} and float(lin.subs(x, 3)) == pytest.approx(3 * th(number(c(1))) + 2)


def test_lehmann_does_not_depend_on_degenerate_eigenvectors(ns, monkeypatch):
    """The weights of the poles are sums over the transitions between
    degenerate levels; a transition alone depends on the choice of the
    eigenvectors within the multiplets, which differs between LAPACK builds."""
    from pysneg import exactdiag
    c = ns["c"]
    H = -hop(c(1), c(2)) + 4 * (hubbard(c(1)) + hubbard(c(2))) - 2 * number(c(1)) - number(c(2))
    orbs, T = [c(1), c(2)], 0.3
    pairs = ((c(AN, 1, UP), c(CR, 1, UP)), (c(AN, 1, UP), c(CR, 2, UP)),
             (spinz(c(1)), spinz(c(2))), (number(c(1)), number(c(2))))
    reference = [lehmann(A, B, H, orbs, T) for A, B in pairs]
    assert sum(w for om, w in reference[0]) == pytest.approx(1, abs=1e-13)
    eigen = exactdiag._eigen

    def rotated(rng):
        def f(h, orbitals, subs):
            vals, vecs = eigen(h, orbitals, subs)
            vecs = vecs.astype(complex)
            i = 0
            while i < len(vals):
                j = i + 1
                while j < len(vals) and abs(vals[j] - vals[i]) < 1e-9:
                    j += 1
                if j - i > 1:               # a random unitary matrix in the multiplet
                    m = rng.normal(size=(j - i, j - i)) + 1j * rng.normal(size=(j - i, j - i))
                    vecs[:, i:j] = vecs[:, i:j] @ np.linalg.qr(m)[0]
                i = j
            return vals, vecs
        return f

    for seed in range(5):
        monkeypatch.setattr(exactdiag, "_eigen", rotated(np.random.default_rng(seed)))
        for (A, B), ref in zip(pairs, reference):
            poles = lehmann(A, B, H, orbs, T)
            assert len(poles) == len(ref)
            for (om, w), (om0, w0) in zip(poles, ref):
                assert om == pytest.approx(om0, abs=1e-12) and w == pytest.approx(w0, abs=1e-12)


def test_lindblad_equation(ns):
    f, a = ns["f"], ns["a"]
    eps = ns["eps"]
    g1, g2 = sp.symbols("gamma1 gamma2", positive=True)
    # level coupled to a reservoir: d<n>/dt = -g1 <n> + g2 (1 - <n>)
    n = number(f())
    jumps = [(g1, f(AN)), (g2, f(CR))]
    assert lindbladadjoint(n, eps * n, jumps) == (-(g1 + g2) * n + g2).expand()
    assert lindbladadjoint(f(AN), eps * n, jumps) == ((-sp.I * eps - (g1 + g2) / 2) * f(AN)).expand()
    assert lindbladadjoint(1, eps * n, jumps) == 0                       # trace preservation
    # damped oscillator: d<a^dag a>/dt = -kappa <a^dag a>, d<a>/dt = (-i w - kappa/2) <a>
    nb = a(CR) * a(AN)
    assert lindbladadjoint(nb, eps * nb, [(g1, a(AN))]) == -g1 * nb
    assert lindbladadjoint(a(AN), eps * nb, [(g1, a(AN))]) == ((-sp.I * eps - g1 / 2) * a(AN)).expand()
    ops, M, coef = lindbladclosure(n, eps * n, jumps)
    assert ops == [n, 1] and M == sp.Matrix([[-(g1 + g2), g2], [0, 0]]) and coef == [1, 0]
    # matrix form: the stationary state has the occupation g2/(g1 + g2)
    L = lindbladmatrix(sp.Matrix([[0, 0], [0, eps]]),
                       [(g1, sp.Matrix([[0, 1], [0, 0]])), (g2, sp.Matrix([[0, 0], [1, 0]]))])
    rho = sp.Matrix([g1, 0, 0, g2]) / (g1 + g2)
    assert (L * rho).applyfunc(sp.simplify).is_zero_matrix
    assert sum(L.row(0) + L.row(3)) == 0                                 # trace preservation
    # operator form: the same spectrum as the equations for the expectation values
    H = 0.3 * number(f(1)) + 0.5 * (f(CR, 1) * f(AN, 2) + f(CR, 2) * f(AN, 1))
    jn = [(0.5, f(AN, 1)), (0.2, f(CR, 2))]
    Ln = lindbladmatrix(H, jn, [f(1), f(2)])
    assert Ln.shape == (16, 16)
    ev = np.linalg.eigvals(Ln.toarray())
    assert np.abs(ev).min() < 1e-10 and ev.real.max() < 1e-10            # stationary state, decay
    _, Mc, _ = lindbladclosure(number(f(1)), H, jn)
    for lam in np.linalg.eigvals(np.array(Mc.tolist(), dtype=complex)):
        assert np.abs(ev - lam).min() < 1e-8
    assert np.allclose(lindbladmatrix(np.diag([0.0, 0.3]), [(0.5, np.array([[0, 1], [0, 0]]))]).toarray(),
                       np.array(lindbladmatrix(sp.diag(0, 0.3), [(0.5, sp.Matrix([[0, 1], [0, 0]]))]).tolist(),
                                dtype=complex))
    with pytest.raises(ValueError):
        lindbladadjoint(n, eps * n, [f(AN)])
    with pytest.raises(ValueError):
        lindbladmatrix(np.eye(2), [(1.0, np.eye(3))])


# --- quadratic forms, Bogoliubov transformations, mean-field theory -----------

def test_quadratic_forms(ns):
    c, f, a, b = ns["c"], ns["f"], ns["a"], ns["b"]
    t, U, eps, x, z, HH = ns["t"], ns["U"], ns["eps"], ns["x"], ns["z"], ns["HH"]
    H0 = HH.subs(U, 0)
    modes = [c(1), c(2)]
    M, E0 = quadraticform(H0, modes)
    assert M.shape == (8, 8) and M == M.H and E0 == 2 * eps
    assert quadraticoperator(M, modes, E0) == H0
    h, e0 = quadraticform(H0, modes, bdg=False)
    assert e0 == 0 and quadraticoperator(h, modes) == H0
    assert sorted(h.eigenvals(multiple=True), key=str) == sorted([eps - t] * 2 + [eps + t] * 2, key=str)
    # pairing: Delta^T = -Delta for fermions, B^T = B for bosons
    Hp = eps * number(f(1)) + z * f(CR, 1) * f(CR, 2) + sp.conjugate(z) * f(AN, 2) * f(AN, 1)
    M, E0 = quadraticform(Hp, [f(1), f(2)])
    assert M[:2, 2:] == sp.Matrix([[0, z], [-z, 0]]) and M[2:, :2] == M[:2, 2:].H
    assert M[2:, 2:] == -M[:2, :2].T and quadraticoperator(M, [f(1), f(2)], E0) == Hp
    Hb = eps * a(CR) * a(AN) + x * (a(CR) * b(CR) + a(AN) * b(AN)) + z * a(CR) * a(CR) + sp.conjugate(z) * a(AN) * a(AN)
    M, E0 = quadraticform(Hb, [a, b])
    assert M[:2, 2:] == sp.Matrix([[2 * z, x], [x, 0]]) and M[2:, 2:] == M[:2, :2].conjugate()
    assert quadraticoperator(M, [a, b], E0) == Hb and E0 == -eps / 2
    # linear terms of bosons
    M, lin, E0 = quadraticform(eps * a(CR) * a(AN) + z * a(CR) + sp.conjugate(z) * a(AN), [a], linear=True)
    assert lin == [z] and E0 == -eps / 2
    for bad in (HH, H0 + c(CR, 1, UP), eps * a(CR) * a(AN) + a(CR) + a(AN)):
        with pytest.raises(ValueError):
            quadraticform(bad, [a] if bad.species() == {a} else modes)
    with pytest.raises(ValueError):
        quadraticform(Hp, [f(1), f(2)], bdg=False)                  # anomalous terms
    with pytest.raises(ValueError):
        quadraticform(H0 + a(CR) * a(AN), modes + [a])              # mixed statistics
    with pytest.warns(UserWarning):
        quadraticform(z * f(CR, 1) * f(AN, 2), [f(1), f(2)])        # not Hermitian


def test_quadratic_form_elementary_brackets(ns, monkeypatch):
    """For sums of single operators quadraticform uses the elementary
    (anti)commutators; the results are those of the products of expressions."""
    from pysneg import quadratic
    c, f, a, b = ns["c"], ns["f"], ns["a"], ns["b"]
    t, eps, x, z, w = ns["t"], ns["eps"], ns["x"], ns["z"], ns["w"]
    cs, HH, U = ns["cs"], ns["HH"], ns["U"]
    zc, wc = sp.conjugate(z), sp.conjugate(w)
    cases = [
        (HH.subs(U, 0) + x, [c(1), c(2)], {}),
        (z * f(CR, 1) * f(CR, 2) + zc * f(AN, 2) * f(AN, 1) + w * f(CR, 1) * f(AN, 2)
         + wc * f(CR, 2) * f(AN, 1) + eps * number(f(2)), [f(1), f(2)], {}),
        (0.3 * number(f(1)) - (1.7 + 0.2j) * f(CR, 1) * f(AN, 2) - (1.7 - 0.2j) * f(CR, 2) * f(AN, 1),
         [f(1), f(2)], {}),
        (eps * number(cs(1)) + t * hop(cs(1), cs(-1)) + x * bcs(cs(1)), [cs(1), cs(-1)], {}),
        (eps * a(CR) * a(AN) + x * (a(CR) * b(CR) + a(AN) * b(AN)) + z * a(CR) * a(CR)
         + zc * a(AN) * a(AN), [a, b], {}),
        (eps * a(CR) * a(AN) + z * a(CR) + zc * a(AN), [a], {"linear": True}),
        (eps * number(f(1)) - t * hop(f(1), f(2)), [f(1), f(2)], {"bdg": False}),
        # modes that are linear combinations of operators
        (eps * number(f(1)) - t * hop(f(1), f(2)),
         [lambda ty: (f(ty, 1) + f(ty, 2)) / sqrt(2), lambda ty: (f(ty, 1) - f(ty, 2)) / sqrt(2)],
         {"bdg": False}),
        (eps * number(f(1)) - t * hop(f(1), f(2)),
         [lambda ty: (f(ty, 1) + (I if ty == AN else -I) * f(ty, 2)) / sqrt(2),
          lambda ty: (f(ty, 1) - (I if ty == AN else -I) * f(ty, 2)) / sqrt(2)], {}),
        (Expr(0), [f(1)], {}),
    ]
    errors = [
        (hubbard(c(1)) + number(c(1)), [c(1)]),                      # quartic
        (number(f(1)) + number(f(3)), [f(1), f(2)]),                 # other operators
        (number(f(1)) + (a(CR) + a(AN)) * f(CR, 1), [f(1)]),
        (number(f(1)) + f(CR, 1) + f(AN, 1), [f(1)]),                # linear, fermions
        (a(CR) * a(AN) + number(f(1)), [a]),
    ]
    fast = [quadraticform(H, modes, **kw) for H, modes, kw in cases]
    messages = []
    for H, modes in errors:
        with pytest.raises(ValueError) as err:
            quadraticform(H, modes)
        messages.append(str(err.value))
    monkeypatch.setattr(quadratic, "_single_terms", lambda expr, stat: None)
    assert fast == [quadraticform(H, modes, **kw) for H, modes, kw in cases]
    for (H, modes), message in zip(errors, messages):
        with pytest.raises(ValueError) as err:
            quadraticform(H, modes)
        assert str(err.value) == message
    # n_1 = (b^dag + a^dag)(b + a)/2 and the hopping is b^dag b - a^dag a for
    # the bonding and antibonding combinations b, a
    assert fast[7] == (sp.Matrix([[eps / 2 - t, eps / 2], [eps / 2, eps / 2 + t]]), 0)


def test_bogoliubov_transformation(ns):
    c, f, a, b = ns["c"], ns["f"], ns["a"], ns["b"]
    eps = ns["eps"]
    D = sp.Symbol("Delta", positive=True)
    # BCS: E = sqrt(eps^2 + Delta^2), Egs = eps - E
    Hbcs = eps * number(c(1)) + D * (c(CR, 1, UP) * c(CR, 1, DO) + c(AN, 1, DO) * c(AN, 1, UP))
    E = sp.sqrt(eps**2 + D**2)
    en, T, egs = bogoliubov(Hbcs, [c(1)])
    assert en == [E, E] and sp.simplify(egs - (eps - E)) == 0
    M, E0 = quadraticform(Hbcs, [c(1)])
    vals = {eps: Rational(3, 10), D: Rational(2, 5)}                  # E = 1/2
    Tn, Mn = T.subs(vals), M.subs(vals)
    assert (Tn.H * Mn * Tn).applyfunc(sp.simplify) == sp.diag(1, 1, -1, -1) / 2
    assert (Tn.H * Tn).applyfunc(sp.simplify) == sp.eye(4)
    # the transformed Hamiltonian is diagonal in the quasiparticles
    rules = bogoliubovrules(T, [c(1)], f)
    Hqp = replaceops(Hbcs, rules).simplify()
    assert Hqp.equals(E * (number(f(1)) + number(f(2))) + eps - E)
    # numerical matrices: random Hermitian BdG problem
    rng = np.random.default_rng(3)
    n = 4
    h = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    h = h + h.conj().T
    dl = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    dl = dl - dl.T
    Mn = np.block([[h, dl], [dl.conj().T, -h.T]])
    en, T = bogoliubov(Mn, "fermion")
    assert np.all(en > 0) and np.all(np.diff(en) >= 0)
    assert np.allclose(T.conj().T @ Mn @ T, np.diag(np.concatenate([en, -en])))
    assert np.allclose(T.conj().T @ T, np.eye(2 * n))
    assert np.allclose(T[:n, n:], T[n:, :n].conj()) and np.allclose(T[n:, n:], T[:n, :n].conj())
    # zero modes: an isolated level at zero energy
    en, T = bogoliubov(np.diag([0.0, 1.0, 0.0, -1.0]), "fermion")
    assert np.allclose(en, [0, 1]) and np.allclose(T.conj().T @ T, np.eye(4))
    # bosons: two-mode squeezing, E = sqrt(eps^2 - Delta^2)
    Hsq = eps * (a(CR) * a(AN) + b(CR) * b(AN)) + D * (a(CR) * b(CR) + a(AN) * b(AN))
    Eb = sp.sqrt(eps**2 - D**2)
    en, T, egs = bogoliubov(Hsq, [a, b])
    assert en == [Eb, Eb] and sp.simplify(egs - (Eb - eps)) == 0
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    A = A @ A.conj().T + 4 * np.eye(n)
    B = 0.3 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    B = B + B.T
    Mb = np.block([[A, B], [B.conj(), A.conj()]])
    en, T = bogoliubov(Mb, "boson")
    eta = np.diag([1.0] * n + [-1.0] * n)
    assert np.allclose(T.conj().T @ Mb @ T, np.diag(np.concatenate([en, en])))
    assert np.allclose(T.conj().T @ eta @ T, eta)                      # canonical transformation
    assert np.allclose(np.sort(np.linalg.eigvals(eta @ Mb).real)[n:], en)
    # numerical transformation of the operators: H = sum_m eps_m g_m^dag g_m + Egs
    Hf = (0.3 * number(f(1)) - 0.5 * number(f(2)) + (0.7 + 0.2j) * f(CR, 1) * f(AN, 2)
          + (0.7 - 0.2j) * f(CR, 2) * f(AN, 1) + 0.4j * f(CR, 1) * f(CR, 2) - 0.4j * f(AN, 2) * f(AN, 1))
    Hbos = (a(CR) * a(AN) + 1.2 * b(CR) * b(AN) + (0.3 + 0.1j) * a(CR) * b(CR) + (0.3 - 0.1j) * a(AN) * b(AN)
            + 0.2 * (a(CR) * b(AN) + b(CR) * a(AN)))
    g, h = snegspinlessfermionoperators("g"), snegbosonoperators("h")
    for H, modes, qp in ((Hf, [f(1), f(2)], g), (Hbos, [a, b], h)):
        en, T, egs = bogoliubov(H, modes)
        diag = sum((qp(CR, m + 1) * qp(AN, m + 1) * float(e) for m, e in enumerate(en)), Expr(egs))
        diff = replaceops(H, bogoliubovrules(T, modes, qp)) - diag
        assert diff.map_coeffs(lambda v: 0 if abs(complex(v)) < 1e-12 else v).is_zero
        assert egs == pytest.approx(gaussianaverage(H, H, modes, 0))
    assert bogoliubov(Hf, [f(1), f(2)])[2] == pytest.approx(
        np.linalg.eigvalsh(fockmatrix(Hf, [f(1), f(2)])).min())           # exact ground-state energy
    with pytest.raises(ValueError):
        bogoliubov(np.diag([1.0, 1.0, -1.0, 2.0]), "fermion")           # no particle-hole symmetry
    with pytest.raises(ValueError):
        bogoliubov(np.array([[1.0, 2.0], [2.0, 1.0]]), "boson")          # unstable
    with pytest.raises(ValueError):
        bogoliubov(np.eye(3), "fermion")


def test_gaussian_averages(ns):
    c, f, a = ns["c"], ns["f"], ns["a"]
    # free fermions: Fermi function; Wick's theorem for the double occupancy
    e, T = 0.7, 0.4
    H = e * number(c(1))
    nf = 1 / (np.exp(e / T) + 1)
    assert gaussianaverage(number(c(1), UP), H, [c(1)], T) == pytest.approx(nf)
    assert gaussianaverage(hubbard(c(1)), H, [c(1)], T) == pytest.approx(nf**2)
    assert gaussianaverage(number(c(1)), H, [c(1)], 0) == pytest.approx(0)
    assert gaussianaverage(number(c(1)), -H, [c(1)], 0) == pytest.approx(2)
    assert gaussianaverage(number(c(1)), 0 * H + number(c(1)) * 0.0, [c(1)], 0) == pytest.approx(1)  # zero modes
    # bosons: Bose function and <n^2> = 2 n^2 + n
    Hb = e * a(CR) * a(AN)
    nb = 1 / (np.exp(e / T) - 1)
    assert gaussianaverage(a(CR) * a(AN), Hb, [a], T) == pytest.approx(nb)
    assert gaussianaverage((a(CR) * a(AN))**2, Hb, [a], T) == pytest.approx(2 * nb**2 + nb)
    # agreement with exact diagonalisation for a quadratic Hamiltonian with pairing
    Hq = (0.3 * number(f(1)) - 0.5 * number(f(2)) + 0.2 * number(f(3))
          + 0.7 * (f(CR, 1) * f(AN, 2) + f(CR, 2) * f(AN, 1)) + (0.4 + 0.2j) * f(CR, 2) * f(AN, 3)
          + (0.4 - 0.2j) * f(CR, 3) * f(AN, 2) + 0.35 * (f(CR, 1) * f(CR, 3) + f(AN, 3) * f(AN, 1)))
    orbs = [f(1), f(2), f(3)]
    obs = [number(f(1)), f(CR, 1) * f(AN, 2), f(AN, 3) * f(AN, 1), number(f(1)) * number(f(2)),
           number(f(1)) * number(f(2)) * number(f(3)), f(CR, 1) * f(CR, 2) * f(AN, 3) * f(AN, 2)]
    for temp in (0, 0.3):
        for o, g in zip(obs, gaussianaverage(obs, Hq, orbs, temp)):
            assert complex(g) == pytest.approx(complex(thermalaverage(o, Hq, orbs, temp)), abs=1e-9)
    # symbolic coefficients of the observable
    x = sp.Symbol("x")
    assert gaussianaverage(x * number(c(1), UP) + 1, H, [c(1)], T).subs(x, 2) == pytest.approx(2 * nf + 1)
    with pytest.raises(ValueError):
        gaussianaverage(number(c(2)), H, [c(1)], T)


def test_mean_field_decoupling(ns):
    c, d, f, a = ns["c"], ns["d"], ns["f"], ns["a"]
    U = ns["U"]
    nu, nd = avg(number(d(), UP)), avg(number(d(), DO))
    # Hartree decoupling of the Hubbard interaction
    assert meanfield(U * hubbard(d()), "Hartree") == (
        U * (nd * number(d(), UP) + nu * number(d(), DO)) - U * nu * nd).expand()
    assert meanfield(number(d()) + 3) == number(d()) + 3                 # quadratic terms are kept
    # In a Gaussian state the average of the decoupled operator equals the
    # Wick average of the original one, for every channel that is included.
    Hq = (0.3 * number(f(1)) - 0.5 * number(f(2)) + 0.2 * number(f(3))
          + 0.7 * (f(CR, 1) * f(AN, 2) + f(CR, 2) * f(AN, 1)) + 0.4 * (f(CR, 2) * f(AN, 3) + f(CR, 3) * f(AN, 2))
          + 0.35 * (f(CR, 1) * f(CR, 3) + f(AN, 3) * f(AN, 1)))
    orbs = [f(1), f(2), f(3)]

    def ga(o):
        return gaussianaverage(o, Hq, orbs, 0.3)

    for V in (number(f(1)) * number(f(2)), number(f(1)) * number(f(2)) * number(f(3)),
              f(CR, 1) * f(CR, 2) * f(AN, 3) * f(AN, 1)):
        assert ga(replaceavg(meanfield(V), ga)) == pytest.approx(ga(V), abs=1e-12)
    # the channels are complementary: Hartree + Fock = Normal, Normal + Pairing = All
    V = number(f(1)) * number(f(2))
    parts = {ch: replaceavg(meanfield(V, ch), ga) for ch in ("Hartree", "Fock", "Pairing", "Normal", "All")}
    assert (parts["Hartree"] + parts["Fock"] - parts["Normal"]).map_coeffs(
        lambda v: 0 if abs(v) < 1e-12 else v).is_zero
    assert (parts["Normal"] + parts["Pairing"] - parts["All"]).map_coeffs(
        lambda v: 0 if abs(v) < 1e-12 else v).is_zero
    assert meanfield(V, ["Hartree", "Fock"]) == meanfield(V, "Normal")
    assert meanfield(V, lambda o1, o2: o1.t != o2.t) == meanfield(V, "Normal")
    # bosons: <n^2> decoupling of a^dag a^dag a a
    Hb = 0.7 * a(CR) * a(AN) + 0.1 * (a(CR) * a(CR) + a(AN) * a(AN))
    Vb = a(CR) * a(CR) * a(AN) * a(AN)
    gb = lambda o: gaussianaverage(o, Hb, [a], 0.5)                       # noqa: E731
    assert gb(replaceavg(meanfield(Vb), gb)) == pytest.approx(gb(Vb))
    with pytest.raises(ValueError):
        meanfield(V, "Cooper")
    with pytest.warns(UserWarning):
        assert meanfield(f(CR, 1) * f(CR, 2) * f(AN, 1)) == f(CR, 1) * f(CR, 2) * f(AN, 1)


def test_self_consistent_mean_field(ns):
    c, d = ns["c"], ns["d"]
    # Hubbard atom, Hartree approximation: n = f(eps + U n)
    eps, U, T = -0.3, 1.0, 0.5
    Hmf = meanfield(eps * number(d()) + U * hubbard(d()), "Hartree")
    r = meanfieldsolve(Hmf, [d()], temperature=T)
    n = r["Averages"][avg(number(d(), UP))]
    assert r["Converged"] and n == pytest.approx(1 / (np.exp((eps + U * n) / T) + 1), abs=1e-9)
    assert r["Averages"][avg(number(d(), DO))] == pytest.approx(n)
    assert r["Energy"] == pytest.approx(2 * eps * n + U * n**2)
    assert r["QuasiparticleEnergies"] == pytest.approx([abs(eps + U * n)] * 2)
    assert r["ChemicalPotential"] is None
    # Attractive Hubbard atom at half filling, Hartree and pairing channels.
    # With xi = U/2 - U n and Delta = U <c_dn c_up>, the self-consistency
    # conditions give E = sqrt(xi^2 + Delta^2) = U/2 for any direction of
    # the isospin: (n - 1/2)^2 + |<c_dn c_up>|^2 = 1/4.
    Ua = 2.0
    Hmf = meanfield(-Ua * hubbard(d()) + Ua / 2 * number(d()), ["Hartree", "Pairing"])
    pair, nup, ndo = avg(d(AN, DO) * d(AN, UP)), avg(number(d(), UP)), avg(number(d(), DO))
    for init in ({pair: 0.2}, {pair: 0.2, nup: 0.5, ndo: 0.5}, {pair: 0.1j, nup: 0.8, ndo: 0.8}):
        r = meanfieldsolve(Hmf, [d()], init)
        p, n = r["Averages"][pair], r["Averages"][nup]
        assert r["Converged"] and r["Averages"][ndo] == pytest.approx(n)
        assert (n - 0.5)**2 + abs(p)**2 == pytest.approx(0.25)
        assert r["QuasiparticleEnergies"] == pytest.approx([Ua / 2] * 2)
        # Wick: <n_up n_dn> = n^2 + |p|^2, so that <H> = 0 on the whole family
        assert r["Energy"] == pytest.approx(-Ua * (n**2 + abs(p)**2) + Ua * n, abs=1e-8)
        assert r["Averages"][avg(d(CR, DO) * d(CR, UP))] == pytest.approx(-np.conj(p))
    r = meanfieldsolve(Hmf, [d()], {pair: 0.2, nup: 0.5, ndo: 0.5})
    assert abs(r["Averages"][pair]) == pytest.approx(0.5)               # pure pairing solution
    # without a symmetry-breaking initial value the normal solution is found
    r0 = meanfieldsolve(Hmf, [d()])
    assert abs(r0["Averages"][pair]) < 1e-12
    # fixed particle number: half-filled dimer, restricted Hartree solution
    H = -hop(c(1), c(2)) + 2 * (hubbard(c(1)) + hubbard(c(2)))
    r = meanfieldsolve(meanfield(H, "Hartree"), [c(1), c(2)], particlenumber=2)
    assert r["Converged"] and r["Energy"] == pytest.approx(-2 + 2 * 2 * 0.25)   # 2 (-t) + U/4 per site
    assert r["ChemicalPotential"] == pytest.approx(1.0)                         # U/2
    r = meanfieldsolve(meanfield(H, "Hartree"), [c(1), c(2)], particlenumber=2, temperature=0.4)
    assert sum(v for k, v in r["Averages"].items()) == pytest.approx(2.0)
    assert r["ChemicalPotential"] == pytest.approx(1.0, abs=1e-8)
    with pytest.raises(ValueError):
        meanfieldsolve(meanfield(ns["U"] * hubbard(d()), "Hartree"), [d()])     # symbolic parameter
    with pytest.raises(ValueError):
        meanfieldsolve(Hmf, [d()], particlenumber=5)


# --- spin operators ----------------------------------------------------------

def _spin_matrix(expr, site):
    return spinclustermatrices(expr, [site], blocks=False)


def test_spin_algebra_for_declared_sizes():
    eps = {(0, 1, 2): 1, (1, 2, 0): 1, (2, 0, 1): 1, (1, 0, 2): -1, (2, 1, 0): -1, (0, 2, 1): -1}
    xyz = (SPININDEXx, SPININDEXy, SPININDEXz)
    for s in (Rational(1, 2), 1, Rational(3, 2), 2):
        Ss = spinoperator(f"S{2 * s}", size=s)
        comp = [Ss(1, a) for a in xyz]
        for (a, b, c), sign in eps.items():
            assert spincomponents(komutator(comp[a], comp[b]) - sign * I * comp[c]) == 0
        assert spinspin(Ss(1), Ss(1)) == s * (s + 1)                         # Casimir operator
        assert pow(Ss(1, SPININDEXp), int(2 * s + 1)) == 0                   # highest weight
        assert pow(Ss(1, SPININDEXp), int(2 * s)) != 0
        assert komutator(Ss(1, SPININDEXz), Ss(1, SPININDEXp)) == Ss(1, SPININDEXp)
        assert komutator(Ss(1, SPININDEXp), Ss(1, SPININDEXm)) == 2 * Ss(1, SPININDEXz)
        assert komutator(Ss(1, SPININDEXx), Ss(2, SPININDEXy)) == 0          # different sites
        assert conj(Ss(1, SPININDEXp)) == Ss(1, SPININDEXm)
        # the reduction of a product agrees with the product of the matrices
        rnd = random.Random(int(4 * s))
        for _ in range(6):
            ops = [Ss(1, SpinIndex(rnd.randint(1, 5))) for _ in range(4)]
            prod = ops[0] * ops[1] * ops[2] * ops[3]
            mats = [_spin_matrix(o, Ss(1)) for o in ops]
            assert _spin_matrix(prod, Ss(1)) == mats[0] * mats[1] * mats[2] * mats[3]
    # spin 1/2: Pauli algebra
    S2 = spinoperator("Sh", size=Rational(1, 2))
    assert S2(1, SPININDEXx) * S2(1, SPININDEXy) == I * S2(1, SPININDEXz) / 2
    assert S2(1, SPININDEXz) * S2(1, SPININDEXz) == Rational(1, 4)


def test_spin_algebra_for_symbolic_and_unspecified_size(ns):
    G, M, ss = ns["G"], ns["M"], ns["ss"]
    p, m, z = SPININDEXp, SPININDEXm, SPININDEXz
    assert M(1, p) * M(1, m) - M(1, m) * M(1, p) == 2 * M(1, z)
    assert (spinspin(M(1), M(1)) - ss * (ss + 1)).simplify() == 0
    # without a size only the Lie algebra is used
    assert komutator(G(1, z), G(1, p)) == G(1, p)
    a, b, c = G(1, SPININDEXx), G(1, SPININDEXy), G(1, z)
    jacobi = (komutator(a, komutator(b, c)) + komutator(b, komutator(c, a))
              + komutator(c, komutator(a, b)))
    assert jacobi == 0
    # total spin is conserved by the Heisenberg exchange
    H = spinspin(G(1), G(2)) + spinspin(G(2), G(3))
    for comp in (SPININDEXx, SPININDEXy, z):
        assert spincomponents(komutator(H, G(1, comp) + G(2, comp) + G(3, comp))) == 0


def test_heisenberg_ring_and_stevens_operators(ns):
    S, T = ns["S"], ns["T"]
    H = sum(spinspin(S(i), S(i % 4 + 1)) for i in range(1, 5))
    blocks = dict(spinclustermatrices(H, [S(i) for i in range(1, 5)]))
    assert blocks[(0,)].shape == (6, 6)
    assert min(blocks[(0,)].eigenvals()) == -2                               # singlet ground state
    assert min(blocks[(1,)].eigenvals()) == -1 and blocks[(2,)] == sp.Matrix([[1]])
    # O_2^0 = 3 Sz^2 - s(s+1), O_2^2 = Sx^2 - Sy^2 = (S+^2 + S-^2)/2
    z, p, m = SPININDEXz, SPININDEXp, SPININDEXm
    assert stevens(2, 0, T(1)) == 3 * T(1, z) * T(1, z) - 2
    assert stevens(2, 2, T(1)) == (T(1, p) * T(1, p) + T(1, m) * T(1, m)) / 2
    assert stevens(4, 0, T(1)) == 0                                          # k > 2s
    # spherical tensors: [Sz, T_k^q] = q T_k^q
    F = ns["F"]
    for k, q in ((1, 1), (2, -1), (3, 2)):
        assert komutator(F(1, z), spintensor(k, q, F(1))) == q * spintensor(k, q, F(1))


def test_spin_representations(ns):
    S, G, f, a, b = ns["S"], ns["G"], ns["f"], ns["a"], ns["b"]
    x, y, z, p, m = SPININDEXx, SPININDEXy, SPININDEXz, SPININDEXp, SPININDEXm

    def su2(rep, sites=(1, 2)):
        i, j = sites
        assert komutator(rep(S(i, p)), rep(S(i, m))) == 2 * rep(S(i, z))
        assert komutator(rep(S(i, z)), rep(S(i, p))) == rep(S(i, p))
        assert komutator(rep(S(i, p)), rep(S(j, m))) == 0
        assert komutator(rep(S(i, z)), rep(S(j, p))) == 0
    # Jordan-Wigner: the algebra holds on different sites thanks to the strings
    sites = [(1,), (2,), (3,)]
    su2(lambda e: jordanwigner(e, S, f, sites), (1, 3))
    xx = jordanwigner(S(1, p) * S(2, m) + S(2, p) * S(1, m), S, f, sites)
    assert xx == f(CR, 1) * f(AN, 2) + f(CR, 2) * f(AN, 1)
    # Schwinger bosons and Abrikosov pseudofermions represent every G
    su2(lambda e: schwingerbosons(e, S, (a, b)))
    c = ns["c"]
    su2(lambda e: abrikosov(e, S, c))
    assert abrikosov(S(1, z), S, c) == (number(c(1), UP) - number(c(1), DO)) / 2
    # Holstein-Primakoff to quadratic order: Sz = s - b^+ b
    Mm, ss = ns["M"], ns["ss"]
    assert holsteinprimakoff(Mm(1, z), Mm, b, 2) == ss - b(CR, 1) * b(AN, 1)
    hp = holsteinprimakoff(Mm(1, p), Mm, b, 1)
    assert (hp - sp.sqrt(2 * ss) * b(AN, 1)).simplify() == 0
    # rotation by pi about z: Sx -> -Sx, Sy -> -Sy
    r = sp.diag(-1, -1, 1)
    assert rotatespin(G(1, x) * G(2, z), G, r) == -G(1, x) * G(2, z)
    assert spincomponents(rotatespin(spinspin(G(1), G(2)), G, sp.rot_axis3(sp.pi / 3))
                          - spinspin(G(1), G(2))).simplify() == 0


def test_symbolic_spin_components(ns):
    G, S, M, k, q = ns["G"], ns["S"], ns["M"], ns["k"], ns["q"]
    a, b, c = ns["spa"], ns["spb"], ns["spc"]
    xyz = {1: SPININDEXx, 2: SPININDEXy, 3: SPININDEXz}
    # Levi-Civita symbol
    for i, j, l in itertools.product((1, 2, 3), repeat=3):
        assert levicivita(i, j, l) == sp.LeviCivita(i, j, l)
    assert levicivita(1, 2, 4) == 0 and levicivita(0, 1, 2) == 0
    assert levicivita(a, b, a) == 0 and levicivita(a, 3, 3) == 0
    assert levicivita(b, a, c) == -levicivita(a, b, c) == levicivita(a, c, b)
    assert levicivita(b, c, a) == levicivita(a, b, c) and levicivita(a, 4, b) == 0
    assert levicivita(a, b, 3) == levicivita(3, a, b)
    assert sp.conjugate(levicivita(a, b, 3)) == levicivita(a, b, 3)
    assert levicivita(a, b, c).subs({a: 2, b: 3, c: 1}) == 1

    # operators with symbolic components
    assert conj(G(1, a)) == G(1, a) and G(1, a).subs(a, 3) == G(1, SPININDEXz)
    assert G(2, b) * G(1, a) == G(1, a) * G(2, b)                            # different sites commute
    assert G(1, b) * G(1, a) != G(1, a) * G(1, b)                            # kept in the given order
    assert (G(1, b) * G(1, a)).subs({a: 1, b: 3}) == G(1, SPININDEXz) * G(1, SPININDEXx)
    # sums over a component that does not occur in the summand
    assert sum(1, a) == 3 and sum(k, a, b) == 9 * k and sum(G(1, SPININDEXz), a) == 3 * G(1, SPININDEXz)

    # [S^a, S^b] = i sum_c eps_abc S^c
    cm = komutator(G(1, a), G(1, b))
    (s, coeff), = cm.terms.items()
    new, = s[0].idx
    assert isinstance(new, SpinComponentIndex) and new not in (a, b)
    assert cm == sum(I * levicivita(a, b, new) * G(1, new), new)
    assert komutator(G(1, b), G(1, a)) == -cm
    assert komutator(G(1, a), G(2, b)) == 0 and komutator(G(1, a), S(1, b)) == 0
    assert komutator(G(k, a), G(q, b)).subs(q, k) == komutator(G(k, a), G(k, b))
    assert komutator(G(k, a), G(q, b)).subs({k: 1, q: 2}) == 0
    for i, j in itertools.product((1, 2, 3), repeat=2):
        assert spincomponents(cm.subs({a: i, b: j}), "XYZ") == komutator(G(1, xyz[i]), G(1, xyz[j]))
    for i, pm in itertools.product((1, 2, 3), (SPININDEXz, SPININDEXp, SPININDEXm)):
        for fam in (G, S, M):
            assert spincomponents(komutator(fam(1, a), fam(1, pm)).subs(a, i)) == \
                spincomponents(komutator(fam(1, xyz[i]), fam(1, pm)))
            assert spincomponents(komutator(fam(1, pm), fam(1, a)).subs(a, i)) == \
                spincomponents(komutator(fam(1, pm), fam(1, xyz[i])))

    # Heisenberg exchange and its equations of motion
    H = sum(G(1, a) * G(2, a), a)
    assert spincomponents(H) == spincomponents(spinspin(G(1), G(2)))
    eom = komutator(H, G(1, b))
    assert not eom.is_zero
    for i in (1, 2, 3):
        assert spincomponents(eom.subs(b, i)) == spincomponents(komutator(spinspin(G(1), G(2)), G(1, xyz[i])))
    assert komutator(H, G(1, b) + G(2, b)) == 0                              # total spin is conserved
    assert komutator(sum(G(1, a) * G(1, a), a), G(1, b)) == 0                # Casimir operator
    assert spincomponents(sum(S(1, a) * S(1, a), a)) == Rational(3, 4)
    # Jacobi identity
    jac = (komutator(komutator(G(1, a), G(1, b)), G(1, c)) + komutator(komutator(G(1, b), G(1, c)), G(1, a))
           + komutator(komutator(G(1, c), G(1, a)), G(1, b)))
    for i, j, l in itertools.product((1, 2, 3), repeat=3):
        assert spincomponents(jac.subs({a: i, b: j, c: l})) == 0
    # z component of the Dzyaloshinskii-Moriya vector S_1 x S_2
    dm = sum(levicivita(a, b, 3) * G(1, a) * G(2, b), a, b)
    assert spincomponents(dm, "XYZ") == \
        G(1, SPININDEXx) * G(2, SPININDEXy) - G(1, SPININDEXy) * G(2, SPININDEXx)
    # sums of scalars: eps_abc eps_abc = 6
    assert spincomponents(sum(levicivita(a, b, c) ** 2, a, b, c) * G(1, SPININDEXz)) == 6 * G(1, SPININDEXz)
    # free symbolic components are kept
    assert spincomponents(G(1, a) * G(2, SPININDEXp), "XYZ") == \
        G(1, a) * G(2, SPININDEXx) + I * G(1, a) * G(2, SPININDEXy)
    # representations need explicit components
    f, bb, cc = ns["f"], ns["b"], ns["c"]
    for fn in (lambda x: jordanwigner(x, S, f, [1, 2]), lambda x: holsteinprimakoff(x, S, bb, 2),
               lambda x: schwingerbosons(x, S, (ns["a"], bb)), lambda x: abrikosov(x, S, cc),
               lambda x: rotatespin(x, S, sp.eye(3)), lambda x: spinclustermatrices(x, [S(1), S(2)])):
        with pytest.raises(ValueError):
            fn(S(1, a) * S(2, SPININDEXz))
    assert abrikosov(spincomponents(sum(S(1, a) * S(2, a), a)), S, cc) == abrikosov(spinspin(S(1), S(2)), S, cc)


# --- Majorana fermions and X-operators --------------------------------------------

def test_majorana_algebra(ns):
    g, c = ns["mj"], ns["c"]
    assert antikomutator(g(1), g(2)) == 0 and antikomutator(g(1), g(1)) == 1
    assert g(1) * g(1) == Rational(1, 2) and conj(g(1)) == g(1)
    assert antikomutator(g(1), c(CR, 1, UP)) == 0
    d = (g(1) + I * g(2)) / sqrt(2)                      # a complex fermion
    assert antikomutator(d, conj(d)) == 1 and d * d == 0
    par = 2 * I * g(1) * g(2)                            # 2 d^+ d - 1
    assert par * par == 1 and conj(par) == par and par == 2 * conj(d) * d - 1


def test_xoperator_algebra(ns):
    X, Y, c = ns["X"], ns["Y"], ns["c"]
    st = ("0", "UP", "DO", "2")
    for a, b, e, f in itertools.product(st, repeat=4):
        expect = X(1, a, f) if b == e else 0
        assert X(1, a, b) * X(1, e, f) == expect
    assert conj(X(1, "0", "UP")) == X(1, "UP", "0")
    # fermionic X-operators on different sites anticommute, bosonic ones commute
    assert antikomutator(X(1, "0", "UP"), X(2, "UP", "0")) == 0
    assert komutator(X(1, "UP", "DO"), X(2, "0", "UP")) == 0
    assert komutator(Y(1, 1, 2), Y(2, 2, 3)) == 0
    # representation by fermions and back
    for a, b in itertools.product(st, repeat=2):
        assert xtofermions(X(1, a, b), X, c) == xoperator(c(1), a, b)
        if (a, b) != ("0", "0"):
            assert fermionstox(xoperator(c(1), a, b), c, X) == X(1, a, b)
    # X^00 appears as 1 - X^UPUP - X^DODO - X^22 (the completeness relation is not applied)
    assert fermionstox(xoperator(c(1), "0", "0"), c, X) == 1 - sum(X(1, a, a) for a in st[1:])
    H = ns["t"] * hop(c(1), c(2)) + ns["U"] * (hubbard(c(1)) + hubbard(c(2)))
    assert xtofermions(fermionstox(H, c, X), X, c) == H
    assert fermionstox(hubbard(c(1)), c, X) == X(1, "2", "2")
    assert sum(xoperator(c(1), a, a) for a in st) == 1                       # completeness


# --- bras and kets --------------------------------------------------------------------

def test_bras_and_kets(ns):
    k, q, c = ns["k"], ns["q"], ns["c"]
    assert bra(1) * ket(1) == 1 and bra(1) * ket(2) == 0
    assert bra(k) * ket(q) == KroneckerDelta(k, q)
    assert conj(ns["z"] * ket(1) * bra(2)) == sp.conjugate(ns["z"]) * ket(2) * bra(1)
    assert ket(1, None) * ket(None, 2) == ket(1, 2)                          # tensor product
    assert (ket(1) * bra(2)) * (ket(2) * bra(3)) == ket(1) * bra(3)
    # operators commute with kets and are written to their left
    assert ket(1) * c(CR, 1, UP) == c(CR, 1, UP) * ket(1)
    for s in (Rational(1, 2), 1, Rational(3, 2)):
        sx, sy, sz, splus, sminus = spinketbraOPS(s)
        assert komutator(sx, sy) == I * sz and komutator(splus, sminus) == 2 * sz
        assert sx * sx + sy * sy + sz * sz == s * (s + 1) * spinketbraI(s)
    # two spins 1/2: S1.S2 = -3/4 in the singlet and 1/4 in the triplet
    ss12 = spinketbraspinspin([Rational(1, 2), Rational(1, 2)])
    h = Rational(1, 2)
    singlet = (ket(h, -h) - ket(-h, h)) / sqrt(2)
    assert ss12 * singlet == -Rational(3, 4) * singlet
    assert ss12 * ket(h, h) == ket(h, h) / 4


def test_kondo_and_holstein_models_with_kets(ns):
    S, c, J = ns["S"], ns["c"], ns["J"]
    z, p, m = SPININDEXz, SPININDEXp, SPININDEXm
    HK = J * (S(z) * spinz(c()) + (S(p) * spinminus(c()) + S(m) * spinplus(c())) / 2)
    bz = QSZaddspinket(qszbasis([c()]), [Rational(1, 2)])
    mats = dict(makematricesbzop(replaceops(HK, spinketbrarules([S()])), bz))
    assert mats[(0, 0)].eigenvals() == {-3 * J / 4: 1, J / 4: 1}             # singlet and triplet
    assert mats[(0, 1)] == sp.Matrix([[J / 4]]) and mats[(-1, Rational(1, 2))] == sp.Matrix([[0]])
    # oscillator: [a, a^+] = 1 below the cutoff
    n = 3
    cm = komutator(phononminus(n), phononplus(n))
    assert cm == phononid(n) - (n + 1) * ket(n) * bra(n)
    assert phononplus(n) * phononminus(n) == phononnumber(n)
    # Holstein model at zero hopping: displaced oscillator, E = w n - g^2/w for one electron
    w, g = sp.symbols("omega g", positive=True)
    H = w * phononnumber(1) + g * (number(c()) - 1) * phononx(1)
    bz = transformtoPH(qszbasis([c()]), [1])
    mats = dict(makematricesbzop(H, bz))
    assert mats[(0, Rational(1, 2))] == sp.diag(0, w)                        # n = 1: no coupling
    assert sorted(mats[(1, 0)].eigenvals(), key=lambda e: e.subs({w: 1, g: 1})) == \
        [w / 2 - sqrt(4 * g**2 + w**2) / 2, w / 2 + sqrt(4 * g**2 + w**2) / 2]


def test_occupation_vectors_with_kets(ns):
    S, c, J, z, k, q = ns["S"], ns["c"], ns["J"], ns["z"], ns["k"], ns["q"]
    h = Rational(1, 2)
    makebasis([c()])
    v = vc(1, 0, ket(h))
    assert v.has_kets and not vc(1, 0).has_kets and repr(v) == "vc(1, 0, ket(1/2))"
    assert ket(h) * vc(1, 0) == v and ap(ket(h), vc(1, 0)) == v
    assert bra(h) * v == vc(1, 0) and bra(-h) * v == 0
    assert ket(None, 2) * vc(1, 1, ket(1, None)) == vc(1, 1, ket(1, 2))      # tensor product of kets
    assert vc2ops(v) == c(CR, UP) * ket(h) and ops2vc(vc2ops(v)) == v
    assert ops2vc(c(CR, DO) * c(CR, UP) * ket(-h)) == -vc(1, 1, ket(-h))
    # fermion operators act on the occupations, bras and kets on the ket
    assert ap(c(CR, DO) * spinketbraM(h), v + z * vc(0, 0, ket(h))) == \
        -vc(1, 1, ket(-h)) + z * vc(0, 1, ket(-h))
    assert spindownvc(v) == vc(0, 1, ket(h))
    # scalar products
    w = vc(0, 1, ket(-h))
    assert scalarproductvc(v, v) == 1 and scalarproductvc(v, w) == 0
    assert scalarproductvc(v, vc(1, 0, ket(-h))) == 0
    assert scalarproductvc(z * v, 2 * v + w) == 2 * sp.conjugate(z)
    assert scalarproductvc(vc(1, 0, ket(k)), vc(1, 0, ket(q))) == KroneckerDelta(k, q)
    with pytest.raises(ValueError):
        bra(h) * vc(1, 0)
    with pytest.raises(ValueError):
        scalarproductvc(vc(1, 0), v)

    # Kondo exchange between the electron and a spin 1/2
    z_, p, m = SPININDEXz, SPININDEXp, SPININDEXm
    HK = replaceops(J * (S(z_) * spinz(c()) + (S(p) * spinminus(c()) + S(m) * spinplus(c())) / 2),
                    spinketbrarules([S()]))
    assert braketvc(vc(0, 1, ket(h)), HK, vc(1, 0, ket(-h))) == J / 2
    bz = QSZaddspinket(qszbasisvc([c()]), [h])
    assert sorted(len(l) for _, l in bz) == [1, 1, 1, 1, 1, 1, 2]
    mats = makematricesbzvc(HK, bz)
    assert dict(mats)[(0, 0)].eigenvals() == {-3 * J / 4: 1, J / 4: 1}       # singlet and triplet
    assert dict(mats)[(0, 1)] == sp.Matrix([[J / 4]])
    # the same matrices in operator form; conversion between the two forms
    assert mats == makematricesbzop(HK, bzvc2bzop(bz))
    assert bzvc2bzop(bz) == QSZaddspinket(qszbasis([c()]), [h])
    assert bzop2bzvc(bzvc2bzop(bz)) == bz
    vecs = [x for _, l in bz for x in l]
    dense = matrixrepresentationvc(HK.subs(J, 1), vecs)
    sparse = matrixrepresentationvcsparse(HK.subs(J, 1), vecs)
    assert np.allclose(sparse.toarray(), sp.matrix2numpy(dense, dtype=complex))
    # kets with symbolic entries: matrix elements with Kronecker deltas
    sym = matrixrepresentationvc(number(c()), [vc(1, 0, ket(k)), vc(1, 1, ket(q))])
    assert sym == sp.Matrix([[1, 0], [0, 2]])
    assert matrixrepresentationvc(ket(k) * bra(q), [vc(1, 0, ket(k)), vc(1, 0, ket(q))]) == \
        sp.Matrix([[KroneckerDelta(k, q), 1], [KroneckerDelta(k, q), KroneckerDelta(k, q)]])

    # Holstein model: electron and an oscillator with at most one phonon
    om, g = sp.symbols("omega g", positive=True)
    H = om * phononnumber(1) + g * (number(c()) - 1) * phononx(1)
    bz = transformtoPH(qszbasisvc([c()]), [1])
    assert makematricesbzvc(H, bz) == makematricesbzop(H, transformtoPH(qszbasis([c()]), [1]))
    assert dict(makematricesbzvc(H, bz))[(0, h)] == sp.diag(0, om)


# --- symbolic sums ----------------------------------------------------------------------

def test_symbolic_sums(ns):
    c, a, k, q, x, y, z = (ns[n] for n in "c a k q x y z".split())
    sg = snegfreeindexes("sigma")
    eps = sp.Function("epsilon", real=True)
    H = sum(eps(k) * c(CR, k, sg) * c(AN, k, sg), k, sg)
    N = sum(c(CR, k, sg) * c(AN, k, sg), k, sg)
    assert komutator(H, c(CR, q, UP)) == eps(q) * c(CR, q, UP)
    assert komutator(H, c(AN, q, DO)) == -eps(q) * c(AN, q, DO)
    assert komutator(H, N) == 0 and conj(H) == H
    assert komutator(N, c(CR, q, UP) * c(CR, k, DO)) == 2 * c(CR, q, UP) * c(CR, k, DO)
    # summation indices are renamed in products, and the names do not matter
    assert sumCollect(sum(x * c(CR, k, UP) * c(AN, k, UP), k)
                      - sum(x * c(CR, q, UP) * c(AN, q, UP), q)) == 0
    NN = N * N
    N2 = sum(c(CR, k, sg) * c(AN, k, sg), k, sg) * sum(c(CR, q, sg) * c(AN, q, sg), q, sg)
    assert sumCollect(NN - N2) == 0
    assert komutator(NN, H) == 0
    # Kronecker deltas are summed, constant factors are taken out of sums
    assert sum(KroneckerDelta(k, q) * c(CR, k, UP), k) == c(CR, q, UP)
    assert sum(KroneckerDelta(k, q) * k**2, k) == q**2
    assert sum(x * y * a(CR, k) * a(AN, k), k) == x * y * sum(a(CR, k) * a(AN, k), k)
    assert sum(z * c(CR, k, UP), k).subs(z, 2) == 2 * sum(c(CR, k, UP), k)
    with pytest.raises(ValueError):
        sum(sum(c(CR, k, UP), k), k)
    # Fermi sea
    cs = ns["cs"]
    assert vev(sum(eps(k) * cs(CR, k, UP) * cs(AN, k, UP), k)) == sum(eps(k) * sp.Heaviside(-k), k)
    # functions for explicit sets of modes reject sums
    for fn in (lambda: quadraticform(H, [c(1)]), lambda: meanfield(NN), lambda: avg(N),
               lambda: gaussianaverage(N, sp.eye(4), [c(1)], 0)):
        with pytest.raises(ValueError, match="symbolic sums"):
            fn()
    # the built-in sum is used for lists and generators
    assert sum([1, 2, 3]) == 6 and sum(i for i in range(4)) == 6
    assert sum([c(CR, 1, UP), c(CR, 2, UP)]) == c(CR, 1, UP) + c(CR, 2, UP)
    assert "\\sum_{k}" in snegtex(sum(c(CR, k, UP) * c(AN, k, UP), k))


def test_string_labels(ns):
    f, k = ns["f"], ns["k"]
    assert antikomutator(f(AN, 1, "A"), f(CR, 1, "B")) == 0
    assert antikomutator(f(AN, 1, "A"), f(CR, 1, "A")) == 1
    assert antikomutator(f(AN, 1, "A"), f(CR, 1, k)) == KroneckerDelta(Label("A"), k)
    assert antikomutator(f(AN, 1, "A"), f(CR, 1, k)).subs(k, Label("B")) == 0
    assert antikomutator(f(AN, 1, "A"), f(CR, 1, 2)) == 0
    assert sum(KroneckerDelta(k, Label("A")) * f(CR, 1, k), k) == f(CR, 1, "A")


# --- momentum space -----------------------------------------------------------------------

def test_fourier_transformation_and_bloch_hamiltonians(ns):
    c, ck, f, fk, d = ns["c"], ns["ck"], ns["f"], ns["fk"], ns["d"]
    t, U, x, Ns = ns["t"], ns["U"], ns["x"], ns["Ns"]
    R, kk, pp, qq, a1, a2 = (ns[n] for n in "R kk pp qq a1 a2".split())
    Hkin = -t * sum(hop(c(R), c(R + 1)), R)
    Hk = fourier(Hkin, c, ck, R, kk)
    disp = sum((-2 * t * sp.cos(kk)) * (ck(CR, kk, UP) * ck(AN, kk, UP)
                                        + ck(CR, kk, DO) * ck(AN, kk, DO)), kk)
    assert (Hk - disp).map_coeffs(lambda e: sp.simplify(e.rewrite(sp.cos))) == 0
    h = blochhamiltonian(Hk, [ck], kk)
    assert h.applyfunc(lambda e: sp.simplify(e.rewrite(sp.cos))) == -2 * t * sp.cos(kk) * sp.eye(2)
    assert sumSimplify(fourier(Hk, c, ck, R, kk, inverse=True) - Hkin) == 0
    # the canonical anticommutator is preserved
    acm = antikomutator(fourier(c(AN, R, UP), c, ck, R, kk), fourier(c(CR, 0, UP), c, ck, R, pp))
    assert sumSimplify(acm) == KroneckerDelta(R, 0)
    # the interaction conserves the crystal momentum
    HU = fourier(U * sum(hubbard(c(R)), R), c, ck, R, kk)
    assert len(HU.terms) == 1 and Ns in HU.free_symbols
    N = sum(ck(CR, kk, UP) * ck(AN, kk, UP) + ck(CR, kk, DO) * ck(AN, kk, DO), kk)
    assert sumSimplify(komutator(HU, N)) == 0
    # impurity: hybridisation with all momenta
    V = fourier(x * hop(d(), c(0)), c, ck, R, kk)
    assert V == sum(x / sp.sqrt(Ns) * (hop(d(), ck(kk))), kk)
    # momentum algebra
    assert sumSimplifyKD(komutator(ck(AN, pp, UP), sum(ck(CR, kk + qq, UP) * ck(AN, kk, UP), kk))) \
        == ck(AN, pp - qq, UP)
    rho = lambda q: sum(fk(CR, pp + q) * fk(AN, pp), pp)                    # noqa: E731
    assert sumSimplify(komutator(rho(qq), rho(-qq))) == 0
    assert sumSimplify(rho(qq) - sum(fk(CR, kk) * fk(AN, kk - qq), kk)) == 0
    assert sumShift(rho(qq), pp, pp - qq) == sum(fk(CR, pp) * fk(AN, pp - qq), pp)
    # graphene: Dirac point and the dispersion
    Hg = -t * sum(hop(f(R, "A"), f(R, "B")) + hop(f(R, "A"), f(R - a1, "B"))
                  + hop(f(R, "A"), f(R - a2, "B")), R)
    hg = blochhamiltonian(fourier(Hg, f, fk, R, kk), [fk("A"), fk("B")], kk)
    assert hg[0, 0] == 0 and hg[1, 1] == 0 and hg[1, 0] == sp.conjugate(hg[0, 1])
    vec = {a1: [1, 0], a2: [Rational(1, 2), sqrt(3) / 2]}
    dirac = blochphaseexp(hg, {kk: [4 * sp.pi / 3, 0], **vec})
    assert dirac.applyfunc(lambda e: sp.simplify(sp.expand_complex(e))) == sp.zeros(2)
    kx, ky = sp.symbols("k_x k_y", real=True)
    e2 = sp.expand_complex(sp.expand(blochphaseexp(hg[0, 1] * hg[1, 0], {kk: [kx, ky], **vec})))
    ref = t**2 * (3 + 2 * sp.cos(kx) + 2 * sp.cos(kx / 2 + sqrt(3) * ky / 2)
                  + 2 * sp.cos(kx / 2 - sqrt(3) * ky / 2))
    assert sp.simplify(e2 - ref) == 0
    with pytest.raises(ValueError):                                          # staggered potential
        blochhamiltonian(fourier(Hkin + sum(sp.cos(sp.pi * R) * number(c(R)), R), c, ck, R, kk),
                         [ck], kk)


def test_bdg_hamiltonian_in_momentum_space(ns):
    f, fk, a, bk, t, eps, x, Ns, R, kk = (ns[n] for n in "f fk a bk t eps x Ns R kk".split())
    # Kitaev chain: E(k)^2 = (2 t cos k + mu)^2 + 4 Delta^2 sin^2 k
    H = sum(-t * hop(f(R), f(R + 1)) - eps * number(f(R))
            + x * (f(CR, R) * f(CR, R + 1) + f(AN, R + 1) * f(AN, R)), R)
    h, E0 = bdghamiltonian(fourier(H, f, fk, R, kk), [fk], kk)
    h = h.applyfunc(lambda e: sp.simplify(e.rewrite(sp.cos)))
    xi = -2 * t * sp.cos(kk) - eps
    assert h == sp.Matrix([[xi, 2 * I * x * sp.sin(kk)], [-2 * I * x * sp.sin(kk), -xi]])
    assert E0 == -Ns * eps / 2
    # bosons with pairing: the normal block and the constant -1/2 Sum_k Tr
    Hb = sum(eps * a(CR, R) * a(AN, R) + x * (a(CR, R) * a(CR, R + 1) + a(AN, R + 1) * a(AN, R)), R)
    hb, E0b = bdghamiltonian(fourier(Hb, a, bk, R, kk), [bk], kk)
    hb = hb.applyfunc(lambda e: sp.simplify(e.rewrite(sp.cos)))
    assert hb == sp.Matrix([[eps, 2 * x * sp.cos(kk)], [2 * x * sp.cos(kk), eps]])
    assert E0b == -Ns * eps / 2


def test_bloch_bdg_matrices(ns):
    c, a, b, ck, bk, fk = ns["c"], ns["a"], ns["b"], ns["ck"], ns["bk"], ns["fk"]
    eps, x, y, kk, R, epsf = ns["eps"], ns["x"], ns["y"], ns["kk"], ns["R"], ns["epsf"]
    vals = {epsf(kk): Rational(2, 5), x: Rational(3, 10)}
    flt = lambda l, v={}: np.array([complex(sp.sympify(z).subs(v).evalf()) for z in l])  # noqa: E731
    # BCS model: pairs (k up, -k down)
    HB = sum(epsf(kk) * number(ck(kk)) - x * (ck(CR, kk, UP) * ck(CR, -kk, DO) + ck(AN, -kk, DO) * ck(AN, kk, UP)), kk)
    hk, E0 = bdghamiltonian(HB, [ck], kk)
    assert sumSimplify(E0 - sum(epsf(kk), kk)) == 0
    hk = hk.subs(epsf(-kk), epsf(kk))
    E = sp.sqrt(x**2 + epsf(kk)**2)
    en, T = bogoliubov(hk, "fermion", momentum=True)
    assert en == [E, E, -E, -E]
    assert (T.T * hk * T - sp.diag(*en)).subs(vals).applyfunc(sp.simplify).is_zero_matrix   # T is real
    assert (T.T * T - sp.eye(4)).subs(vals).applyfunc(sp.simplify).is_zero_matrix
    obs = [ck(AN, -kk, DO) * ck(AN, kk, UP), number(ck(kk), UP), number(ck(-kk), DO),
           number(ck(kk), UP) * number(ck(-kk), DO), ck(CR, kk, UP) * ck(AN, kk, DO)]
    # ground state: Delta/(2E), v^2 = (1 - xi/E)/2, <n n> = v^2
    g0 = [sp.simplify(sp.sympify(v).subs(vals)) for v in gaussianaverage(obs, hk, [ck], 0, momentum=kk)]
    assert g0 == [Rational(3, 10), Rational(1, 10), Rational(1, 10), Rational(1, 10), 0]
    assert np.allclose(flt(gaussianaverage(obs, hk.subs(vals), [ck], 0, momentum=kk)), [0.3, 0.1, 0.1, 0.1, 0])
    # T > 0: the anomalous average is Delta tanh(E/2T)/(2E)
    F = gaussianaverage(obs[0], hk, [ck], y, momentum=kk)
    assert abs(flt([F - x * sp.tanh(E / (2 * y)) / (2 * E)], {**vals, y: Rational(1, 5)})[0]) < 1e-14
    sym = flt(gaussianaverage(obs, hk, [ck], y, momentum=kk), {**vals, y: Rational(1, 5)})
    num = flt(gaussianaverage(obs, hk.subs(vals), [ck], Rational(1, 5), momentum=kk))
    assert np.allclose(sym, num)
    # the same averages from the pair of modes (k up, -k down) as explicit modes
    Hpair = Rational(2, 5) * number(c(1)) - Rational(3, 10) * (c(CR, 1, UP) * c(CR, 1, DO) + c(AN, 1, DO) * c(AN, 1, UP))
    pair = flt(gaussianaverage([c(AN, 1, DO) * c(AN, 1, UP), number(c(1), UP), hubbard(c(1))], Hpair, [c(1)], Rational(1, 5)))
    assert np.allclose(pair, [num[0], num[1], num[3]])
    # the Hamiltonian in place of the matrix; k and -k are different modes
    assert np.allclose(flt(gaussianaverage([number(fk(kk)), number(fk(-kk)), fk(CR, kk) * fk(CR, -kk)],
                                           sum(-number(fk(kk)), kk), [fk], 0, momentum=kk)), [1, 1, 0])
    # bosons: pairs (k, -k)
    HBB = sum(eps * bk(CR, kk) * bk(AN, kk) + x / 2 * (bk(CR, kk) * bk(CR, -kk) + bk(AN, -kk) * bk(AN, kk)), kk)
    mk = bdghamiltonian(HBB, [bk], kk)[0]
    assert mk == sp.Matrix([[eps, x], [x, eps]])
    en, T = bogoliubov(mk, "boson", momentum=True)
    Eb = sp.sqrt(eps**2 - x**2)
    assert en == [Eb, Eb]
    bv = {eps: 1, x: Rational(3, 5)}
    assert (T.T * mk * T - sp.diag(*en)).subs(bv).applyfunc(sp.simplify).is_zero_matrix
    assert (T.T * sp.diag(1, -1) * T - sp.diag(1, -1)).subs(bv).applyfunc(sp.simplify).is_zero_matrix
    bobs = [bk(CR, kk) * bk(AN, kk), bk(AN, -kk) * bk(AN, kk), bk(CR, -kk) * bk(AN, -kk)]
    two = [a(CR) * a(AN), b(AN) * a(AN), b(CR) * b(AN)]
    H2 = a(CR) * a(AN) + b(CR) * b(AN) + Rational(3, 5) * (a(CR) * b(CR) + a(AN) * b(AN))
    for temp in (0, Rational(1, 2)):
        ref = flt(gaussianaverage(two, H2, [a, b], temp))
        assert np.allclose(flt(gaussianaverage(bobs, mk.subs(bv), [bk], temp, momentum=kk)), ref)
        assert np.allclose(flt(gaussianaverage(bobs, mk, [bk], temp, momentum=kk), bv), ref)
    assert np.isclose(ref[0], (1 / 0.8) / np.tanh(0.8) / 2 - 0.5)         # (eps/E) coth(E/2T)/2 - 1/2
    # numerical Bloch matrices of two orbitals
    Mb = np.array([[10, 2, 6, 0], [2, 12, 0, 5], [6, 0, 11, 2], [0, 5, 2, 13]]) / 10
    en, T = bogoliubov(Mb, "boson", momentum=True)
    eta = np.diag([1, 1, -1, -1])
    assert np.allclose(T.conj().T @ Mb @ T, np.diag(en)) and np.allclose(T.conj().T @ eta @ T, eta)
    assert en[0] <= en[1] and en[2] <= en[3] and np.all(en > 0)
    assert np.allclose(sorted(np.linalg.eigvals(eta @ Mb).real), sorted([-en[2], -en[3], en[0], en[1]]))
    Mf = np.array([[3, 2, 4, 0], [2, 5, 0, 1], [4, 0, -7, 2], [0, 1, 2, -2]]) / 10
    en, T = bogoliubov(Mf, "fermion", momentum=True)
    assert np.allclose(T.conj().T @ Mf @ T, np.diag(en)) and np.allclose(T.conj().T @ T, np.eye(4))
    assert 0 < en[0] <= en[1] and 0 > en[2] >= en[3]
    assert list(bogoliubov(sp.zeros(2, 2), "fermion", momentum=True)[0]) == [0, 0]
    # H(k) with xi(k) != xi(-k) is not a BdG matrix of modes (a, a^dagger)
    Mk = np.array([[3, 4], [4, -5]]) / 10
    with pytest.raises(ValueError):
        bogoliubov(Mk, "fermion")
    en, T = bogoliubov(Mk, "fermion", momentum=True)
    assert np.allclose(en, np.linalg.eigvalsh(Mk)[::-1])
    # errors
    with pytest.raises(ValueError):
        bogoliubov(np.eye(2), "fermion", momentum=True)                  # two positive eigenvalues
    with pytest.raises(ValueError):
        bogoliubov(np.array([[1, 2], [2, 1]]), "boson", momentum=True)   # unstable
    with pytest.raises(ValueError):
        bogoliubov(HB, [ck], momentum=True)
    with pytest.raises(TypeError):
        gaussianaverage(1, mk, [bk], 0, momentum=R)                      # not a momentum index
    with pytest.raises(ValueError):
        gaussianaverage(bk(CR, 2 * kk) * bk(AN, 2 * kk), mk, [bk], 0, momentum=kk)
    with pytest.raises(ValueError):
        gaussianaverage(1, Mb, [bk], 0, momentum=kk)                     # dimension
    with pytest.raises(ValueError):
        gaussianaverage(sum(number(fk(kk)), kk), sum(-number(fk(kk)), kk), [fk], 0, momentum=kk)


def test_finite_clusters_in_momentum_space(ns):
    c, ck, f, fk, t, U, x, R, kk, a1, a2 = (ns[n] for n in "c ck f fk t U x R kk a1 a2".split())
    H = -t * sum(hop(c(R), c(R + 1)), R) + U * sum(hubbard(c(R)), R)
    Hk = fourier(H, c, ck, R, kk)
    HK = sumCluster(Hk, [4])
    HR = clusterhop(-t, c, c, 1, [4]) + U * sum(hubbard(c(n)) for n in range(4))
    assert (sumCluster(H, [4]) - HR).simplify() == 0
    assert (replaceops(HR, fourierrules(c, ck, [4])) - HK).simplify() == 0
    # half-filled ring, t = 1, U = 4: lowest energies in the sectors (Q, Sz, K) = (0, 0, K)
    ops = [ck(m) for m in range(4)]
    bz = [b for b in momentumbasis(qszbasis(ops), [4]) if b[0][:2] == (0, 0)]
    assert [len(v) for _, v in bz] == [10, 8, 10, 8]
    low = [min(np.linalg.eigvalsh(np.array(m.tolist(), dtype=complex)))
           for _, m in makematricesbzop(HK.subs({t: 1, U: 4}), bz)]
    assert low == pytest.approx([-1.80642, -0.828427, -2.10275, -0.828427], abs=1e-5)
    # two-site ring: both bonds connect the same pair of sites
    assert clusterhop(-t, f, f, 1, [2]) == -2 * t * hop(f(0), f(1))
    # twisted boundary conditions: e(m) = -2 t cos((2 pi m + theta)/L)
    L = 3
    Ht = replaceops(clusterhop(-t, f, f, 1, [L], twist=x), fourierrules(f, fk, [L], twist=x))
    Ht = Ht.simplify()
    assert all(s[0].idx == s[1].idx for s in Ht.terms)
    for s, e in Ht.items():
        m = s[0].idx[0]
        assert sp.simplify(sp.expand_complex(e + 2 * t * sp.cos((2 * sp.pi * m + x) / L))) == 0
    # two dimensions, lattice vectors in lattice coordinates
    H2 = -t * sum(hop(f(R), f(R + a1)) + hop(f(R), f(R + a2)), R)
    rules = {a1: [1, 0], a2: [0, 1]}
    HR2 = clusterhop(-t, f, f, [1, 0], [2, 3]) + clusterhop(-t, f, f, [0, 1], [2, 3])
    assert sumCluster(H2, [2, 3], rules) == HR2
    H2k = sumCluster(fourier(H2, f, fk, R, kk), [2, 3], rules)
    assert (H2k - replaceops(HR2, fourierrules(f, fk, [2, 3]))).simplify() == 0
    for s, e in H2k.simplify().items():
        m1, m2 = s[0].idx[0]
        assert s[0].idx == s[1].idx
        assert sp.simplify(sp.expand_complex(
            e + 2 * t * (sp.cos(2 * sp.pi * m1 / 2) + sp.cos(2 * sp.pi * m2 / 3)))) == 0


# --- operators without automatic ordering, Grassmann numbers, bra-ket rules ------

def test_operators_without_automatic_ordering(ns):
    c, d, a, b, cn, fn, bn = (ns[n] for n in ("c", "d", "a", "b", "cn", "fn", "bn"))
    k, q, x = ns["k"], ns["q"], ns["x"]
    cno, bno = fermion("cn"), boson("bn")     # ordered families of the same names
    assert snegfermionoperators("cn", ordering=NONE) == cn
    assert snegbosonoperators("bn", ordering=NONE) == bn and bn != bno
    # products are kept as written; the Pauli principle holds for adjacent operators
    p = cn(AN, 1, UP) * cn(CR, 1, UP)
    assert repr(p) == "cn(AN, 1, UP)*cn(CR, 1, UP)" and p != 1 - cn(CR, 1, UP) * cn(AN, 1, UP)
    assert cn(CR, 1, UP) * cn(CR, 1, UP) == 0 and cn(AN, k, DO) * cn(AN, k, DO) == 0
    assert repr(bn(AN) * bn(CR)) == "bn(AN)*bn(CR)"
    assert repr(cn(AN, 1, UP) * fn(AN, 1) * cn(CR, 1, UP)) == "cn(AN, 1, UP)*fn(AN, 1)*cn(CR, 1, UP)"
    # ordered operators are not moved past them, but are ordered among themselves
    assert cn(AN, 1, UP) * d(AN, 1, UP) * d(CR, 1, UP) == \
        cn(AN, 1, UP) - cn(AN, 1, UP) * d(CR, 1, UP) * d(AN, 1, UP)
    assert repr(d(AN, 1, UP) * cn(AN, 1, UP)) == "d(AN, 1, UP)*cn(AN, 1, UP)"
    # operators of other kinds commute with them as usual
    assert repr(cn(AN, 1, UP) * bn(CR) * b(AN)) == "bn(CR)*b(AN)*cn(AN, 1, UP)"
    assert conj(cn(AN, 1, UP) * cn(CR, 2, DO) * bn(AN)) == bn(CR) * cn(AN, 2, DO) * cn(CR, 1, UP)
    assert isannihilation(cn(AN, 1, UP)) and iscreation(bn(CR))
    assert zeroonvac(p + cn(CR, 1, UP) * cn(AN, 1, UP) + bn(AN) * bn(CR) + bn(CR) * bn(AN)) == \
        p + bn(AN) * bn(CR)
    # withordering gives the unique canonical form in terms of ordered families
    assert withordering(p) == 1 - cno(CR, 1, UP) * cno(AN, 1, UP)
    assert withordering(bn(AN) * bn(CR)) == 1 + bno(CR) * bno(AN)
    assert withordering(cn(AN, k, UP) * cn(CR, q, UP)) == \
        KroneckerDelta(k, q) - cno(CR, q, UP) * cno(AN, k, UP)
    assert withordering([p, 2 * x]) == [withordering(p), 2 * x]
    assert withordering(sum(cn(AN, k, UP) * cn(CR, k, UP), k) * cn(CR, q, UP)) == \
        sum(cno(AN, k, UP) * cno(CR, k, UP), k) * cno(CR, q, UP)
    with pytest.raises(ValueError):
        withordering(p, NONE)
    # reference state: the empty band; vev uses Wick's theorem
    assert vev(p) == 1 and vev(cn(CR, 1, UP) * cn(AN, 1, UP)) == 0
    assert vev(bn(AN) * bn(AN) * bn(CR) * bn(CR)) == 2
    assert vev(cn(AN, k, UP) * cn(CR, q, UP)) == KroneckerDelta(k, q)
    assert contraction(cn(AN, 1, UP), cn(CR, 1, UP)) == 1
    # products of families with and without automatic ordering
    assert vevwick(cn(AN, 1, UP) * d(AN, 1, UP) * d(CR, 1, UP) * cn(CR, 1, UP)) == 1
    # the Fermi sea as the reference state of the ordered family
    lvl = cn(AN, -1, UP) * cn(CR, -1, UP)
    assert vev(lvl) == 1 and vev(withordering(lvl, SEA)) == 0
    assert vev(withordering(cn(CR, -1, UP) * cn(AN, -1, UP), SEA)) == 1

    # random products: the algebra agrees with that of the ordered families
    rng = random.Random(11)
    pairs = [(cn(t, j, s), cno(t, j, s)) for t in (CR, AN) for j in (1, 2) for s in (UP, DO)]
    pairs += [(bn(t), bno(t)) for t in (CR, AN)]
    pairs += [(o, o) for o in (d(CR, 1, UP), d(AN, 1, UP), a(CR), a(AN))]

    def rand(n):
        u, v = Expr(1), Expr(1)
        for _ in range(n):
            o, oo = rng.choice(pairs)
            u, v = u * o, v * oo
        return u, v

    nonzero = 0
    for _ in range(120):
        (u1, v1), (u2, v2) = rand(rng.randint(1, 5)), rand(rng.randint(1, 4))
        z = rng.randint(-2, 2)
        assert withordering(u1) == v1
        assert withordering(u1 * u2 + z * u2) == v1 * v2 + z * v2
        assert withordering(komutator(u1, u2)) == komutator(v1, v2)
        assert withordering(conj(u1)) == conj(v1)
        assert vev(u1 * u2) == vev(v1 * v2) == vevwick(u1 * u2)
        assert vev(conj(u1) * u1) == vev(conj(v1) * v1)
        assert withordering(ddexpand(wick(u1))) == v1
        # zeroonvac drops only terms that vanish on the reference state
        assert zeroonvac(withordering(zeroonvac(u1 * u2))) == zeroonvac(v1 * v2)
        nonzero += vev(conj(u1) * u1) != 0
    assert nonzero > 20

    # vectors and matrix representations do not depend on the ordering
    H = lambda f: -hop(f(1), f(2)) + 3 * hubbard(f(1)) + x * f(AN, 1, UP) * f(CR, 2, UP) * f(AN, 2, UP) * f(CR, 1, UP)
    makebasis([cn(1), cn(2)])
    bn_ = [st for _, sts in qszbasisvc([cn(1), cn(2)]) for st in sts]
    mn = matrixrepresentationvc(H(cn), bn_)
    makebasis([cno(1), cno(2)])
    bo = [st for _, sts in qszbasisvc([cno(1), cno(2)]) for st in sts]
    assert mn == matrixrepresentationvc(H(cno), bo)
    makebasis([cn(1), cn(2)])
    assert mn == matrixrepresentationop(H(cn), [vc2ops(st) for st in bn_])

    # functions that read the structure of ordered products reject the operators
    for f in (lambda: quadraticform(hop(cn(1), cn(2)), [cn(1), cn(2)]),
              lambda: eomclosure(cn(AN, 1, UP), number(cn(1))),
              lambda: spectralmoments(cn(AN, 1, UP), cn(CR, 1, UP), number(cn(1)), 1),
              lambda: schriefferwolff(hubbard(cn(1)), hop(cn(1), c(2)), projector1(cn(1)), 2),
              lambda: eigenoperators(cn(CR, 1, UP), hubbard(cn(1)))):
        with pytest.raises(ValueError, match="ordering=NONE"):
            f()
    assert quadraticform(withordering(hop(cn(1), cn(2))), [cno(1), cno(2)], bdg=False)[1] == 0
    # declarations
    with pytest.raises(ValueError):
        Species("m", "majorana", ordering=NONE)
    with pytest.raises(ValueError):
        boson("b", ordering=SEA)


def test_grassmann_numbers(ns):
    c, f, a, S, mj, X, x, k = (ns[n] for n in ("c", "f", "a", "S", "mj", "X", "x", "k"))
    z, w, u = ns["gz"], ns["gw"], ns["gu"]
    zb, wb = conj(z), conj(w)
    assert sneggrassmanconstants("gz") == z
    # algebra
    assert z * w == -w * z and z * z == 0 and zb * zb == 0 and (z + w) ** 2 == 0
    assert z * zb == -zb * z and z * zb != 0
    assert conj(zb) == z and conj(z * w) == wb * zb and conj(sp.I * x * z) == -sp.I * x * zb
    assert (1 + z * w) ** 3 == 1 + 3 * z * w
    assert grassmanQ(z) and grassmanQ(zb) and not grassmanQ(z * w) and not grassmanQ(2 * z)
    assert not grassmanQ(x) and not grassmanQ(c(CR, 1, UP))
    assert komutator(z, w) == 2 * z * w and antikomutator(z, w) == 0
    # they anticommute with fermionic operators and commute with the others
    assert c(CR, 1, UP) * z == -z * c(CR, 1, UP) and antikomutator(z, c(AN, 1, UP)) == 0
    assert mj(1) * z == -z * mj(1) and X(1, "0", "UP") * z == -z * X(1, "0", "UP")
    assert a(CR) * z == z * a(CR) and S(1, SPININDEXz) * z == z * S(1, SPININDEXz)
    assert X(1, "UP", "UP") * z == z * X(1, "UP", "UP") and ket(1) * z == z * ket(1)
    assert komutator(z * w, c(CR, 1, UP)) == 0
    assert c(AN, 1, UP) * z * c(CR, 1, UP) * w == -z * w * c(AN, 1, UP) * c(CR, 1, UP)
    assert sum(c(CR, k, UP), k) * z == -z * sum(c(CR, k, UP), k)
    assert conj(z * c(CR, 1, UP)) == c(AN, 1, UP) * zb == -zb * c(AN, 1, UP)
    assert repr(zb * z * f(CR)) == "-gz*conj(gz)*f(CR)"
    assert snegtex(zb * z * f(CR)) == "-gz \\bar{gz} f^\\dagger"
    xi = sneggrassmanconstants("xi")
    assert snegtex(conj(xi) * xi) == "-\\xi \\bar{\\xi}"
    # expectation values: the Grassmann numbers are factors
    assert vev(z * c(AN, 1, UP) * c(CR, 1, UP)) == z and vev(c(AN, 1, UP) * z * c(CR, 1, UP)) == -z
    assert vev(z * w) == z * w and vevwick(2 * z + x) == 2 * z + x
    assert vev(sum(z * c(AN, k, UP) * c(CR, k, UP) * w, k)) == sum(Expr(1), k) * z * w
    assert zeroonvac(z * c(CR, 1, UP) + w * c(AN, 1, UP)) == z * c(CR, 1, UP)
    assert wick(z * f(AN) * f(CR)) == z - z * dd(f(CR), f(AN))
    assert ddexpand(wick(z * f(AN) * w * f(CR))) == z * f(AN) * w * f(CR)
    assert dd(z * f(AN), w * f(CR)) == -z * w * dd(f(AN), f(CR))
    assert vev(z * dd(f(AN), f(CR))) == 0

    # Berezin integration
    assert berezin(1, z) == 0 and berezin(z, z) == 1 and berezin(x + 3 * z, z) == 3
    assert berezin(w * z, z) == -w and berezin(w, z) == 0
    assert berezin(z * w, z, w) == -1 and berezin(w * z, z, w) == 1    # int dz (int dw ...)
    assert berezin(z * w, z, w) == berezin(berezin(z * w, w), z)
    assert berezin(z * w, z, w) == -berezin(z * w, w, z)
    assert berezin(f(CR) * z, z) == -f(CR) and berezin(a(CR) * z, z) == a(CR)
    assert berezin(zb * z, zb) == z
    with pytest.raises(ValueError):
        berezin(z, x)
    with pytest.raises(ValueError):
        berezin(z, z * w)
    # translation invariance, int dz f(z + w) = int dz f(z)
    assert berezin(x + 3 * (z + w), z) == berezin(x + 3 * z, z)
    # exponentials end after a finite number of terms
    assert grassmanexp(-x * zb * z) == 1 - x * zb * z
    assert grassmanexp(2 + z * w) == sp.exp(2) * (1 + z * w)
    assert grassmanexp(z + w) == 1 + z + w + (z + w) ** 2 / 2 == 1 + z + w
    assert grassmanexp(z * f(CR)) == 1 + z * f(CR)
    with pytest.raises(ValueError):
        grassmanexp(f(CR))
    # Gaussian integrals: int prod_i dzb_i dz_i exp(-zb A z) = det A,
    # and with sources: det A exp(etab A^-1 eta) for n = 1
    zs = sneggrassmanconstants("t1 t2 t3")
    for n in (1, 2, 3):
        A = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"A{i}{j}"))
        action = Expr(0)
        for i in range(n):
            for j in range(n):
                action = action + conj(zs[i]) * A[i, j] * zs[j]
        measure = [v for i in range(n) for v in (conj(zs[i]), zs[i])]
        assert sp.expand(berezin(grassmanexp(-action), *measure).as_scalar() - A.det()) == 0
    assert berezin(grassmanexp(-x * zb * z + zb * w + wb * z), zb, z) == x * grassmanexp(wb * w / x)

    # coherent states of a fermionic mode
    cz, cw = coh(z, f), coh(w, f)
    assert cz == 1 + z * zb / 2 - z * f(CR)
    assert cz == grassmanexp(-zb * z / 2) * grassmanexp(-z * f(CR))
    assert zeroonvac(f(AN) * cz) == zeroonvac(z * cz)             # c|z> = z|z>
    assert vev(conj(cz) * cz) == 1
    assert vev(conj(cw) * cz) == grassmanexp(-wb * w / 2 - zb * z / 2 + wb * z)
    # resolution of the identity, int dzb dz |z><z| = 1
    P0 = f(AN) * f(CR)                                            # |0><0|
    assert berezin(cz * P0 * conj(cz), zb, z) == 1
    # trace of an operator, tr A = int dzb dz <-z|A|z>
    A = x + 3 * number(f())
    assert berezin(vev(conj(coh(-z, f)) * A * cz), zb, z) == 2 * x + 3
    assert coh(z, c(1, UP)) == 1 + z * zb / 2 - z * c(CR, 1, UP)
    with pytest.raises(ValueError):
        coh(z, a)
    with pytest.raises(ValueError):
        coh(x, f)
    with pytest.raises(ValueError):
        coh(z * w, f)
    # the label can be any odd element of the algebra
    assert zeroonvac(f(AN) * coh(2 * z - w, f)) == zeroonvac((2 * z - w) * coh(2 * z - w, f))
    # no matrix representation
    makebasis([f()])
    with pytest.raises(ValueError, match="Grassmann"):
        ap(z * f(CR), vacuum())


def test_user_defined_braket_rules(ns):
    f, z, w, x = ns["f"], ns["z"], ns["w"], ns["x"]
    coherent = sp.Function("coherent")

    def overlap(b, k):
        # coherent states of a harmonic oscillator
        if len(b) == 1 and getattr(b[0], "func", None) == coherent \
                and getattr(k[0], "func", None) == coherent:
            u, v = b[0].args[0], k[0].args[0]
            return sp.exp(-abs(u) ** 2 / 2 - abs(v) ** 2 / 2 + sp.conjugate(u) * v)

    before = bra(coherent(1)) * ket(coherent(2))
    assert before == KroneckerDelta(coherent(1), coherent(2))
    assert addbraketrule(overlap) is overlap
    ov = sp.exp(-abs(z) ** 2 / 2 - abs(w) ** 2 / 2 + sp.conjugate(z) * w)
    assert bra(coherent(z)) * ket(coherent(w)) == ov
    assert bra(coherent(1)) * ket(coherent(2)) == sp.exp(-sp.Rational(1, 2))
    assert bra(coherent(z)) * ket(coherent(z)) == ov.subs(w, z)
    # other kets follow the default rule
    assert bra(1) * ket(2) == 0 and bra(1) * ket(1) == 1 and bra(x) * ket(1) == KroneckerDelta(x, 1)
    assert bra(1, None) * ket(None, 1) != 0                         # different slots: no contraction
    # vectors with kets
    makebasis([f()])
    v, u = vc(1, ket(coherent(z))), vc(1, ket(coherent(w)))
    assert scalarproductvc(v, u) == ov and bra(coherent(z)) * u == ov * vc(1)
    assert matrixrepresentationvc(number(f()), [v, u]) == sp.Matrix(
        [[ov.subs(w, z), ov], [ov.subs({z: w, w: z}, simultaneous=True), ov.subs(z, w)]])
    # the rule added last is tried first; None passes the pair on
    addbraketrule(lambda b, k: 7 if b == (1,) and k == (2,) else None)
    assert bra(1) * ket(2) == 7 and bra(2) * ket(1) == 0 and bra(coherent(z)) * ket(coherent(w)) == ov
    clearbraketrules()
    assert bra(1) * ket(2) == 0 and bra(coherent(1)) * ket(coherent(2)) == before
    assert scalarproductvc(v, u) == KroneckerDelta(coherent(z), coherent(w))
    with pytest.raises(TypeError):
        addbraketrule(1)
    # non-orthogonal pair of states with the overlap s
    s = sp.Symbol("s", real=True)
    addbraketrule(lambda b, k: s if {b, k} == {("L",), ("R",)} else None)
    assert bra("L") * ket("R") == s and bra("R") * ket("L") == s and bra("L") * ket("L") == 1
    # integer slots are passed as exact SymPy numbers
    addbraketrule(lambda b, k: (b[0] + k[0]) / 4 if b[0] == 3 else None)
    assert bra(3) * ket(2) == Rational(5, 4) and bra(2) * ket(3) == 0
    P = ket("L") * bra("L")
    assert (P * ket("R")) == s * ket("L") and P * P == P


# --- exponentials of operators and the reference-state placeholder ------------

def _order_series(x, lam, n):
    """Power series of x in the bookkeeping parameter lam to order n; the
    exponents of all exponentials in x are proportional to lam."""
    x = snegSeries(Expr(x), n)
    return x.map_coeffs(lambda c: sp.expand(sp.series(sp.expand(c), lam, 0, n + 1).removeO()))


def _same_series(lhs, rhs, lam, n=5):
    return (_order_series(lhs, lam, n) - _order_series(rhs, lam, n)).expand().is_zero


def _exp_series(x, n=5):
    """Truncated power series of the exponential, computed with operator products."""
    return snegSeries(sp.exp, x, n)


def test_operator_exponentials_closed_forms(ns):
    c, f, a, S, mj = ns["c"], ns["f"], ns["a"], ns["S"], ns["mj"]
    x, y, z, gz = ns["x"], ns["y"], ns["z"], ns["gz"]
    lam = sp.Symbol("lam", real=True)
    # scalars and trivial cases
    assert exp(x) == sp.exp(x) and exp(Expr(0)) == 1 and exp(Expr(x)) == sp.exp(x)
    assert exp([x, c(CR, 1, UP)]) == [sp.exp(x), 1 + c(CR, 1, UP)]
    # nilpotent exponents
    assert exp(z * c(CR, 1, UP)) == 1 + z * c(CR, 1, UP)
    assert exp(z * c(CR, 1, UP) * c(CR, 1, DO)) == 1 + z * c(CR, 1, UP) * c(CR, 1, DO)
    # X^2 = t: cosh(sqrt t) + X sinh(sqrt t)/sqrt t
    X = c(CR, 1, UP) + c(AN, 1, UP)
    assert exp(x * X) == sp.cosh(x) + sp.sinh(x) * X
    assert exp(I * x * X) == sp.cos(x) + I * sp.sin(x) * X
    assert exp(I * x * S(1, SPININDEXz)) == sp.cos(x / 2) + 2 * I * sp.sin(x / 2) * S(1, SPININDEXz)
    assert _same_series(exp(lam * (x * S(1, SPININDEXx) + y * S(1, SPININDEXy))),
                        _exp_series(lam * (x * S(1, SPININDEXx) + y * S(1, SPININDEXy))), lam)
    assert _same_series(exp(lam * mj(1) * mj(2)), _exp_series(lam * mj(1) * mj(2)), lam)
    # a scalar part of the exponent is a factor
    assert exp(x + z * a(CR)) == sp.exp(x) * exp(z * a(CR))
    # Grassmann numbers: finite series
    assert exp(-conj(gz) * gz / 2) == grassmanexp(-conj(gz) * gz / 2) == 1 + gz * conj(gz) / 2
    assert exp(-gz * f(CR, 1)) == 1 - gz * f(CR, 1)
    assert coh(gz, f(1)) == exp(-conj(gz) * gz / 2) * exp(-gz * f(CR, 1))
    # inert exponentials: equal exponents give equal objects
    e = exp(z * a(CR))
    assert e == exp(sp.expand(z * 1) * a(CR)) and e != exp(z * a(AN)) and not e.is_scalar
    assert exp((x + y) ** 2 * a(CR)) == exp((x ** 2 + 2 * x * y + y ** 2) * a(CR))
    assert repr(e) == "exp(z*a(CR))" and snegtex(e) == "e^{z a^\\dagger}"
    assert conj(e) == exp(sp.conjugate(z) * a(AN)) and e.free_symbols == {z}
    assert e.subs(z, 0) == 1 and e.subs(z, x) == exp(x * a(CR))
    assert e.xreplace({z: x}) == exp(x * a(CR))
    assert (e * a(AN)).subs(z, y) == exp(y * a(CR)) * a(AN)
    assert exp(z * c(CR, 1, UP) * c(AN, 2, UP) + x * number(c(2))).subs(x, 0) \
        == 1 + z * c(CR, 1, UP) * c(AN, 2, UP)


def test_baker_hausdorff_relations(ns):
    c, f, a, b = ns["c"], ns["f"], ns["a"], ns["b"]
    x, y, z, w = ns["x"], ns["y"], ns["z"], ns["w"]
    lam = sp.Symbol("lam", real=True)

    def check(*factors, n=5):
        """The product of the factors, with the exponentials exp(X) given as
        ("exp", X), agrees with the product of the power series."""
        lhs, rhs = Expr(1), Expr(1)
        for fac in factors:
            if isinstance(fac, tuple):
                lhs, rhs = lhs * exp(fac[1]), rhs * _exp_series(fac[1], n)
            else:
                lhs, rhs = lhs * fac, rhs * fac
        assert _same_series(lhs, rhs, lam, n), (factors, lhs)
        return lhs

    # e^Y e^X: commuting exponents, central commutator
    r = check(("exp", lam * x * number(c(), UP)), ("exp", lam * y * number(c(), DO)))
    assert r == exp(lam * x * number(c(), UP) + lam * y * number(c(), DO))
    r = check(("exp", lam * z * a(CR)), ("exp", lam * w * a(AN)))
    assert r == sp.exp(-lam ** 2 * z * w / 2) * exp(lam * z * a(CR) + lam * w * a(AN))
    check(("exp", lam * w * a(AN)), ("exp", lam * z * a(CR)), ("exp", lam * x * a(AN) + lam * b(CR)))
    X = z * a(CR) - sp.conjugate(z) * a(AN)
    assert exp(X) * exp(-X) == 1 and exp(X) * exp(X) == exp(2 * X)
    # no closed form: the exponentials stay
    r = exp(lam * a(CR) * a(CR)) * exp(lam * a(AN))
    assert len(r.terms) == 1 and len(next(iter(r.terms))) == 2

    # e^Y B e^-Y: displacement, [Y, B] = kappa B, [Y, [Y, B]] = kappa B, finite series
    Y = lam * X
    assert exp(-X) * a(AN) * exp(X) == a(AN) + z
    assert exp(-X) * a(CR) * exp(X) == a(CR) + sp.conjugate(z)
    assert exp(-X) * a(CR) * a(AN) * exp(X) == (a(CR) + sp.conjugate(z)) * (a(AN) + z)
    check(("exp", Y), b(CR) * a(AN) * a(AN), ("exp", -Y))
    n = a(CR) * a(AN)
    assert exp(I * x * n) * a(CR) * exp(-I * x * n) == sp.exp(I * x) * a(CR)
    assert exp(I * x * n) * a(AN) * a(AN) * exp(-I * x * n) == sp.exp(-2 * I * x) * a(AN) * a(AN)
    check(("exp", lam * n), a(CR) * a(CR) * a(AN), ("exp", -lam * n))
    R = f(CR, 1) * f(AN, 2) - f(CR, 2) * f(AN, 1)
    assert exp(x * R) * f(CR, 1) * exp(-x * R) == sp.cos(x) * f(CR, 1) - sp.sin(x) * f(CR, 2)
    check(("exp", lam * R), f(CR, 1), ("exp", -lam * R))
    check(("exp", lam * R), f(AN, 2), ("exp", -lam * R))
    sx, sy, sz = spinxyz(c())
    assert (exp(x * sz) * sx * exp(-x * sz)).equals(sp.cosh(x) * sx + I * sp.sinh(x) * sy)
    r = check(("exp", lam * a(AN) * a(AN)), a(CR) ** 4, ("exp", -lam * a(AN) * a(AN)), n=4)
    assert not any(o.sp.kind == "exp" for s in r.terms for o in s)      # series ends at order 2
    # the Bogoliubov transformation has no closed form here: left as written
    K = a(CR) * a(CR) - a(AN) * a(AN)
    r = exp(x * K) * a(AN) * exp(-x * K)
    assert (r - sp.cosh(2 * x) * a(AN) + sp.sinh(2 * x) * a(CR)).simplify().is_zero

    # B e^X: commuting operators and [X, [X, B]] = 0
    e = exp(lam * z * a(CR))
    assert a(AN) * e == e * a(AN) + lam * z * e and a(CR) * e == e * a(CR)
    assert b(AN) * e == e * b(AN) and c(CR, 1, UP) * e == e * c(CR, 1, UP)
    assert a(AN) * b(AN) * e == e * a(AN) * b(AN) + lam * z * e * b(AN)
    check(a(CR) * a(AN) * a(AN), ("exp", lam * z * a(CR)))
    check(a(AN), ("exp", lam * a(CR) * a(AN)))                            # not moved
    r = a(AN) * exp(x * n)
    assert next(iter(r.terms))[-1].sp.kind == "exp"

    # Mendas-Milutinovic relations
    Y = lam * (2 * number(f(1)) - 1) * number(f(2))
    r = check(("exp", Y), f(CR, 1), ("exp", -Y), n=4)
    assert r == f(CR, 1) * exp(-2 * Y)
    Y = lam * (f(AN, 1) * f(AN, 5) + (2 * number(f(1)) - 1) * (2 * number(f(5)) - 1) * number(f(2)))
    A = antikomutator(Y, f(CR, 1))
    assert not A.is_zero and antikomutator(Y, A).is_zero
    r = check(("exp", Y), f(CR, 1), ("exp", -Y), n=4)
    assert r == (f(CR, 1) + A) * exp(-2 * Y)

    # Grassmann numbers pass exponentials of even operators
    gz = ns["gz"]
    assert e * gz == gz * e and e * gz * a(AN) == gz * e * a(AN)
    # operators without automatic ordering in the exponent
    bn = ns["bn"]
    assert withordering(exp(z * bn(AN) * bn(CR))) == sp.exp(z) * exp(z * boson("bn")(CR) * boson("bn")(AN))


def test_vacuum_placeholder_and_coherent_states(ns):
    c, d, cs, a, b = ns["c"], ns["d"], ns["cs"], ns["a"], ns["b"]
    x, z, w, gz, gw = ns["x"], ns["z"], ns["w"], ns["gz"], ns["gw"]
    lam = sp.Symbol("lam", real=True)
    bra0 = conj(VACUUM)
    assert repr(VACUUM) == "VACUUM" and repr(bra0) == "conj(VACUUM)" and conj(bra0) == VACUUM
    assert snegtex(bra0 * a(AN)) == "\\langle 0| a" and snegtex(VACUUM) == "|0\\rangle"
    # annihilation and creation operators next to the reference state
    assert c(AN, 1, UP) * VACUUM == 0 and bra0 * c(CR, 1, UP) == 0 and bra0 * VACUUM == 1
    assert a(AN) * VACUUM == 0 and bra0 * a(CR) == 0
    assert (c(CR, 1, UP) * VACUUM).terms and (bra0 * c(AN, 1, UP)).terms
    assert c(CR, 1, UP) * a(AN) * VACUUM == 0
    assert (x * c(CR, 1, UP) + c(CR, 1, UP) * c(AN, 2, DO)) * VACUUM == x * c(CR, 1, UP) * VACUUM
    assert conj(c(CR, 1, UP) * VACUUM) == bra0 * c(AN, 1, UP)
    # Fermi sea
    assert cs(CR, -1, UP) * VACUUM == 0 and cs(AN, 1, UP) * VACUUM == 0
    assert bra0 * cs(AN, -1, UP) == 0 and (cs(AN, -1, UP) * VACUUM).terms
    assert bra0 * cs(CR, -1, UP) * cs(AN, -1, UP) * VACUUM == 1
    # <0|X|0> = vev(X)
    rng = random.Random(11)
    ops = [c(CR, 1, UP), c(AN, 1, UP), c(CR, 2, DO), c(AN, 2, DO), a(CR), a(AN),
           cs(CR, -1, UP), cs(AN, -1, UP), cs(CR, 1, UP), cs(AN, 1, UP)]
    for _ in range(40):
        X = Expr(1)
        for o in rng.choices(ops, k=rng.randint(1, 6)):
            X = X * o
        assert bra0 * X * VACUUM == vev(X)
        assert (X * VACUUM).is_zero == zeroonvac(X).is_zero or zeroonvac(X).is_zero is False
    # the placeholder is a barrier for operators; Grassmann numbers pass it
    P = VACUUM * bra0
    assert P * P == P and c(AN, 1, UP) * P == 0 and (c(CR, 1, UP) * P * c(AN, 1, UP)).terms
    assert gz * bra0 * gw * c(AN, 1, UP) == gz * gw * bra0 * c(AN, 1, UP)
    # occupation-number vectors
    makebasis([c(1), c(2)])
    assert ap(c(CR, 1, UP) * c(CR, 2, DO), VACUUM) == vc(1, 0, 0, 1) and ap(1, VACUUM) == vacuum()
    with pytest.raises(ValueError):
        ap(VACUUM, vacuum())
    with pytest.raises(ValueError):
        ap(exp(z * a(CR)), vacuum())
    with pytest.raises(ValueError):
        vev(exp(z * a(CR)))

    # exponentials next to the reference state
    e = exp(z * a(CR))
    assert exp(z * a(AN)) * VACUUM == VACUUM and bra0 * e == bra0
    assert (e * VACUUM).terms and a(AN) * e * VACUUM == z * e * VACUUM
    assert a(AN) * a(AN) * e * VACUUM == z ** 2 * e * VACUUM
    X = z * a(CR) - sp.conjugate(z) * a(AN)
    norm = sp.exp(-z * sp.conjugate(z) / 2)
    assert exp(X) * VACUUM == norm * e * VACUUM                       # displaced vacuum
    assert bra0 * exp(X) * VACUUM == norm
    assert _same_series(norm.subs(z, lam * z), vev(_exp_series(lam * X, 6)), lam, 6)
    # coherent states of a bosonic mode
    assert coh(z, a()) == norm * e and coh(2, a(1)) == sp.exp(-2) * exp(2 * a(CR, 1))
    kz, kw = coh(z, a()) * VACUUM, coh(w, a()) * VACUUM
    assert exp(X) * VACUUM == kz
    assert a(AN) * kz == z * kz and (a(CR) * a(AN) * kz - z * a(CR) * kz).is_zero
    assert (conj(kz) * kz).simplify() == 1
    zc, wc = sp.conjugate(z), sp.conjugate(w)
    assert sp.simplify((conj(kw) * kz).as_scalar() - sp.exp(-z * zc / 2 - w * wc / 2 + wc * z)) == 0
    assert sp.simplify((conj(kz) * a(CR) * a(AN) * kz).as_scalar() - z * zc) == 0
    assert b(AN) * kz == 0 and (b(CR) * kz).terms
    with pytest.raises(ValueError):
        coh(a(CR), a())
    # coherent states of a fermionic mode, with the placeholder
    kf = coh(gz, c(1, UP)) * VACUUM
    assert c(AN, 1, UP) * kf == gz * kf and conj(kf) * kf == 1
    # zeroonvac: operators to the left of a normal-ordered product or of an
    # exponential do not act on the reference state
    assert zeroonvac(c(AN, 1, UP) * dd(c(CR, 1, UP), c(CR, 2, UP))) \
        == c(AN, 1, UP) * dd(c(CR, 1, UP), c(CR, 2, UP))
    assert zeroonvac(dd(c(CR, 1, UP), c(AN, 2, UP))) == 0
    assert zeroonvac(dd(c(CR, 1, UP), c(AN, 2, UP)) * c(CR, 2, UP)) != 0
    assert zeroonvac(dd(c(CR, 1, UP), c(AN, 2, UP)) * a(CR)) == 0
    assert zeroonvac(a(AN) * e) == z * e and zeroonvac(e * a(AN)) == 0
    n = a(CR) * a(AN)
    assert zeroonvac(a(AN) * exp(x * n)) == a(AN) * exp(x * n)       # kept, although it vanishes


def test_snegseries(ns):
    c, a, z, x = ns["c"], ns["a"], ns["z"], ns["x"]
    A = z * a(CR) + a(AN)
    assert snegSeries(sp.exp, A, 2) == 1 + A + A * A / 2
    assert snegSeries(sp.sin, A, 3) == A - A ** 3 / 6
    assert snegSeries(sp.cos, A, 4) == 1 - A ** 2 / 2 + A ** 4 / 24
    assert snegSeries(lambda u: 1 / (1 - u), A, 3) == 1 + A + A ** 2 + A ** 3
    assert snegSeries(exp, A) == snegSeries(sp.exp, A, 5)
    e = exp(x * a(CR) * a(AN))
    assert snegSeries(e) == snegSeries(sp.exp, x * a(CR) * a(AN), 5)
    assert snegSeries(a(AN) * e + 2, 2) == a(AN) * snegSeries(sp.exp, x * a(CR) * a(AN), 2) + 2
    assert snegSeries(c(CR, 1, UP), 3) == c(CR, 1, UP)
    # exact for nilpotent exponents
    X = z * c(CR, 1, UP) * c(AN, 2, UP) + x * c(CR, 2, UP) * c(AN, 3, UP)
    assert not exp(X).is_scalar and (snegSeries(exp(X), 4) - snegSeries(exp(X), 2)).is_zero


def test_vacuum_matrix_elements_of_exponentials(ns):
    """<0| B1 exp(X) B2 |0> agrees with the power series of the exponential."""
    c, a, b, z, w = ns["c"], ns["a"], ns["b"], ns["z"], ns["w"]
    lam = sp.Symbol("lam", real=True)
    bra0 = conj(VACUUM)
    assert bra0 * a(AN) * exp(z * a(CR)) == bra0 * a(AN) + z * bra0
    assert bra0 * a(AN) * a(AN) * exp(z * a(CR)) * a(CR) * VACUUM == 2 * z
    assert bra0 * exp(sp.conjugate(z) * a(AN)) * a(CR) * VACUUM == sp.conjugate(z)
    n = 5

    def ser(v):
        return sp.expand(sp.series(sp.expand(v), lam, 0, n + 1).removeO())

    rng = random.Random(5)
    ops = [a(CR), a(AN), b(CR), b(AN), c(CR, 1, UP), c(AN, 1, UP)]
    exps = [lam * (z * a(CR) - sp.conjugate(z) * a(AN)), lam * z * a(CR), lam * w * a(AN),
            lam * (z * a(CR) + w * b(AN) + 2 * a(AN)), lam * a(CR) * a(AN),
            lam * (z * a(CR) * b(AN) + a(AN)), lam * (a(CR) * a(CR) + a(AN))]
    evaluated = 0
    for _ in range(40):
        X = rng.choice(exps)
        B1, B2 = Expr(1), Expr(1)
        for o in rng.choices(ops, k=rng.randint(0, 3)):
            B1 = B1 * o
        for o in rng.choices(ops, k=rng.randint(0, 3)):
            B2 = B2 * o
        lhs = bra0 * B1 * exp(X) * B2 * VACUUM
        evaluated += lhs.is_scalar
        ref = ser(vev(B1 * snegSeries(sp.exp, X, n) * B2))
        assert sp.simplify(ser(snegSeries(lhs, n).as_scalar()) - ref) == 0, (B1, X, B2, lhs)
    assert evaluated >= 35


# --- hopping with phases, currents, projectors; basis helpers ------------------

def test_phase_hopping_currents_and_projectors(ns):
    c, f, x, y, z = ns["c"], ns["f"], ns["x"], ns["y"], ns["z"]
    H = hopphi(c(1), c(2), x)
    assert hopphi(c(1), c(2), 0) == hop(c(1), c(2)) and conj(H) == H
    assert hopphi(c(1), c(2), x, UP) + hopphi(c(1), c(2), x, DO) == H
    assert hopphi(c(2), c(1), -x) == H
    assert hopphi(f(1), f(2), x) == sp.exp(I * x) * f(CR, 1) * f(AN, 2) + sp.exp(-I * x) * f(CR, 2) * f(AN, 1)
    # the current is the rate of change of the occupancy, j = i[H, N1]
    j = currentphi(c(1), c(2), x)
    assert j == I * komutator(H, number(c(1))) and conj(j) == j
    assert current(c(1), c(2)) == I * komutator(hop(c(1), c(2)), number(c(1)))
    assert current(c(1), c(2), UP) == I * komutator(hop(c(1), c(2)), number(c(1), UP))
    assert (j + currentphi(c(2), c(1), -x)).is_zero                 # particle conservation
    assert currentphi(f(1), f(2), x) == I * komutator(hopphi(f(1), f(2), x), number(f(1)))
    assert (j - hopphi(c(1), c(2), x - sp.pi / 2)).simplify().is_zero
    # spin-flip hopping
    sf = spinfliphopphi(c(1), c(2), x)
    assert conj(sf) == sf and spinfliphopphi(c(1), c(2), 0) == spinfliphop(c(1), c(2))
    # anomalous hopping with a complex amplitude
    g = genanhop(z, c(1), c(2))
    assert conj(g) == g and genanhop(1, c(1), c(2)) == anhop(c(1), c(2))
    assert genanhop(z, c(1), c(2), UP) - genanhop(z, c(1), c(2), DO) == g
    assert genanhop(z, c(1), c(2), UP) == z * c(CR, 1, UP) * c(CR, 2, DO) \
        + sp.conjugate(z) * c(AN, 2, DO) * c(AN, 1, UP)
    # projectors on (|0> +- e^(-i phi)|2>)/sqrt(2)
    PE, PO = projectorEphi(c(), x), projectorOphi(c(), x)
    assert (PE * PE - PE).simplify().is_zero and (PO * PO - PO).simplify().is_zero
    assert (PE * PO).simplify().is_zero and PE + PO == projector(c(), PROJ02)
    assert conj(PE) == PE and projectorE(c()) == projectorEphi(c(), 0)
    assert projectorO(c()) == projectorOphi(c(), 0)
    pair = c(CR, UP) * c(CR, DO)
    even, odd = 1 + sp.exp(-I * x) * pair, 1 - sp.exp(-I * x) * pair
    assert (zeroonvac(PE * even) - even).simplify().is_zero and zeroonvac(PE * odd).simplify().is_zero
    assert (zeroonvac(PO * odd) - odd).simplify().is_zero and zeroonvac(PO * even).simplify().is_zero
    assert zeroonvac(PE * c(CR, UP)).is_zero
    with pytest.raises((TypeError, ValueError)):
        projectorE(f(1))


def test_spin_multiplets_and_coupled_bases(ns):
    c, J = ns["c"], ns["J"]
    h = Rational(1, 2)
    up2 = c(CR, 1, UP) * c(CR, 2, UP)
    t0 = (c(CR, 1, DO) * c(CR, 2, UP) + c(CR, 1, UP) * c(CR, 2, DO)) / sqrt(2)
    assert spindown(up2) == t0 and spindown(t0) == c(CR, 1, DO) * c(CR, 2, DO)
    assert spindown(spindown(spindown(up2))) == 0
    assert spindown(c(CR, 1, UP) * c(CR, 2, DO) - c(CR, 1, DO) * c(CR, 2, UP)) == 0   # singlet
    assert fixspin(up2, 1, 1) == up2 and fixspin(up2, 1, 0) == t0
    assert fixspin(up2, 1, -1) == c(CR, 1, DO) * c(CR, 2, DO)
    with pytest.raises(ValueError):
        fixspin(up2, 1, 2)
    assert fixspinket(ket(1), 1, 0) == ket(0) and fixspinket(ket(h), h, -h) == ket(-h)
    assert fixspinket(2 * c(CR, 1, UP) * ket(1), 1, -1) == 2 * c(CR, 1, UP) * ket(-1)
    assert qscombinefnc(1, (2, h), (-1, h)) == (1, 1) and qsspincombinefnc(0, (2, h), (h,)) == (2, 0)

    # two orbitals: the coupled states are highest-weight states of the total spin
    bz = SU2basistensorproduct(qsbasis([c(1)]), qsbasis([c(2)]), lambda q: q[-1], lambda q: q[-1],
                               qscombinefnc, fixspin, fixspin)
    ref = dict(qsbasis([c(1), c(2)]))
    assert {q: len(v) for q, v in bz} == {q: len(v) for q, v in ref.items()}
    S2 = spinspin(c(1), c(1)) + spinspin(c(2), c(2)) + 2 * spinspin(c(1), c(2))
    for (q, s), vecs in bz:
        for v in vecs:
            assert normop(v) == 1
            assert (zeroonvac(S2 * v) - s * (s + 1) * v).simplify().is_zero
            assert zeroonvac((spinplus(c(1)) + spinplus(c(2))) * v).is_zero
            assert zeroonvac((number(c(1)) + number(c(2))) * v) == (q + 2) * v
    # an orbital coupled to a spin 1/2: the Kondo exchange is diagonal
    bz = SU2basistensorproduct(qsbasis([c()]), [spinbasis(h)[0]], lambda q: q[-1], lambda q: q[0],
                               qsspincombinefnc, fixspin, fixspinket)
    assert [q for q, _ in bz] == [(-1, h), (0, 0), (0, 1), (1, h)]
    makebasis([c()])
    mats = dict(makematricesbzvc(J * inner(spinxyz(c()), spinketbraXYZ(h)), bzop2bzvc(bz)))
    assert mats[(0, 0)] == sp.Matrix([[-3 * J / 4]]) and mats[(0, 1)] == sp.Matrix([[J / 4]])
    assert mats[(-1, h)] == sp.zeros(1, 1) and mats[(1, h)] == sp.zeros(1, 1)

    # product bases of two subsystems
    bz = quickDBL([c(1)], [c(2)], qbasis)
    assert sorted(q for q, _ in bz) == sorted((q1, q2) for q1 in (-1, 0, 1) for q2 in (-1, 0, 1))
    assert sum(len(v) for _, v in bz) == 16
    bz = quickDBLSZ([c(1)], [c(2)], qszbasis)
    assert sum(len(v) for _, v in bz) == 16
    for (q1, q2, m), vecs in bz:
        for v in vecs:
            assert zeroonvac(number(c(1)) * v) == (q1 + 1) * v
            assert zeroonvac(number(c(2)) * v) == (q2 + 1) * v
            assert zeroonvac((spinz(c(1)) + spinz(c(2))) * v) == m * v
    bz = quickDBL([c(1)], [c(2)], quickSU2basis)
    assert sum(len(v) for _, v in bz) == 9                           # 3 x 3 multiplets


def test_basis_tools_for_states_and_levels(ns):
    c, d, x = ns["c"], ns["d"], ns["x"]
    bz = qszbasis([c(1), c(2)])
    # states without spin-down electrons
    sl = spinlessbasis(bz)
    assert sorted(len(v) for _, v in sl) == [1, 1, 2]
    assert all(o.idx[-1] == UP for _, vecs in sl for v in vecs for s in v.terms for o in s)
    assert sum(len(v) for _, v in spinlessbasis(qbasis([c(1), c(2)]))) == 4
    # quantum numbers
    assert appendquantumnumber(qbasis([c(1)]), -1) == [(q + (-1,), v) for q, v in qbasis([c(1)])]
    # combination of two bases with equal quantum numbers
    swapped = [(q, maporbitals(v, lrmap([c(1), c(2)]))) for q, v in bz]
    avg = mapbasis(bz, swapped)
    assert [q for q, _ in avg] == [q for q, _ in bz]
    for (q, v1), (_, v2), (_, v) in zip(bz, swapped, avg):
        assert v == [(a + b) / 2 for a, b in zip(v1, v2)]
    diff = mapbasis(bz, swapped, lambda v1, v2: [a - b for a, b in zip(v1, v2)])
    assert all(v == [a - b for a, b in zip(v1, v2)] for (_, v1), (_, v2), (_, v) in zip(bz, swapped, diff))
    with pytest.raises(ValueError):
        mapbasis(bz, [(q, v[:-1]) for q, v in swapped])
    # orthogonal complement in the occupation-number representation
    makebasis([d()])
    vecs = [vc(0, 0), vc(1, 0), vc(0, 1)]
    s = (vc(1, 0) + vc(0, 1)) / sqrt(2)
    rest = remove1state(vecs, s)
    assert len(rest) == 2 and all(scalarproductvc(s, v) == 0 and normvc(v) == 1 for v in rest)
    rest = removestates(vecs, [s, vc(0, 0)])
    assert len(rest) == 1 and scalarproductvc(s, rest[0]) == 0 and scalarproductvc(vc(0, 0), rest[0]) == 0
    assert remove1state([], s) == [] and removestates(vecs, []) == vecs

    # change of the single-particle levels: even and odd combinations
    M = sp.Matrix([[1, 1], [1, -1]]) / sqrt(2)
    rules = snegold2newrules([c(1), c(2)], [d(1), d(2)], M)
    assert replaceops(hop(c(1), c(2)), rules) == number(d(1)) - number(d(2))
    assert replaceops(number(c(1)) + number(c(2)), rules) == number(d(1)) + number(d(2))
    assert replaceops(c(CR, 1, UP), rules) == (d(CR, 1, UP) + d(CR, 2, UP)) / sqrt(2)
    # complex unitary matrix: the new operators are canonical, and the
    # inverse rules restore the expression
    U = sp.Matrix([[sp.cos(x), I * sp.sin(x)], [I * sp.sin(x), sp.cos(x)]])
    rules = snegold2newrules([c(1), c(2)], [d(1), d(2)], U)
    back = snegold2newrules([d(1), d(2)], [c(1), c(2)], U.H)
    H = hop(c(1), c(2)) + x * hubbard(c(1)) + c(CR, 1, UP) * c(AN, 2, DO)
    assert (replaceops(replaceops(H, rules), back) - H).simplify().is_zero
    c1, c1d = replaceops(c(AN, 1, UP), rules), replaceops(c(CR, 1, UP), rules)
    assert conj(c1) == c1d and antikomutator(c1, c1d).simplify() == 1
    assert antikomutator(c1, replaceops(c(CR, 2, UP), rules)).simplify().is_zero
    # d_1 = cos(x) c_1 + i sin(x) c_2
    assert (replaceops(d(AN, 1, UP), back) - (sp.cos(x) * c(AN, 1, UP) + I * sp.sin(x) * c(AN, 2, UP))
            ).simplify().is_zero
    with pytest.raises(ValueError):
        snegold2newrules([c(1), c(2)], [d(1), d(2)], sp.Matrix([[1, 1], [0, 1]]))
    with pytest.raises(ValueError):
        snegold2newrules([c(1), c(2)], [d(1)], M)


def test_exponentials_with_symbolic_sums(ns):
    a, k, q, z, x = ns["a"], ns["k"], ns["q"], ns["z"], ns["x"]
    epsf = ns["epsf"]
    H = sum(epsf(k) * a(CR, k) * a(AN, k), k)
    # Heisenberg operators of free bosons
    assert exp(I * x * H) * a(AN, q) * exp(-I * x * H) == sp.exp(-I * x * epsf(q)) * a(AN, q)
    assert exp(I * x * H) * a(CR, q) * exp(-I * x * H) == sp.exp(I * x * epsf(q)) * a(CR, q)
    assert exp(I * x * H) * exp(-I * x * H) == 1
    # displacement of all modes
    X = sum(z * a(CR, k) - sp.conjugate(z) * a(AN, k), k)
    assert exp(-X) * a(AN, q) * exp(X) == a(AN, q) + z
    # sums next to an exponential
    e = exp(z * a(CR, q))
    assert sum(a(AN, k), k) * e == z * e + e * sum(a(AN, k), k)
    assert sum(a(AN, k), k) * e * VACUUM == z * e * VACUUM
    assert conj(exp(I * x * H)) == exp(-I * x * H)


# --- recognition of named operators (SnegSimplify) ---------------------------------

def _heldnames(r):
    return {h.name: h for h in sp.sympify(r).atoms(HeldOperator)}


def _sameheld(r, expected):
    """Compare the result of SnegSimplify with a dict {name or product of
    names: coefficient}."""
    h = _heldnames(r)
    ref = 0
    for names, c in expected.items():
        assert all(n in h for n in names.split("*")), f"{names} not in {r}"
        ref = ref + c * sp.Mul(*[h[n] for n in names.split("*")])
    return sp.expand(r - ref) == 0


def test_snegsimplify_recognises_named_operators(ns):
    c, d, f, a = ns["c"], ns["d"], ns["f"], ns["a"]
    t, U, eps, J, x, y, z = (ns[n] for n in "t U eps J x y z".split())
    HH = ns["HH"]
    r = SnegSimplify(HH)
    assert _sameheld(r, {"hop(c(1), c(2))": -t, "hubbard(c(1))": U, "hubbard(c(2))": U,
                         "number(c(1))": eps, "number(c(2))": eps})
    assert releasehold(r) == HH
    cases = [
        (J * spinspin(c(1), c(2)), {"spinspin(c(1), c(2))": J}),
        (J * spinspin(c(1), c(2)) + x * chargecharge(c(1), c(2)),
         {"spinspin(c(1), c(2))": J, "chargecharge(c(1), c(2))": x}),
        # the exchange interaction of the t-J model
        (J * (spinspin(c(1), c(2)) - chargecharge(c(1), c(2)) / 4),
         {"spinspin(c(1), c(2))": J, "chargecharge(c(1), c(2))": -J / 4}),
        (x * spinspin(c(1), d()), {"spinspin(c(1), d())": x}),
        (y * spinz(c(1)) + x * spinx(c(1)), {"spinz(c(1))": y, "spinx(c(1))": x}),
        (number(c(1), UP) - number(c(1), DO), {"spinz(c(1))": 2}),
        (2 * I * spiny(c(1)), {"spiny(c(1))": 2 * I}),
        (x * spinx(c(1)) + y * spiny(c(1)), {"spinx(c(1))": x, "spiny(c(1))": y}),
        (spinplus(c(1)) + 3 * spinminus(c(1)), {"spinplus(c(1))": 1, "spinminus(c(1))": 3}),
        (z * spinminus(c(1)), {"spinminus(c(1))": z}),
        (2 * number(c(1), UP) + 3 * number(c(1), DO),
         {"number(c(1), UP)": 2, "number(c(1), DO)": 3}),
        # level energy and Zeeman term
        (eps * number(c(1)) + x * spinz(c(1)), {"number(c(1))": eps, "spinz(c(1))": x}),
        (eps * number(f(1)) + t * hop(f(1), f(2)) + x * number(a()),
         {"number(f(1))": eps, "hop(f(1), f(2))": t, "number(a())": x}),
        (z * hop(c(1), c(2), UP), {"hop(c(1), c(2), UP)": z}),
        (x * hop(c(1), d()), {"hop(c(1), d())": x}),
        (y * twohop(c(1), c(2)), {"twohop(c(1), c(2))": y}),
        (spinz(c(1)) * spinz(c(2)), {"spinz(c(1))*spinz(c(2))": 1}),
        (spinx(c(1)) * spinx(c(2)) + spiny(c(1)) * spiny(c(2)),
         {"spinx(c(1))*spinx(c(2))": 1, "spiny(c(1))*spiny(c(2))": 1}),
        (spinplus(c(1)) * spinminus(c(2)) + spinminus(c(1)) * spinplus(c(2)),
         {"spinx(c(1))*spinx(c(2))": 2, "spiny(c(1))*spiny(c(2))": 2}),
        # XXZ exchange
        (J * (spinx(c(1)) * spinx(c(2)) + spiny(c(1)) * spiny(c(2))) + x * spinz(c(1)) * spinz(c(2)),
         {"spinx(c(1))*spinx(c(2))": J, "spiny(c(1))*spiny(c(2))": J, "spinz(c(1))*spinz(c(2))": x}),
        (number(c(1), UP) * number(c(2), DO) + number(c(1), DO) * number(c(2), UP),
         {"chargecharge(c(1), c(2))": Rational(1, 2), "spinz(c(1))*spinz(c(2))": -2}),
        # the forms with the fewest terms
        (number(c(1), UP) * number(c(2), UP), {"number(c(1), UP)*number(c(2), UP)": 1}),
        (x * number(c(1)) * number(c(2), DO), {"number(c(1))*number(c(2), DO)": x}),
        (spinz(c(1)) * spinplus(c(2)), {"spinz(c(1))*spinplus(c(2))": 1}),
        (spinplus(c(1)) * spinminus(c(2)), {"spinplus(c(1))*spinminus(c(2))": 1}),
        (number(c(1)) * spinz(c(2)) + spinx(c(1)) * number(c(2)),
         {"number(c(1))*spinz(c(2))": 1, "spinx(c(1))*number(c(2))": 1}),
    ]
    for e, expected in cases:
        r = SnegSimplify(e)
        assert _sameheld(r, expected), (e, r)
        assert set(_heldnames(r)) == {n for names in expected for n in names.split("*")}, r
        assert releasehold(r) == e
    # a scalar part is kept; lists are mapped
    assert SnegSimplify(3 + x + number(c(1))) - 3 - x == _heldnames(SnegSimplify(number(c(1))))["number(c(1))"]
    assert SnegSimplify(Expr(5)) == 5 and SnegSimplify(Expr(0)) == 0 and SnegSimplify(x) == x
    assert [str(u) for u in SnegSimplify([number(c(1)), hubbard(c(2))])] == ["number(c(1))", "hubbard(c(2))"]
    assert str(SnegSimplify(HH)) == ("U*(hubbard(c(1)) + hubbard(c(2))) + eps*(number(c(1)) + number(c(2)))"
                                     " - t*hop(c(1), c(2))")
    assert sp.latex(SnegSimplify(-t * hop(c(1), c(2)) + x * number(c(1), UP))) == (
        r"- t \mathrm{hop}\left(c_{1}, c_{2}\right) + x \mathrm{number}\left(c_{1}, \uparrow\right)")
    assert str(SnegFullSimplify((sp.sin(x) ** 2 + sp.cos(x) ** 2) * hop(c(1), c(2)))) == "hop(c(1), c(2))"


def test_snegsimplify_keeps_unrecognised_terms(ns):
    c, cs, g, S, x, z = ns["c"], ns["cs"], ns["g"], ns["S"], ns["x"], ns["z"]
    sz = ns["sz"]
    cases = [
        # hopping with different amplitudes in the two directions
        (1 + 2 * I) * c(CR, 1, UP) * c(AN, 2, UP) + (1 - 2 * I) * c(CR, 2, UP) * c(AN, 1, UP),
        c(CR, 1, UP) * c(AN, 2, DO) + c(CR, 2, DO) * c(AN, 1, UP),
        # operators on three and four orbitals
        c(CR, 1, UP) * c(CR, 2, UP) * c(AN, 3, UP) * c(AN, 4, UP),
        number(c(1)) * number(c(2)) * number(c(3)),
        # operators referred to the Fermi sea, spin operators, a vacuum state
        number(cs(1)) + number(cs(-1)) + hop(cs(1), cs(2)),
        x * S(1, sz) + c(CR, 1, UP) + c(AN, 1, UP),
        c(CR, 1, UP) * c(CR, 2, DO) * VACUUM,
        c(CR, 1, UP) * c(CR, 1, DO) + z * c(AN, 1, DO) * c(AN, 1, UP),
    ]
    for e in cases:
        r = SnegSimplify(e)
        assert releasehold(r) == e
        assert all(h.value.terms.keys() <= e.terms.keys() for h in _heldnames(r).values()), r
    # mixtures: the recognised part is named, the rest is kept
    e = number(c(1)) + c(CR, 1, UP) * c(AN, 2, UP) + x * hubbard(c(2)) + x * number(cs(1))
    r = SnegSimplify(e)
    assert {"number(c(1))", "hubbard(c(2))", "c(CR, 1, UP)*c(AN, 2, UP)"} <= set(_heldnames(r))
    assert releasehold(r) == e
    # fermions with spin 3/2: occupation numbers and hopping
    e = number(g(1)) + 2 * number(g(2), Rational(3, 2)) + x * hop(g(1), g(2))
    r = SnegSimplify(e)
    assert set(_heldnames(r)) == {"number(g(1))", "number(g(2), 3/2)", "hop(g(1), g(2))"}
    assert releasehold(r) == e


def test_snegsimplify_round_trip(ns):
    c, d = ns["c"], ns["d"]
    rng = random.Random(20261206)
    orbs = [c(1), c(2), d(), d(3)]
    one = [number, spinx, spiny, spinz, spinplus, spinminus, hubbard,
           lambda o: number(o, UP), lambda o: number(o, DO)]
    two = [hop, twohop, spinspin, chargecharge, lambda p, q: hop(p, q, UP),
           lambda p, q: spinz(p) * spinz(q), lambda p, q: spinplus(p) * number(q, DO),
           lambda p, q: p(CR, UP) * q(AN, DO), lambda p, q: number(p) * q(CR, UP) * q(CR, DO),
           lambda p, q: spinx(p) * spiny(q), lambda p, q: p(CR, UP) * p(CR, DO) * q(AN, DO) * q(AN, UP)]
    syms = [ns["x"], ns["y"], ns["z"], ns["t"]]
    for trial in range(60):
        e = Expr(rng.choice([0, 1, ns["U"]]))
        for _ in range(rng.randint(1, 6)):
            coeff = Rational(rng.randint(-6, 6), rng.randint(1, 4)) * rng.choice(syms + [1, I])
            if rng.random() < 0.4:
                e = e + coeff * rng.choice(one)(rng.choice(orbs))
            else:
                p, q = rng.sample(orbs, 2)
                e = e + coeff * rng.choice(two)(p, q)
        r = SnegSimplify(e)
        assert releasehold(r).equals(e), (trial, e, r)
        # products and powers of held expressions are evaluated in order
        if trial < 10:
            assert releasehold(r * r).equals(e * e)
            assert releasehold(r ** 2 - 2 * r).equals(e * e - 2 * e)


def test_snegsimplify_inexact_coefficients(ns):
    c = ns["c"]
    e = (-0.7 * hop(c(1), c(2)) + 1.3 * hubbard(c(1)) + 0.1 * spinspin(c(1), c(2))
         + 0.37 * chargecharge(c(1), c(2)) + 0.3 * spinz(c(1)) - 0.123 * spinx(c(2)) + 0.7 * spiny(c(2)))
    r = SnegSimplify(e)
    assert set(_heldnames(r)) == {"hop(c(1), c(2))", "hubbard(c(1))", "spinspin(c(1), c(2))",
                                  "chargecharge(c(1), c(2))", "spinz(c(1))", "spinx(c(2))", "spiny(c(2))"}
    h = _heldnames(r)
    assert abs(sp.expand(r).coeff(h["spinspin(c(1), c(2))"]) - 0.1) < 1e-12
    assert abs(sp.expand(r).coeff(h["spiny(c(2))"]) - 0.7) < 1e-12
    diff = releasehold(r) - e
    assert all(abs(complex(v)) < 1e-12 for v in diff.terms.values())


def test_snegsimplify_symbolic_sums(ns):
    c, d, k, q, eps, U, J, x = (ns[n] for n in "c d k q eps U J x".split())
    epsf, vf = ns["epsf"], ns["vf"]
    sigma = sp.Symbol("sigma")
    # single-impurity Anderson model
    H = (eps * number(d()) + U * hubbard(d()) + sum(epsf(k) * number(c(k)), k)
         + sum(vf(k) * hop(c(k), d()), k))
    r = SnegSimplify(H)
    assert str(r) == ("U*hubbard(d()) + eps*number(d())"
                      " + sum(epsf(k)*number(c(k)) + vf(k)*hop(c(k), d()), [k])")
    assert releasehold(r) == H
    (s,) = r.atoms(HeldSum)
    assert s.bound == (k,) and s.free_symbols == set()
    # a factor that does not depend on the summation index is moved out
    r = SnegSimplify(sum(eps * number(c(k)), k))
    assert str(r) == "eps*sum(number(c(k)), [k])"
    assert releasehold(r) == sum(eps * number(c(k)), k)
    # Kondo exchange, sums over two momenta and over the spin projection
    e = sum(J * spinspin(c(k), d()), k)
    assert str(SnegSimplify(e)) == "J*sum(spinspin(c(k), d()), [k])"
    e = sum(c(CR, k, sigma) * c(AN, k, sigma), k, sigma)
    assert str(SnegSimplify(e)) == "sum(number(c(k), sigma), [k, sigma])"
    assert releasehold(SnegSimplify(e)) == e
    e = sum(x * spinz(c(k)) * spinz(c(q)), k, q) + sum(vf(k) * c(CR, k, UP) * d(AN, DO), k)
    r = SnegSimplify(e)
    assert releasehold(r) == e
    assert len(r.atoms(HeldSum)) == 2
    assert sp.latex(SnegSimplify(sum(epsf(k) * number(c(k)), k))) == (
        r"\sum_{k} \operatorname{epsf}{\left(k \right)} \mathrm{number}\left(c_{k}\right)")
    # a sum of scalars, and expressions that are not results of SnegSimplify
    assert releasehold(sum(epsf(k), k) * SnegSimplify(number(c(1)))) == sum(epsf(k), k) * number(c(1))
    assert releasehold(x) == x and releasehold(number(c(1))) == number(c(1))
    with pytest.raises(TypeError):
        releasehold(sp.exp(SnegSimplify(number(c(1)))))


def test_snegsimplify_symbolic_orbital_indices(ns):
    c, d, f, k, q, k1, t, U, J, x = (ns[n] for n in "c d f k q k1 t U J x".split())
    R, a1 = ns["R"], ns["a1"]
    Jf = sp.Function("Jf")
    # Two orbitals of one family with symbolic indices: the products contain
    # terms with delta(k, q), which belong to the named operators.
    e = J * spinspin(c(k), c(q))
    assert any(u.has(KroneckerDelta) for u in e.terms.values())
    r = SnegSimplify(e)
    assert str(r) == "J*spinspin(c(k), c(q))" and releasehold(r) == e
    assert releasehold(r).subs({k: 1, q: 1}) == J * spinspin(c(1), c(1))
    for e, text in [
        (chargecharge(c(k), c(q)), "chargecharge(c(k), c(q))"),
        (spinz(c(k)) * spinz(c(q)), "spinz(c(k))*spinz(c(q))"),
        (J * spinspin(c(k), c(q)) + x * hop(c(k), c(q)), "J*spinspin(c(k), c(q)) + x*hop(c(k), c(q))"),
        (twohop(c(k), c(q)) + U * hubbard(c(k)), "U*hubbard(c(k)) + twohop(c(k), c(q))"),
        # lattice sums: Hubbard and Heisenberg models
        (sum(-t * hop(c(R), c(R + a1)) + U * hubbard(c(R)), R),
         "sum(U*hubbard(c(R)) - t*hop(c(R), c(R + a1)), [R])"),
        (sum(J * spinspin(c(R), c(R + a1)), R), "J*sum(spinspin(c(R), c(R + a1)), [R])"),
        # sums over two indices with different names
        (sum(J * spinspin(c(k), c(q)), k, q), "J*sum(spinspin(c(k), c(q)), [k, q])"),
        (sum(Jf(k, q) * spinspin(c(k), c(q)), k, q), "sum(Jf(k, q)*spinspin(c(k), c(q)), [k, q])"),
        (sum(Jf(k - q) * spinz(c(k)) * spinz(c(q)), k, q), "sum(Jf(k - q)*spinz(c(k))*spinz(c(q)), [k, q])"),
        (sum(t * hop(c(k), c(q)), k, q), "t*sum(hop(c(k), c(q)), [k, q])"),
        (sum(Jf(k, q) * hop(f(k), f(q)), k, q), "sum(Jf(k, q)*hop(f(k), f(q)), [k, q])"),
        (sum(x * number(c(k), UP) * number(c(q), DO), k, q), "x*sum(number(c(k), UP)*number(c(q), DO), [k, q])"),
        (sum(x * spinplus(c(k)) * spinminus(c(q)), k, q), "x*sum(spinplus(c(k))*spinminus(c(q)), [k, q])"),
        (sum(J * spinspin(c(k), d(q)), k, q), "J*sum(spinspin(c(k), d(q)), [k, q])"),
        (sum(x * chargecharge(c(k), c(q)), k, q) + sum(number(c(k)), k),
         "x*sum(chargecharge(c(k), c(q)), [k, q]) + sum(number(c(k)), [k])"),
        # sums over two equivalent indices are symmetric in them
        (sum(J * spinspin(c(k), c(k1)), k, k1), "J*sum(spinspin(c(k), c(k1)), [k, k1])"),
        (sum(Jf(k, k1) * spinspin(c(k), c(k1)), k, k1),
         "sum((Jf(k, k1)/2 + Jf(k1, k)/2)*spinspin(c(k), c(k1)), [k, k1])"),
        (sum(t * hop(c(k), c(k1)), k, k1), "t*sum(hop(c(k), c(k1)), [k, k1])"),
        (sum(x * twohop(c(k), c(k1)), k, k1), "x*sum(twohop(c(k), c(k1)), [k, k1])"),
        (sum(x * number(c(k)) * number(c(k1)), k, k1) + sum(number(c(k)), k),
         "x*sum(chargecharge(c(k), c(k1)), [k, k1]) + sum(number(c(k)), [k])"),
    ]:
        r = SnegSimplify(e)
        assert str(r) == text
        assert releasehold(r) == e
    # the identity holds in all cases, whichever form is chosen
    for e in [sum(x * spinplus(c(k)) * spinz(c(k1)), k, k1),
              sum(x * spinplus(c(k)) * spinminus(c(k1)), k, k1),
              sum(x * number(c(k), UP) * number(c(k1), DO), k, k1),
              sum(Jf(k, k1) * c(CR, k, UP) * c(AN, k1, UP), k, k1),
              sum(sum(J * spinspin(c(k), c(q)), k), q) - Rational(3, 4) * J * sum(number(c(k)), k),
              sum(Jf(k, k1, q) * spinspin(c(k), c(k1)) * number(d(q)), k, k1, q)]:
        assert releasehold(SnegSimplify(e)) == e


# --- further tools for symbolic sums ---------------------------------------------------

def test_sum_index_names_and_lists(ns):
    c, k, q, k1, k2, x, t = (ns[n] for n in "c k q k1 k2 x t".split())
    epsf, vf, kk, pp = ns["epsf"], ns["vf"], ns["kk"], ns["pp"]
    i, i1 = snegfreeindexes("i i1")   # indices of the same kind as k and q
    # standard names: sums that differ in the names of the indices become equal
    A = sum(c(CR, k, UP) * c(AN, k, UP), k)
    B = sum(c(CR, q, UP) * c(AN, q, UP), q)
    assert A != B
    assert sumAbstractIndex(A, "i") == sumAbstractIndex(B, "i") == sum(c(CR, i, UP) * c(AN, i, UP), i)
    assert sumAbstractIndex(A - B, i) == 0
    e = sum(epsf(k) * vf(q) * c(CR, k, UP) * c(AN, q, UP), k, q)
    assert sumAbstractIndex(e, "i") == sum(epsf(i) * vf(i1) * c(CR, i, UP) * c(AN, i1, UP), i, i1)
    # sums of scalars, also inside the coefficients
    assert sumAbstractIndex(sum(epsf(k), k) - sum(epsf(q), q), "i") == 0
    assert sumAbstractIndex(sum(epsf(k), k) * sum(vf(q) * number(c(q)), q)
                            - sum(epsf(q), q) * sum(vf(k) * number(c(k)), k), "i") == 0
    assert sumAbstractIndex(sum(epsf(k) * vf(q, x), k), "i") == sum(epsf(i) * vf(q, x), i)
    # a free symbol with the standard name is not captured
    assert sumAbstractIndex(sum(vf(k, i), k), "i") == sum(vf(i1, i), i1)
    # the kind of an index is kept
    r = sumAbstractIndex(sum(number(c(kk), UP), kk), "i")
    (s,) = r.terms
    assert momentumindexQ(s[0].idx[0]) and s[0].idx[0].name == "i"
    assert sumAbstractIndex(x * number(c(1)), "i") == x * number(c(1))
    assert sumAbstractIndex([A, 3], "i") == [sumAbstractIndex(A, "i"), 3]
    with pytest.raises(TypeError):
        sumAbstractIndex(A, "i1")
    # naming the indices
    assert sumNameIndex(sumAbstractIndex(A, "i"), "i", [q]) == B
    assert sumNameIndex(sumAbstractIndex(e, "i"), "i", [q, k]) == sum(
        epsf(q) * vf(k) * c(CR, q, UP) * c(AN, k, UP), k, q)
    assert sumNameIndex(sumAbstractIndex(e, "i"), "i", ["k1", "k2"]) == sum(
        epsf(k1) * vf(k2) * c(CR, k1, UP) * c(AN, k2, UP), k1, k2)
    assert sumNameIndex(sumAbstractIndex(sum(epsf(k), k), "i"), "i", ["q"]) == sum(epsf(q), q)
    assert sumNameIndex(A, "i", [q]) == A
    with pytest.raises(ValueError):
        sumNameIndex(sum(vf(i, q) * number(c(i)), i), "i", [q])
    # lists
    assert sumThread([c(CR, k, UP), x * c(AN, k, UP), epsf(k)], k) == [
        sum(c(CR, k, UP), k), sum(x * c(AN, k, UP), k), sum(epsf(k), k)]
    assert sumThread(([number(c(k))], epsf(k)), k) == ([sum(number(c(k)), k)], sum(epsf(k), k))
    assert sumThread(sp.Matrix([[epsf(k), 1]]), k) == sp.Matrix([[sum(epsf(k), k), sum(1, k)]])
    assert sumThread(number(c(k)), k) == sum(number(c(k)), k)
    H = x * number(c(1)) + t * hop(c(1), c(2)) + A + 3 + t
    parts = sum2list(H)
    assert len(parts) == 8 and all(len(p.terms) == 1 for p in parts)
    assert sum(parts, Expr(0)) == H
    assert sum2list(x + t + 3) == list(sp.Add.make_args(x + t + 3)) and sum2list(x) == [x]
    assert sum2list(Expr(0)) == [0]


def test_separable_sums_and_kronecker_deltas(ns):
    c, k, q, k1, k2, x, y = (ns[n] for n in "c k q k1 k2 x y".split())
    epsf, vf = ns["epsf"], ns["vf"]
    # sums of products of factors with separate indices are products of sums
    e = sum(epsf(k) * vf(q), k, q)
    assert e == sum(epsf(k), k) * sum(vf(q), q) == FactorSeparableSumCustom(e)
    raw = ScalarSum._raw(epsf(k) * vf(q) * vf(k1, k2), (k, q, k1, k2))
    assert raw != e * sum(vf(k1, k2), k1, k2)
    assert FactorSeparableSumCustom(raw) == e * sum(vf(k1, k2), k1, k2)
    assert FactorSeparableSumCustom(raw * number(c(1))) == e * sum(vf(k1, k2), k1, k2) * number(c(1))
    assert FactorSeparableSumCustom([raw, x]) == [e * sum(vf(k1, k2), k1, k2), x]
    assert FactorSeparableSumCustom(sum(epsf(k) * number(c(q)), k, q)) == sum(epsf(k), k) * sum(number(c(q)), q)
    # Kronecker deltas
    e = sum(KroneckerDelta(k, q) * c(CR, k, UP) * c(AN, q, UP)
            + x * KroneckerDelta(k, q) * c(CR, q, DO) * c(AN, k, DO), k, q)
    assert sumCollectSimplifyKD(e) == sum(number(c(k), UP) + x * number(c(k), DO), k)
    th = sp.Heaviside
    assert FullSimplifyKD(KroneckerDelta(k, q) * th(k) * th(-q) + th(k) + th(-k)) == 1
    assert FullSimplifyKD(x * KroneckerDelta(k, q) ** 2 + y * KroneckerDelta(k, q)) == (x + y) * KroneckerDelta(k, q)
    assert FullSimplifyKD(th(k) ** 2 * number(c(1))) == th(k) * number(c(1))
