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
