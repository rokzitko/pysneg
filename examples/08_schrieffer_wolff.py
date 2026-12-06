# SPDX-License-Identifier: GPL-2.0-or-later
"""Schrieffer-Wolff transformation: Kondo, Heisenberg and t-J models (advanced).

For H = H_0 + V and a projector P that commutes with H_0, the canonical
transformation exp(S) H exp(-S) with an anti-Hermitian generator S
eliminates the coupling between P and Q = 1 - P order by order in V.
`schriefferwolff(H0, V, P, n)` returns the contributions of order 0, ..., n
to the effective Hamiltonian in P; the second-order term is

    H_eff^(2) = (1/2) P [S_1, V] P,     [H_0, S_1] = V (the P-Q part of V).

Three applications:

1. Anderson impurity -> Kondo model. For a singly occupied impurity level
   hybridised with a conduction orbital,
       H_eff^(2) = J S_d . s_c + K n_c + const,
       J = 2 V^2 [1/(eps_c - eps) + 1/(eps + U - eps_c)].
2. Hubbard dimer at half filling -> Heisenberg exchange to fourth order,
       J = 4 t^2/U - 16 t^4/U^3,
   compared with the exact singlet energy.
3. Hubbard chain -> t-J model. With the local projector that excludes
   doubly occupied sites, the second order contains the exchange
   J (S_i . S_j - n_i n_j/4), J = 4 t^2/U, and the three-site
   (correlated hopping) terms. The spectrum of the result on a ring of four
   sites is compared with that of the Hubbard model.

References: J. R. Schrieffer and P. A. Wolff, Phys. Rev. 149, 491 (1966);
A. H. MacDonald, S. M. Girvin and D. Yoshioka, Phys. Rev. B 37, 9753
(1988); S. Bravyi, D. P. DiVincenzo and D. Loss, Ann. Phys. 326, 2793
(2011).

Run with:  python examples/08_schrieffer_wolff.py
"""

import numpy as np
import sympy as sp
from sympy import Rational

from pysneg import *

c, d = snegfermionoperators("c d")
t, U, V, eps, epsc = snegrealconstants("t U V epsilon epsilon_c")

# --- 1. Anderson impurity -> Kondo exchange ----------------------------------------
H0 = eps * number(d()) + U * hubbard(d()) + epsc * number(c())
Pd = projector1(d())                       # singly occupied impurity
h = schriefferwolff(H0, V * hop(d(), c()), Pd, 2)
assert h[0] == Pd * H0 * Pd and h[1] == 0  # no first-order term

J = 2 * V**2 * (1 / (epsc - eps) + 1 / (eps + U - epsc))
K = V**2 / 2 * (1 / (epsc - eps) - 1 / (eps + U - epsc))
kondo = Pd * (J * spinspin(d(), c()) + K * number(c()) - V**2 / (epsc - eps))
assert (h[2] - kondo).simplify() == 0
print("Kondo exchange       J =", sp.factor(J))
print("potential scattering K =", sp.factor(K))
# At the particle-hole symmetric point J = 8 V^2/U and K = 0.
symmetric = {eps: -U / 2, epsc: 0}
assert sp.simplify(J.subs(symmetric) - 8 * V**2 / U) == 0 and sp.simplify(K.subs(symmetric)) == 0
# J is antiferromagnetic if the conduction level lies between the two
# impurity levels eps and eps + U.
assert J.subs({eps: -1, U: 3, epsc: 0, V: 1}) > 0

# The generator S_1 solves [H_0, S_1] = V_PQ + V_QP and is anti-Hermitian.
h, (S1,) = schriefferwolff(H0, V * hop(d(), c()), Pd, 1, generator=True)
Vh = V * hop(d(), c())
assert (komutator(H0, S1) - (Vh - Pd * Vh * Pd - (1 - Pd) * Vh * (1 - Pd))).simplify() == 0
assert (conj(S1) + S1).simplify() == 0
print("generator S_1 has", len(S1.terms), "operator strings")

# --- 2. Hubbard dimer -> Heisenberg exchange to fourth order ------------------------
H0 = U * (hubbard(c(1)) + hubbard(c(2)))
P = projector1(c(1)) * projector1(c(2))    # one electron on each site
h = schriefferwolff(H0, -t * hop(c(1), c(2)), P, 4)
heisenberg = P * (spinspin(c(1), c(2)) - Rational(1, 4))
assert h[1] == 0 and h[3] == 0
assert (h[2] - 4 * t**2 / U * heisenberg).simplify() == 0
assert (h[4] + 16 * t**4 / U**3 * heisenberg).simplify() == 0
print("\ndimer: H_eff = J (S_1.S_2 - 1/4),  J = 4 t^2/U - 16 t^4/U^3")
# The singlet has S_1.S_2 - 1/4 = -1, so E_singlet = -J; the exact energy is
# (U - sqrt(U^2 + 16 t^2))/2 = -4 t^2/U + 16 t^4/U^3 - ...
tp, Up = sp.symbols("t U", positive=True)
exact = sp.series((Up - sp.sqrt(Up**2 + 16 * tp**2)) / 2, tp, 0, 6).removeO()
assert sp.simplify(exact - (-4 * tp**2 / Up + 16 * tp**4 / Up**3)) == 0

# --- 3. Hubbard chain -> t-J model ----------------------------------------------------
# Translation-invariant form: sums over the lattice index R, and the
# projector given as a rule (family, local projector).
Ns = snegpositiveconstants("N_s")
R = sneglatticeindexes("R", Ns)
H0 = U * sum(hubbard(c(R)), R)
hopping = -t * sum(hop(c(R), c(R + 1)), R)


def nodouble(o):
    """Local projector on the states without double occupancy."""
    return 1 - hubbard(o)


h = schriefferwolff(H0, hopping, (c, nodouble), 2)
print(f"\nt-J model: {len(h[1].terms)} strings in first order, {len(h[2].terms)} in second order")
# First order: the hopping between sites that are not doubly occupied.
projected = sum(nodouble(c(R)) * nodouble(c(R + 1)) * hop(c(R), c(R + 1)) * nodouble(c(R))
                * nodouble(c(R + 1)), R)
assert sumSimplify(h[1] + t * projected) == 0
# Second order: exchange plus three-site terms.
exchange = sum(nodouble(c(R)) * nodouble(c(R + 1))
               * (spinspin(c(R), c(R + 1)) - chargecharge(c(R), c(R + 1)) / 4), R)
threesite = sumSimplify(h[2] - 4 * t**2 / U * exchange)
print(f"   second order = J sum (S.S - n n/4) + three-site terms ({len(threesite.terms)} strings)")
assert len(threesite.terms) > 0

# Comparison with the Hubbard model on a ring of L = 4 sites, for N = 2, 3
# and 4 electrons. sumCluster writes the lattice sums on the ring; the
# matrices are restricted to the states without doubly occupied sites.
L = 4
sites = [c(n) for n in range(L)]
Heff = sum(sumCluster(x, [L]) for x in h[1:])
Hub = clusterhop(-t, c, c, 1, [L]) + U * sum(hubbard(s) for s in sites)
double = np.real(np.diag(fockmatrix(sum(hubbard(s) for s in sites), sites)))
count = np.real(np.diag(fockmatrix(sum(number(s) for s in sites), sites)))


def errors(Uvalue):
    """Largest difference between the levels of the t-J model and the
    lowest levels of the Hubbard model, for N = 2, 3, 4."""
    values = {t: 1.0, U: Uvalue}
    A = fockmatrix(Hub, sites, subs=values)
    B = fockmatrix(Heff, sites, subs=values)
    out = []
    for N in (2, 3, 4):
        sector = np.where(np.abs(count - N) < 0.5)[0]
        lower = np.where((np.abs(count - N) < 0.5) & (double < 0.5))[0]
        etj = np.linalg.eigvalsh(B[np.ix_(lower, lower)])
        ehub = np.linalg.eigvalsh(A[np.ix_(sector, sector)])[:len(lower)]
        out.append(float(np.max(np.abs(etj - ehub))))
    return out


# The three-site terms move an electron by two sites; they vanish in the
# subspace with one electron on every site (half filling).
half = np.where((np.abs(count - L) < 0.5) & (double < 0.5))[0]
T3 = fockmatrix(sumCluster(threesite, [L]), sites, subs={t: 1.0, U: 1.0})
assert np.allclose(T3[np.ix_(half, half)], 0)
assert not np.allclose(T3, 0)

print("   ring of 4 sites, t = 1: largest error of the t-J levels")
print("      U       N = 2      N = 3      N = 4")
table = {Uvalue: errors(Uvalue) for Uvalue in (40.0, 80.0, 160.0)}
for Uvalue, row in table.items():
    print(f"   {Uvalue:6.0f}   " + "   ".join(f"{x:.2e}" for x in row))
# The neglected terms are of order t^3/U^2 away from half filling and of
# order t^4/U^3 at half filling (N = 4).
for N, power in ((0, 2), (1, 2), (2, 3)):
    ratio = table[80.0][N] / table[160.0][N]
    assert abs(ratio - 2**power) < 0.1 * 2**power
