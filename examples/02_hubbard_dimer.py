# SPDX-License-Identifier: GPL-2.0-or-later
"""Spectrum of the Hubbard dimer (introductory).

    H = -t sum_s (c^dag_1s c_2s + h.c.) + U (n_1up n_1down + n_2up n_2down)

The Hamiltonian conserves the particle number and the total spin. In a
basis with good charge Q = N - 2 and spin S it decomposes into blocks of
dimension at most 3, which are diagonalised symbolically. The ground state
at half filling is the singlet with the energy

    E_0 = (U - sqrt(U^2 + 16 t^2))/2  ->  -4 t^2/U   for U >> t,

the superexchange energy of the Heisenberg model that describes the dimer
at large U (see 08_schrieffer_wolff.py).

Run with:  python examples/02_hubbard_dimer.py
"""

import numpy as np
import sympy as sp

from pysneg import *

c = snegfermionoperators("c")
t, U = snegpositiveconstants("t U")

sites = [c(1), c(2)]
H = -t * hop(c(1), c(2)) + U * (hubbard(c(1)) + hubbard(c(2)))

# Conserved quantities: particle number, S^z and S^2.
N = number(c(1)) + number(c(2))
Sx, Sy, Sz, S2 = manyspin(sites)
assert komutator(H, N) == 0 and komutator(H, Sz) == 0 and komutator(H, S2).expand() == 0

# Basis of the 16 states with good (Q, S); one state S_z = S per multiplet.
basis = qsbasisvc(sites)
print("subspaces (Q, S) and their dimensions:")
print("  ", [(qn, len(states)) for qn, states in basis])
assert sum((2 * qn[1] + 1) * len(states) for qn, states in basis) == 16

# Matrices and eigenvalues of H in each subspace.
spectrum = {}
for qn, m in makematricesbzvc(H, basis):
    spectrum[qn] = sorted(m.eigenvals(), key=lambda e: float(e.subs({t: 1, U: 4})))
    print(f"(Q, S) = {qn}:  H = {m.tolist()}")
    print(f"      eigenvalues {spectrum[qn]}")

root = sp.sqrt(U**2 + 16 * t**2)
assert spectrum[(0, 0)] == [(U - root) / 2, U, (U + root) / 2]     # singlets, N = 2
assert spectrum[(0, 1)] == [0]                                      # triplet
assert spectrum[(-1, sp.Rational(1, 2))] == [-t, t]                 # bonding, antibonding
assert spectrum[(1, sp.Rational(1, 2))] == [U - t, U + t]

# The ground state at half filling is the singlet; its energy for U >> t is
# the superexchange energy -4 t^2/U + 16 t^4/U^3.
E0 = spectrum[(0, 0)][0]
print("E_0 =", E0)
print("large-U expansion:", sp.series(E0, t, 0, 6))
assert sp.simplify(sp.series(E0, t, 0, 6).removeO() - (-4 * t**2 / U + 16 * t**4 / U**3)) == 0

# The singlet-triplet splitting defines the exchange coupling J = E_t - E_s.
J = -E0
assert sp.limit(J * U / t**2, U, sp.oo) == 4

# Numerical check in the full 16-dimensional Fock space: every eigenvalue of
# a (Q, S) block appears 2S + 1 times.
full = matrixrepresentationvc(H, nonebasisvc(sites)[0][1])
values = {t: 1, U: 4}
numeric = np.linalg.eigvalsh(np.array(full.subs(values).tolist(), dtype=float))
blocks = sorted(float(e.subs(values)) for qn, es in spectrum.items()
                for e in es for _ in range(int(2 * qn[1] + 1)))
print("spectrum for t = 1, U = 4:", np.round(numeric, 4))
assert np.allclose(numeric, blocks)
