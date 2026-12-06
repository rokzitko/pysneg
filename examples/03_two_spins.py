# SPDX-License-Identifier: GPL-2.0-or-later
"""Algebra of two spins (introductory).

Spin operators S(site, component) of a declared size s obey

    [S^a_i, S^b_j] = i delta_ij eps_abc S^c_i,     S_i . S_i = s(s+1),

and products on one site are reduced automatically. For two spins 1/2 the
script derives the identities

    (S_1 . S_2)^2 = 3/16 - (1/2) S_1 . S_2,
    P_12 = 1/2 + 2 S_1 . S_2      (exchange of the two spins),
    (S_1 + S_2)^2 = 3/2 + 2 S_1 . S_2,

and the spectrum of the Heisenberg dimer H = J S_1 . S_2: the singlet at
-3J/4 and the triplet at J/4. The same spectrum follows for the spins of
two singly occupied fermionic orbitals.

Run with:  python examples/03_two_spins.py
"""

import sympy as sp
from sympy import Rational

from pysneg import *

S = snegspinoperators("S", size=Rational(1, 2))
J = snegrealconstants("J")
x, y, z, p, m = SPININDEXx, SPININDEXy, SPININDEXz, SPININDEXp, SPININDEXm

# --- one spin 1/2 -----------------------------------------------------------
print("S^x S^y          =", S(1, x) * S(1, y))                # (i/2) S^z
assert S(1, x) * S(1, y) == sp.I / 2 * S(1, z)
assert komutator(S(1, x), S(1, y)) == sp.I * S(1, z)
assert komutator(S(1, z), S(1, p)) == S(1, p)
assert S(1, z) * S(1, z) == Rational(1, 4)                     # (S^z)^2 = 1/4
assert spinspin(S(1), S(1)) == Rational(3, 4)                  # s(s+1)
assert komutator(S(1, x), S(2, y)) == 0                        # different sites

# --- two spins --------------------------------------------------------------
SS = spinspin(S(1), S(2))
print("S_1 . S_2        =", SS)
# spincomponents converts between the components (x, y, z) and (z, +, -).
assert spincomponents(SS, "ZPM") == (S(1, z) * S(2, z)
                                     + (S(1, p) * S(2, m) + S(1, m) * S(2, p)) / 2)

# (S_1.S_2)^2 = 3/16 - (1/2) S_1.S_2: the eigenvalues are 1/4 and -3/4.
assert SS * SS == Rational(3, 16) - SS / 2

# Projectors on the singlet and on the triplet.
Ps = Rational(1, 4) - SS
Pt = Rational(3, 4) + SS
assert Ps * Ps == Ps and Pt * Pt == Pt and Ps * Pt == 0 and Ps + Pt == 1

# The exchange operator P_12 = 1/2 + 2 S_1.S_2 swaps the two spins.
P12 = Rational(1, 2) + 2 * SS
assert P12 * P12 == 1
assert all(P12 * S(1, a) * P12 == S(2, a) for a in (x, y, z))

# Total spin: (S_1 + S_2)^2 = 3/2 + 2 S_1.S_2, conserved by the exchange.
total = [S(1, a) + S(2, a) for a in (x, y, z)]
S2 = sum(s * s for s in total)
assert S2 == Rational(3, 2) + 2 * SS
assert all(komutator(SS, s) == 0 for s in total)

# The precession of S_1 in the exchange field of S_2:
# dS_1/dt = i [H, S_1] = J S_2 x S_1 for H = J S_1.S_2.
torque = sp.I * komutator(J * SS, S(1, z))
print("dS^z_1/dt        =", spincomponents(torque, "XYZ"))
assert spincomponents(torque, "XYZ") == J * (S(2, x) * S(1, y) - S(2, y) * S(1, x))

# --- spectrum of the Heisenberg dimer ---------------------------------------
# Blocks of H for each value of the total S^z.
print("H = J S_1.S_2 in the sectors of S^z:")
levels = []
for (sz,), mat in spinclustermatrices(J * SS, [S(1), S(2)]):
    print(f"   S^z = {sz}: {mat.tolist()}, eigenvalues {sorted(mat.eigenvals(), key=str)}")
    levels += [e for e, mult in mat.eigenvals().items() for _ in range(mult)]
assert sorted(levels, key=str) == sorted([-3 * J / 4, J / 4, J / 4, J / 4], key=str)

# --- spin 1 -----------------------------------------------------------------
# For two spins 1, S_1.S_2 = (S_tot(S_tot+1) - 4)/2 = -2, -1, 1.
T = snegspinoperators("T", size=1)
assert spinspin(T(1), T(1)) == 2
assert pow(T(1, z), 3) == T(1, z)
values = set()
for qn, mat in spinclustermatrices(spinspin(T(1), T(2)), [T(1), T(2)]):
    values |= set(mat.eigenvals())
print("spin 1: eigenvalues of S_1.S_2 =", sorted(values))
assert values == {-2, -1, 1}

# --- the same algebra with fermions -----------------------------------------
# The spin operators of an orbital, S = (1/2) c^dag sigma c, act as a spin
# 1/2 on the singly occupied states. On two singly occupied orbitals the
# exchange has the same singlet and triplet energies.
c = snegfermionoperators("c")
makebasis([c(1), c(2)])
ud, du = vc(1, 0, 0, 1), vc(0, 1, 1, 0)        # |up, down>, |down, up>
singlet = (ud - du) / sp.sqrt(2)
triplet = (ud + du) / sp.sqrt(2)
Hf = spinspin(c(1), c(2))
assert ap(Hf, singlet) == -Rational(3, 4) * singlet
assert ap(Hf, triplet) == Rational(1, 4) * triplet
assert ap(Hf, vc(1, 0, 1, 0)) == Rational(1, 4) * vc(1, 0, 1, 0)
print("fermions: S_1.S_2 |singlet> =", ap(Hf, singlet))
