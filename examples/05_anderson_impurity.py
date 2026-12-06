# SPDX-License-Identifier: GPL-2.0-or-later
"""Anderson impurity coupled to one bath orbital (intermediate).

    H = eps n_d + U n_d,up n_d,down + V sum_s (d^dag_s c_s + h.c.)

The impurity level d hybridises with a single conduction orbital c at the
Fermi level. The model is the smallest one that shows the formation of a
local moment (U >> V) and its screening into a singlet at low temperature.
At the particle-hole symmetric point eps = -U/2 the ground state is the
two-electron singlet with the energy

    E_0 = -U/4 - sqrt(U^2 + 64 V^2)/4.

The script computes, by exact diagonalisation in the 16-dimensional Fock
space,

- thermal averages: occupancy, double occupancy, local moment <S_z^2> and
  the spin correlation <S_d . S_c> as functions of the temperature;
- the Lehmann representation of the impurity Green's function
  <<d_up; d^dag_up>>_z = sum_j w_j/(z - omega_j), with its sum rules.

Units: U = 2 (so that the atomic levels are at -1 and +1), k_B = 1.

Run with:  python examples/05_anderson_impurity.py
"""

import math

from pysneg import *

d, c = snegfermionoperators("d c")
eps, U, V = snegrealconstants("epsilon U V")

H = eps * number(d()) + U * hubbard(d()) + V * hop(d(), c())
orbitals = [d(), c()]
params = {U: 2.0, eps: -1.0, V: 0.3}
Hn = H.subs(params)


def average(x, T):
    return thermalaverage(x, Hn, orbitals, T)


# --- ground state -------------------------------------------------------------
E0 = average(Hn, 0)
exact = -params[U] / 4 - math.sqrt(params[U]**2 + 64 * params[V]**2) / 4
print(f"ground-state energy {E0:.6f}   (exact singlet energy {exact:.6f})")
assert abs(E0 - exact) < 1e-12
# The ground state is a singlet of the total spin with two electrons.
S2 = manyspin(orbitals)[3]
assert abs(average(S2, 0)) < 1e-12
assert abs(average(number(d()) + number(c()), 0) - 2) < 1e-12

# --- thermal averages -----------------------------------------------------------
# Local moment: <S_z^2> = (<n> - 2 <n_up n_down>)/4, equal to 1/4 for a free
# spin 1/2 and to 1/8 for an uncorrelated half-filled level.
print("\n     T      <n_d>   <n_up n_do>   <S_z^2>   <S_d.S_c>")
rows = []
for T in [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 50.0]:
    n = average(number(d()), T)
    docc = average(hubbard(d()), T)
    sz2 = average(spinz(d()) * spinz(d()), T)
    sdsc = average(spinspin(d(), c()), T)
    rows.append((T, n, docc, sz2, sdsc))
    print(f"{T:7.2f}   {n:.4f}     {docc:.4f}      {sz2:.4f}    {sdsc:+.4f}")
    assert abs(n - 1) < 1e-10                         # particle-hole symmetry
    assert abs(sz2 - (n - 2 * docc) / 4) < 1e-12

# At T = 0 the impurity spin is bound into a singlet with the bath electron;
# the spin correlation approaches -3/4 for V << U.
assert -0.75 < rows[0][4] < -0.6
# At high temperature all four impurity states are equally probable.
assert abs(rows[-1][2] - 0.25) < 0.01 and abs(rows[-1][3] - 0.125) < 0.01
# The local moment is largest at intermediate temperatures, V^2/U << T << U.
assert max(r[3] for r in rows) > rows[0][3] and max(r[3] for r in rows) > rows[-1][3]

# --- spectral function of the impurity --------------------------------------------
# Poles omega_j and weights w_j of <<d_up; d^dag_up>> at low temperature.
T = 0.02
poles = lehmann(d(AN, UP), d(CR, UP), Hn, orbitals, T)
print(f"\nimpurity spectral function at T = {T}:")
for omega, w in poles:
    if w > 1e-6:
        print(f"   omega = {omega:+.4f}   weight = {w:.4f}")

# Sum rules: the weights add up to <{d, d^dag}> = 1, and the first moment is
# <{[d, H], d^dag}> = eps + U <n_down>. lehmann omits transitions with
# weights below its tolerance of 1e-9, hence the tolerance of the checks.
m0 = sum(w for omega, w in poles)
m1 = sum(w * omega for omega, w in poles)
assert abs(m0 - 1) < 1e-7
assert abs(m1 - (params[eps] + params[U] * average(number(d(), DO), T))) < 1e-7
# The same moments from the nested commutators, with thermal averages.
moments = spectralmoments(d(AN, UP), d(CR, UP), Hn, 3, average=lambda x: average(x, T))
for j, mj in enumerate(moments):
    assert abs(mj - sum(w * omega**j for omega, w in poles)) < 1e-7
print("spectral moments 0..3:", [round(float(mj), 6) for mj in moments])

# Particle-hole symmetry: the spectral function is even in omega.
for omega, w in poles:
    partner = [w2 for omega2, w2 in poles if abs(omega + omega2) < 1e-8]
    assert w < 1e-6 or (partner and abs(partner[0] - w) < 1e-6)

# The second moment is eps^2 + (2 eps U + U^2) <n_down> + V^2 = U^2/4 + V^2.
assert abs(moments[2] - (params[U]**2 / 4 + params[V]**2)) < 1e-9

# The peaks near -U/2 and +U/2 are the atomic levels eps and eps + U shifted
# by the hybridisation. The peaks at low energy are the transitions from the
# singlet ground state to the lowest states with one and with three
# electrons, at omega = -+(E_1 - E_0) with E_1 = eps/2 - sqrt(eps^2/4 + V^2).
E1 = params[eps] / 2 - math.sqrt(params[eps]**2 / 4 + params[V]**2)
low = min(omega for omega, w in poles if omega > 0 and w > 0.01)
print(f"lowest excitation energy {low:.4f}   (E_1 - E_0 = {E1 - E0:.4f})")
assert abs(low - (E1 - E0)) < 1e-9
high = sum(w for omega, w in poles if abs(omega) > 1)
print(f"weight of the peaks near -U/2 and +U/2: {high:.4f}")
assert 0.5 < high < 0.7
