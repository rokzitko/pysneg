# SPDX-License-Identifier: GPL-2.0-or-later
"""BCS mean-field theory (intermediate).

Reduced BCS Hamiltonian for n doubly degenerate levels xi_j (measured from
the chemical potential) with a pairing interaction of strength g:

    H = sum_j xi_j n_j - g sum_ij c^dag_i,up c^dag_i,down c_j,down c_j,up

The decoupling in the pairing channel replaces the interaction by a
pairing field, Delta = g sum_j <c_j,down c_j,up>,

    H_mf = sum_j [xi_j n_j - Delta (c^dag_j,up c^dag_j,down + h.c.)] + Delta^2/g,

with the quasiparticle energies E_j = sqrt(xi_j^2 + Delta^2) and the gap
equation

    1 = g sum_j tanh(E_j/2T)/(2 E_j).

The script

1. diagonalises one level symbolically (Bogoliubov transformation);
2. derives H_mf with `meanfield` and solves it self-consistently with
   `meanfieldsolve` for 12 levels, compared with the gap equation;
3. follows the gap to the critical temperature.

References: J. Bardeen, L. N. Cooper and J. R. Schrieffer, Phys. Rev. 108,
1175 (1957); M. Tinkham, Introduction to Superconductivity, ch. 3.

Run with:  python examples/06_bcs_mean_field.py
"""

import numpy as np
import sympy as sp

from pysneg import *

c = snegfermionoperators("c")

# --- 1. one level: Bogoliubov transformation ---------------------------------
xi = snegrealconstants("xi")
Delta = snegpositiveconstants("Delta")
H1 = xi * number(c()) - Delta * bcs(c())       # bcs: c^dag_up c^dag_down + h.c.
energies, T, Egs = bogoliubov(H1, [c()])
E = sp.sqrt(xi**2 + Delta**2)
print("quasiparticle energies:", energies)
print("ground-state energy:   ", Egs)
assert energies == [E, E] and sp.simplify(Egs - (xi - E)) == 0

# Anomalous average and occupation in the ground state:
# <c_down c_up> = Delta/2E,  <n_up> = v^2 = (1 - xi/E)/2.
F, n_up = gaussianaverage([c(AN, DO) * c(AN, UP), number(c(), UP)], H1, [c()], 0)
assert sp.simplify(F - Delta / (2 * E)) == 0
assert sp.simplify(n_up - (1 - xi / E) / 2) == 0
print("<c_down c_up> =", sp.simplify(F), "   <n_up> =", sp.simplify(n_up))

# --- 2. self-consistent solution for n levels ---------------------------------
n = 12
g = 1 / 12
levels = [-1 + (2 * j - 1) / n for j in range(1, n + 1)]     # band from -1 to 1
orbitals = [c(j) for j in range(1, n + 1)]


def pair(j):
    """Pair creation operator c^dag_j,up c^dag_j,down."""
    return c(CR, j, UP) * c(CR, j, DO)


gs = snegpositiveconstants("g")
H = (sum(x * number(c(j)) for j, x in enumerate(levels, 1))
     - gs * sum(pair(i) * conj(pair(j)) for i in range(1, n + 1) for j in range(1, n + 1)))
Hmf = meanfield(H, "Pairing")

# H_mf has the form given above, with the pairing field
# D = g sum_j <c_j,down c_j,up> and its conjugate as avg symbols.
D = gs * sum(avg(conj(pair(j))) for j in range(1, n + 1))
Dbar = gs * sum(avg(pair(j)) for j in range(1, n + 1))
expected = (sum(x * number(c(j)) for j, x in enumerate(levels, 1))
            - sum(D * pair(j) + Dbar * conj(pair(j)) for j in range(1, n + 1)) + D * Dbar / gs)
assert (Hmf - expected).expand().is_zero
print(f"\nH_mf: {len(H.terms)} operator strings in H, {len(Hmf.terms)} in H_mf")
Hmf = Hmf.subs(gs, g)


def anomalous(j):
    return avg(c(AN, j, DO) * c(AN, j, UP))


def solve(temperature):
    """Gap from meanfieldsolve. A nonzero initial pairing amplitude is
    needed: the normal state is also a solution of the equations."""
    init = {}
    for j in range(1, n + 1):
        init[anomalous(j)] = 0.3
        init[avg(c(CR, j, DO) * c(CR, j, UP))] = -0.3       # -<c_down c_up>*
    r = meanfieldsolve(Hmf, orbitals, init, temperature=temperature, mixing=1.0,
                       tol=1e-11, maxiter=5000)
    assert r["Converged"]
    return g * sum(r["Averages"][anomalous(j)] for j in range(1, n + 1)).real, r


def gap_equation(temperature):
    """Gap from the BCS gap equation, by iteration."""
    x = np.array(levels)
    d = 0.3
    for _ in range(100000):
        e = np.sqrt(x**2 + d**2)
        new = g * np.sum(d / (2 * e) * (np.tanh(e / (2 * temperature)) if temperature else 1))
        if abs(new - d) < 1e-14:
            break
        d = new
    return d


gap0, r = solve(0)
print(f"\n{n} levels, g = {g:.4f}:  Delta(T=0) = {gap0:.6f}"
      f"   (gap equation {gap_equation(0):.6f}, {r['Iterations']} iterations)")
assert abs(gap0 - gap_equation(0)) < 1e-8
# The quasiparticle energies are E_j = sqrt(xi_j^2 + Delta^2), twice each.
Ej = np.sqrt(np.array(levels)**2 + gap0**2)
assert np.allclose(np.sort(r["QuasiparticleEnergies"]), np.sort(np.repeat(Ej, 2)), atol=1e-8)
# Condensation energy: <H_mf> = sum_j (xi_j - E_j) + Delta^2/g lies below the
# energy 2 sum_{xi<0} xi of the normal state.
Emf = np.sum(np.array(levels) - Ej) + gap0**2 / g
Enormal = 2 * sum(x for x in levels if x < 0)
print(f"energy {r['Energy']:.6f}, normal state {Enormal:.6f}")
assert abs(r["Energy"] - Emf) < 1e-8 and r["Energy"] < Enormal
# For a continuous band of half-width W = 1 with the density of states
# N(0) = n/2W per spin, Delta = W/sinh(1/lambda) with lambda = g N(0).
lam = g * n / 2
print(f"continuum estimate W/sinh(1/lambda) = {1 / np.sinh(1 / lam):.4f}")
assert abs(gap0 - 1 / np.sinh(1 / lam)) < 0.02

# --- 3. temperature dependence ---------------------------------------------------
print("\n    T     Delta(T)   gap equation")
for temperature in [0.08, 0.12, 0.14]:
    gap, _ = solve(temperature)
    reference = gap_equation(temperature)
    print(f"  {temperature:.2f}   {gap:.6f}   {reference:.6f}")
    assert abs(gap - reference) < 1e-6

# Critical temperature from the linearised gap equation
# 1 = g sum_j tanh(xi_j/2T_c)/(2 xi_j), by bisection.
lo, hi = 0.05, 0.5
for _ in range(60):
    mid = (lo + hi) / 2
    x = np.array(levels)
    if g * np.sum(np.tanh(x / (2 * mid)) / (2 * x)) > 1:
        lo = mid
    else:
        hi = mid
Tc = (lo + hi) / 2
print(f"\nT_c = {Tc:.4f},   2 Delta(0)/T_c = {2 * gap0 / Tc:.3f}   (weak coupling: 3.528)")
assert abs(2 * gap0 / Tc - 3.528) < 0.2
# Above T_c the iteration converges to the normal state.
assert solve(1.3 * Tc)[0] < 1e-8 and solve(0.9 * Tc)[0] > 0.05
