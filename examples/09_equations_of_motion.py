# SPDX-License-Identifier: GPL-2.0-or-later
"""Equations of motion for Green's functions (advanced).

The retarded Green's function in the notation of Zubarev,
G_AB(z) = <<A; B>>_z, obeys

    z <<A; B>> = <[A, B]_eta> + <<[A, H]; B>>,

with the anticommutator (eta = +1) for fermionic A. Commuting A repeatedly
with H generates operators O_i; if they close under the commutator,
[O_i, H] = sum_j M_ij O_j, the Green's function is

    G_AB(z) = a . (z - M)^(-1) . N,     N_i = <[O_i, B]_eta>,

exact for the given expectation values N_i. `eomclosure` finds the O_i and
M, and `greensfunction` solves the equations. Three cases:

1. the Hubbard atom, where two operators suffice (Hubbard 1963);
2. a resonant level coupled to a bath orbital (no interaction): the
   self-energy is the hybridisation function V^2/(z - eps_c);
3. the Hubbard dimer, where 22 operators are generated; the result is
   compared with the Lehmann representation from exact diagonalisation.

References: D. N. Zubarev, Sov. Phys. Usp. 3, 320 (1960); J. Hubbard,
Proc. R. Soc. A 276, 238 (1963).

Run with:  python examples/09_equations_of_motion.py
"""

import numpy as np
import sympy as sp

from pysneg import *

d, c = snegfermionoperators("d c")
eps, epsc, U, V, t = snegrealconstants("epsilon epsilon_c U V t")
z = snegcomplexconstants("z")

# --- 1. Hubbard atom ---------------------------------------------------------------
H = eps * number(d()) + U * hubbard(d())
ops, M, a = eomclosure(d(AN, UP), H)
print("Hubbard atom: operators", ops)
print("              M =", M.tolist())
# [d_up, H] = eps d_up + U n_down d_up,  [n_down d_up, H] = (eps + U) n_down d_up
assert ops == [d(AN, UP), number(d(), DO) * d(AN, UP)]
assert M == sp.Matrix([[eps, U], [0, eps + U]])
for o, row in zip(ops, M.tolist()):
    assert komutator(o, H) == sum(m * x for m, x in zip(row, ops))

G = greensfunction(d(AN, UP), d(CR, UP), H, z)
n = avg(number(d(), DO))                    # <n_down>, kept as a symbol
print("              G(z) =", sp.factor(G))
# Two poles, at eps and eps + U, with the weights 1 - <n_down> and <n_down>.
assert sp.simplify(G - (1 - n) / (z - eps) - n / (z - eps - U)) == 0

# Spectral moments <{L^k d, d^dag}>, L A = [A, H]: the moments of the two
# delta peaks.
moments = spectralmoments(d(AN, UP), d(CR, UP), H, 2)
print("              moments:", moments)
for j, mj in enumerate(moments):
    assert sp.expand(mj - ((1 - n) * eps**j + n * (eps + U)**j)) == 0

# Thermal averages by exact diagonalisation: <n_down> at temperature T.
values = {eps: -0.5, U: 2.0}
T = 0.5
Hn = H.subs(values)
Gn = greensfunction(d(AN, UP), d(CR, UP), Hn, z,
                    average=lambda x: thermalaverage(x, Hn, [d()], T))
print("              eps = -0.5, U = 2, T = 0.5:  G(z) =", Gn)
nd = thermalaverage(number(d(), DO), Hn, [d()], T)
poles = lehmann(d(AN, UP), d(CR, UP), Hn, [d()], T)
assert len(poles) == 2
assert abs(poles[0][0] + 0.5) < 1e-12 and abs(poles[0][1] - (1 - nd)) < 1e-12
assert abs(poles[1][0] - 1.5) < 1e-12 and abs(poles[1][1] - nd) < 1e-12
# The same value follows from replacing the symbol <n_down> in G.
Gsub = replaceavg(G.subs(values), lambda x: thermalaverage(x, Hn, [d()], T))
assert abs(complex((Gsub - Gn).subs(z, 0.3 + 0.2j))) < 1e-12

# --- 2. resonant level --------------------------------------------------------------
f, g = snegspinlessfermionoperators("f g")
H = eps * number(f()) + epsc * number(g()) + V * hop(f(), g())
ops, M, a = eomclosure(f(AN), H)
print("\nresonant level: operators", ops, "  M =", M.tolist())
G = greensfunction(f(AN), f(CR), H, z)
# G(z) = 1/(z - eps - Delta(z)) with the hybridisation function
# Delta(z) = V^2/(z - eps_c). For a quadratic Hamiltonian no expectation
# values enter.
assert sp.simplify(G - 1 / (z - eps - V**2 / (z - epsc))) == 0
assert not G.atoms(sp.Symbol) - {z, eps, epsc, V}
print("                G(z) =", sp.simplify(G))
# The off-diagonal function <<g; f^dag>> = V/((z - eps)(z - eps_c) - V^2).
Ggf = greensfunction(g(AN), f(CR), H, z)
assert sp.simplify(Ggf - V / ((z - eps) * (z - epsc) - V**2)) == 0

# --- 3. Hubbard dimer ----------------------------------------------------------------
# At half filling (chemical potential U/2) the equations for c_1,up close
# after 22 operators. The 22 expectation values N_i are thermal averages.
sites = [c(1), c(2)]
H = (-t * hop(c(1), c(2)) + U * (hubbard(c(1)) + hubbard(c(2)))
     - U / 2 * (number(c(1)) + number(c(2))))
ops, M, a = eomclosure(c(AN, 1, UP), H)
print(f"\nHubbard dimer: {len(ops)} operators, for example {ops[5]}")
assert len(ops) == 22

Hn = H.subs({t: 1.0, U: 4.0})
T = 0.3
Gn = greensfunction(c(AN, 1, UP), c(CR, 1, UP), Hn, z,
                    average=lambda x: thermalaverage(x, Hn, sites, T))
poles = lehmann(c(AN, 1, UP), c(CR, 1, UP), Hn, sites, T)
print("   poles and weights (Lehmann):")
for omega, weight in poles:
    print(f"      omega = {omega:+.6f}   w = {weight:.6f}")
# Compare the two results away from the real axis.
for z0 in (0.3 + 0.2j, -1.5 + 0.05j, 2j):
    eom = complex(Gn.subs(z, z0))
    exact = sum(weight / (z0 - omega) for omega, weight in poles)
    assert abs(eom - exact) < 1e-6
    print(f"   G({z0}) = {eom:.6f}")
# Particle-hole symmetry: the poles come in pairs +-omega with equal weights.
assert all(abs(o1 + o2) < 1e-9 and abs(w1 - w2) < 1e-6
           for (o1, w1), (o2, w2) in zip(poles, reversed(poles)))
# The poles of the equation-of-motion result are the eigenvalues of M.
eigenvalues = np.linalg.eigvals(np.array(M.subs({t: 1.0, U: 4.0}).tolist(), dtype=float))
assert all(np.min(np.abs(eigenvalues - omega)) < 1e-8 for omega, weight in poles)
