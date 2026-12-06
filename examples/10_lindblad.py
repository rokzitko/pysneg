# SPDX-License-Identifier: GPL-2.0-or-later
"""Open systems: the Lindblad master equation (advanced).

    d rho/dt = -i [H, rho] + sum_k gamma_k (L_k rho L_k^dag
                                             - (1/2) {L_k^dag L_k, rho})

For an observable A the adjoint equation gives d<A>/dt = <L^+(A)>, and
`lindbladadjoint(A, H, jumps)` evaluates L^+(A) for the jump operators
jumps = [(gamma_k, L_k), ...]. `lindbladclosure` generates the closed set of
equations d<O_i>/dt = sum_j M_ij <O_j>, and `lindbladmatrix` the matrix of
the superoperator acting on the density matrix. Three problems:

1. a fermionic level that exchanges particles with a reservoir: relaxation
   to the Fermi function for rates that obey detailed balance;
2. a damped harmonic oscillator in a thermal bath;
3. transport through two coupled levels between a source and a drain at
   large bias, with the stationary current

       I = 4 t^2 g_L g_R (g_L + g_R)
           / [(g_L + g_R)^2 (4 t^2 + g_L g_R) + 4 eps^2 g_L g_R],

   compared with the stationary state of the Lindblad superoperator.

References: G. Lindblad, Commun. Math. Phys. 48, 119 (1976); H.-P. Breuer
and F. Petruccione, The Theory of Open Quantum Systems (2002), ch. 3;
for the related problem of two levels with Coulomb blockade, T. H. Stoof and
Yu. V. Nazarov, Phys. Rev. B 53, 1050 (1996).

Run with:  python examples/10_lindblad.py
"""

import numpy as np
import sympy as sp

from pysneg import *

f = snegspinlessfermionoperators("f")
a = snegbosonoperators("a")
eps, t, omega = snegrealconstants("epsilon t omega")
g_in, g_out, g_L, g_R, gamma, nbar = snegpositiveconstants(
    "gamma_in gamma_out gamma_L gamma_R gamma nbar")
time = sp.Symbol("t_", positive=True)


def stationary(ops, M):
    """Stationary expectation values <O_i> of the closed equations; the
    identity is one of the operators and has the value 1."""
    one = ops.index(1)
    x = sp.symbols(f"x0:{len(ops)}")
    equations = [sum(M[i, j] * x[j] for j in range(len(ops))) for i in range(len(ops))
                 if i != one] + [x[one] - 1]
    solution = sp.solve(equations, x, dict=True)[0]
    return [solution[xi] for xi in x]


# --- 1. level coupled to a reservoir ------------------------------------------------
# Particles leave with the rate gamma_out and enter with the rate gamma_in.
H = eps * number(f())
jumps = [(g_out, f(AN)), (g_in, f(CR))]
dn = lindbladadjoint(number(f()), H, jumps)
print("level:      d<n>/dt =", dn)
assert dn == g_in - (g_in + g_out) * number(f())
# The coherence <f> oscillates and decays with half the total rate.
assert lindbladadjoint(f(AN), H, jumps) == (-sp.I * eps - (g_in + g_out) / 2) * f(AN)

ops, M, coefficients = lindbladclosure(number(f()), H, jumps)
assert ops == [number(f()), 1]
n_stat = stationary(ops, M)[0]
print("            stationary <n> =", n_stat)
assert sp.simplify(n_stat - g_in / (g_in + g_out)) == 0
# Solution of d<n>/dt = g_in - (g_in + g_out) <n> for <n>(0) = 0.
n_t = n_stat * (1 - sp.exp(-(g_in + g_out) * time))
assert sp.simplify(sp.diff(n_t, time) - (g_in - (g_in + g_out) * n_t)) == 0
# Detailed balance, gamma_in/gamma_out = exp(-eps/T), gives the Fermi function.
T = sp.Symbol("T", positive=True)
fermi = 1 / (sp.exp(eps / T) + 1)
assert sp.simplify(n_stat.subs({g_in: gamma * fermi, g_out: gamma * (1 - fermi)}) - fermi) == 0

# --- 2. damped harmonic oscillator ---------------------------------------------------
# Emission with the rate gamma (nbar + 1), absorption with gamma nbar.
Hb = omega * a(CR) * a(AN)
jumps = [(gamma * (nbar + 1), a(AN)), (gamma * nbar, a(CR))]
dN = lindbladadjoint(a(CR) * a(AN), Hb, jumps)
print("\noscillator: d<a^dag a>/dt =", dN)
assert dN == gamma * nbar - gamma * a(CR) * a(AN)         # relaxation to nbar
assert lindbladadjoint(a(AN), Hb, jumps) == (-sp.I * omega - gamma / 2) * a(AN)
# The second moment closes as well: d<a a>/dt = (-2 i omega - gamma) <a a>.
assert lindbladadjoint(a(AN) * a(AN), Hb, jumps) == (-2 * sp.I * omega - gamma) * a(AN) * a(AN)

# --- 3. transport through two coupled levels -------------------------------------------
# Source -> level 1 -> level 2 -> drain; the levels are detuned by eps.
H = eps / 2 * (number(f(1)) - number(f(2))) - t * hop(f(1), f(2))
jumps = [(g_L, f(CR, 1)), (g_R, f(AN, 2))]
ops, M, coefficients = lindbladclosure(number(f(2)), H, jumps)
print("\ntwo levels: closed equations for", ops)
assert len(ops) == 5

values = stationary(ops, M)
n2 = sum(ci * v for ci, v in zip(coefficients, values))
current = sp.factor(g_R * n2)                 # particles leaving to the drain
print("            I =", current)
formula = (4 * t**2 * g_L * g_R * (g_L + g_R)
           / ((g_L + g_R)**2 * (4 * t**2 + g_L * g_R) + 4 * eps**2 * g_L * g_R))
assert sp.simplify(current - formula) == 0
# The same current enters from the source: I = g_L (1 - <n_1>).
n1 = values[ops.index(number(f(1)))]
assert sp.simplify(g_L * (1 - n1) - current) == 0
# Limits: for strong coupling t the current is limited by the contacts,
# I -> g_L g_R/(g_L + g_R); for weak coupling it is 4 t^2/(g_L + g_R) at
# resonance.
assert sp.simplify(sp.limit(current, t, sp.oo) - g_L * g_R / (g_L + g_R)) == 0
assert sp.simplify(sp.series(current.subs(eps, 0), t, 0, 3).removeO()
                   - 4 * t**2 / (g_L + g_R)) == 0

# Numerical check with the superoperator: the stationary density matrix is
# the eigenvector of the Lindblad matrix with the eigenvalue 0.
numbers = {eps: 0.3, t: 1.0, g_L: 0.5, g_R: 0.8}
orbitals = [f(1), f(2)]
Lmat = lindbladmatrix(H.subs(numbers), [(0.5, f(CR, 1)), (0.8, f(AN, 2))], orbitals).toarray()
w, vectors = np.linalg.eig(Lmat)
zero = np.argmin(np.abs(w))
assert abs(w[zero]) < 1e-12 and np.all(w.real < 1e-12)
rho = vectors[:, zero].reshape(4, 4)          # flattened row by row
rho = rho / np.trace(rho)
assert np.allclose(rho, rho.conj().T) and np.all(np.linalg.eigvalsh(rho) > -1e-12)
I_numeric = 0.8 * np.trace(rho @ fockmatrix(number(f(2)), orbitals)).real
print(f"            I = {float(current.subs(numbers)):.8f} (closed equations),"
      f" {I_numeric:.8f} (stationary state)")
assert abs(I_numeric - float(current.subs(numbers))) < 1e-10
# The slowest decay rate (the spectral gap of the superoperator) sets the
# time needed to reach the stationary state.
gap = -np.sort(w.real)[-2]
print(f"            slowest relaxation rate {gap:.6f}")
assert gap > 0
