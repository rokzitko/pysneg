# SPDX-License-Identifier: GPL-2.0-or-later
"""Tight-binding bands from real-space Hamiltonians (intermediate).

A translation-invariant hopping Hamiltonian is written as a symbolic sum
over the unit cells R. `fourier` transforms it to momentum space with

    c_R = N_s^(-1/2) sum_k exp(i k.R) c_k,

and `blochhamiltonian` extracts the matrix h(k) of
H = sum_k c^dag_k h(k) c_k, whose eigenvalues are the bands. Three models:

1. the chain with nearest-neighbour hopping, eps(k) = -2 t cos k, compared
   with the levels of a ring of 8 sites;
2. the Su-Schrieffer-Heeger (SSH) chain with alternating hoppings v and w,
   E(k) = +-sqrt(v^2 + w^2 + 2 v w cos k), with the gap 2|v - w| at k = pi;
3. graphene, E(k) = +-t |1 + exp(-i k.a1) + exp(-i k.a2)|, with the Dirac
   points at the corners K of the Brillouin zone.

References: W. P. Su, J. R. Schrieffer and A. J. Heeger, Phys. Rev. Lett.
42, 1698 (1979); P. R. Wallace, Phys. Rev. 71, 622 (1947).

Run with:  python examples/07_tight_binding_bands.py
"""

import numpy as np
import sympy as sp
from sympy import Rational

from pysneg import *

f, fk = snegspinlessfermionoperators("f fk")       # real space, momentum space
t, v, w = snegpositiveconstants("t v w")
Ns = snegpositiveconstants("N_s")                  # number of unit cells
R = sneglatticeindexes("R", Ns)
k = snegmomentumindexes("k", Ns)

# --- 1. chain ---------------------------------------------------------------------
H = -t * sum(hop(f(R), f(R + 1)), R)
Hk = fourier(H, f, fk, R, k)
print("chain, H(k) =", Hk)
band = sp.simplify(blochhamiltonian(Hk, [fk], k)[0, 0].rewrite(sp.cos))
print("chain, eps(k) =", band)
assert band == -2 * t * sp.cos(k)
# The inverse transformation gives back the real-space Hamiltonian.
assert sumSimplify(fourier(Hk, f, fk, R, k, inverse=True) - H) == 0

# Ring of L sites: the levels are eps(2 pi m/L), m = 0, ..., L - 1.
L = 8
ring = clusterhop(-t, f, f, 1, [L])                # sites 0, ..., L - 1, periodic
M, E0 = quadraticform(ring, [f(n) for n in range(L)], bdg=False)
levels = np.linalg.eigvalsh(np.array(M.subs(t, 1).tolist(), dtype=float))
expected = np.sort([-2 * np.cos(2 * np.pi * m / L) for m in range(L)])
print(f"ring of {L} sites, levels for t = 1:", np.round(levels, 4))
assert np.allclose(levels, expected)

# --- 2. SSH chain -------------------------------------------------------------------
# Two sites A, B per cell: hopping v within a cell and w between cells.
Hssh = -sum(v * hop(f(R, "A"), f(R, "B")) + w * hop(f(R, "B"), f(R + 1, "A")), R)
h = blochhamiltonian(fourier(Hssh, f, fk, R, k), [fk("A"), fk("B")], k)
print("\nSSH, h(k) =", h.tolist())
assert h[0, 0] == 0 and h[1, 1] == 0 and sp.simplify(h[0, 1] - sp.conjugate(h[1, 0])) == 0
# h is off-diagonal, so the bands are +-|h_AB(k)|.
E2 = sp.simplify(sp.expand_complex(h[0, 1] * h[1, 0]))
print("SSH, E(k)^2 =", E2)
assert sp.simplify(E2 - (v**2 + w**2 + 2 * v * w * sp.cos(k))) == 0
# The gap closes at k = pi for v = w, the transition between the trivial
# (v > w) and the topological (v < w) phase.
gap = 2 * sp.sqrt(sp.factor(E2.subs(k, sp.pi)))
print("SSH, gap at k = pi:", gap)
assert gap == 2 * sp.Abs(v - w)

# --- 3. graphene ----------------------------------------------------------------------
# Honeycomb lattice with the lattice vectors a1, a2; the atom A of the cell
# R has the neighbours B in the cells R, R - a1 and R - a2.
a1, a2 = sneglatticevectors("a1", "a2")
Hg = -t * sum(hop(f(R, "A"), f(R, "B")) + hop(f(R, "A"), f(R - a1, "B"))
              + hop(f(R, "A"), f(R - a2, "B")), R)
hg = blochhamiltonian(fourier(Hg, f, fk, R, k), [fk("A"), fk("B")], k)
print("\ngraphene, h_AB(k) =", hg[0, 1])
assert hg[0, 0] == 0 and hg[1, 1] == 0

# Components in units of the lattice constant: a1 = (1, 0),
# a2 = (1/2, sqrt(3)/2); reciprocal vectors b1 = 2 pi (1, -1/sqrt(3)),
# b2 = 2 pi (0, 2/sqrt(3)).
vectors = {a1: [1, 0], a2: [Rational(1, 2), sp.sqrt(3) / 2]}
kx, ky = sp.symbols("k_x k_y", real=True)
fxy = blochphaseexp(hg[0, 1], {k: [kx, ky], **vectors})
amplitude = sp.lambdify((kx, ky), fxy.subs(t, 1), "numpy")


def energy(x, y):
    """Upper band |h_AB(k)| for t = 1."""
    return np.abs(amplitude(x, y))


points = {
    "Gamma": (0.0, 0.0),
    "K": (4 * np.pi / 3, 0.0),
    "K'": (2 * np.pi / 3, 2 * np.pi / np.sqrt(3)),
    "M": (np.pi, np.pi / np.sqrt(3)),
}
for name, (x, y) in points.items():
    print(f"   E({name}) = +-{float(energy(x, y)):.6f} t")
assert abs(energy(*points["Gamma"]) - 3) < 1e-12        # band edges +-3t
assert abs(energy(*points["K"])) < 1e-12                # Dirac points
assert abs(energy(*points["K'"])) < 1e-12
assert abs(energy(*points["M"]) - 1) < 1e-12            # van Hove points +-t

# Near K the dispersion is linear, E = v_F |q| with v_F = sqrt(3) t/2.
q = 1e-4
slopes = [float(energy(points["K"][0] + q * np.cos(a), q * np.sin(a))) / q
          for a in np.linspace(0, 2 * np.pi, 7)]
print("   Fermi velocity around K:", np.round(slopes, 4), " (sqrt(3)/2 =", round(3**0.5 / 2, 4), ")")
assert np.allclose(slopes, np.sqrt(3) / 2, atol=1e-3)

# The bands along Gamma - K - M - Gamma never leave the interval [0, 3t].
path = [points["Gamma"], points["K"], points["M"], points["Gamma"]]
samples = np.concatenate([np.linspace(p, q_, 50) for p, q_ in zip(path[:-1], path[1:])])
values = energy(samples[:, 0], samples[:, 1])
assert values.min() > -1e-12 and values.max() <= 3 + 1e-12
