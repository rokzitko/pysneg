# SPDX-License-Identifier: GPL-2.0-or-later
"""Expectation values in the Fermi sea (introductory).

A family declared with ordering=SEA is referred to a filled Fermi sea |FS>:
the first index k after CR/AN labels the level, k < 0 below and k > 0 above
the Fermi level. Then c^dag_k (k > 0) and c_k (k < 0) create excitations,
and products are ordered accordingly. The script evaluates

    <n_k> = theta(-k),
    <c^dag_k1 c_k2 c^dag_k3 c_k4> = Hartree term + exchange term,

the norm of a particle-hole excitation, and writes a product in terms of
normal-ordered products with Wick's theorem.

Run with:  python examples/04_fermi_sea.py
"""

import itertools

import sympy as sp
from sympy import Heaviside as theta, KroneckerDelta as delta

from pysneg import *

c = fermion("c", ordering=SEA)
k, q, p, h = snegfreeindexes("k q p h")
k1, k2, k3, k4 = snegfreeindexes("k1 k2 k3 k4")


def same(a, b):
    """True if two scalar expressions agree for all assignments of their
    indices to two levels below and two levels above the Fermi level."""
    diff = sp.sympify(a - b)
    symbols = sorted(diff.free_symbols, key=str)
    return all(diff.subs(dict(zip(symbols, values))) == 0
               for values in itertools.product([-2, -1, 1, 2], repeat=len(symbols)))


# --- numbered levels ---------------------------------------------------------
# Below the Fermi level the canonical order has c_k to the left of c^dag_k.
print("n_-1 =", number(c(-1), UP), "   n_1 =", number(c(1), UP))
assert vev(number(c(-1), UP)) == 1 and vev(number(c(1), UP)) == 0
# c^dag_k |FS> = 0 for an occupied level, c_k |FS> = 0 for an empty one.
assert zeroonvac(c(CR, -1, UP)) == 0 and zeroonvac(c(AN, 1, UP)) == 0
assert zeroonvac(c(AN, -1, UP)) == c(AN, -1, UP)

# Energy of the Fermi sea for the levels eps_k = k, k = -3, ..., 3 (k != 0).
levels = [j for j in range(-3, 4) if j != 0]
H0 = sum(j * number(c(j)) for j in levels)
print("<H_0> =", vev(H0))
assert vev(H0) == 2 * (-3 - 2 - 1)

# A particle-hole excitation c^dag_2 c_-1 |FS> is normalised and has the
# excitation energy eps_2 - eps_-1 = 3.
X = c(CR, 2, UP) * c(AN, -1, UP)
assert vev(conj(X) * X) == 1
assert vev(conj(X) * H0 * X) - vev(H0) == 3
# The Fermi sea is annihilated by the commutator with H_0 acting on X only:
assert komutator(H0, X) == 3 * X

# --- symbolic levels -----------------------------------------------------------
# <n_k> is a step function; k = 0 is not assigned to either side.
print("<n_k>                  =", vev(number(c(k), UP)))
assert vev(number(c(k), UP)) == theta(-k)
assert same(vev(c(AN, k, UP) * c(CR, q, UP)), delta(k, q) * (1 - theta(-k)))

# Norm of c^dag_p c_h |FS>: theta(p) theta(-h) for a particle-hole excitation,
# and 1 for p = h below the Fermi level, where c^dag_h c_h |FS> = |FS>.
norm = SimplifyKD(vev(conj(c(CR, p, UP) * c(AN, h, UP)) * c(CR, p, UP) * c(AN, h, UP)))
print("<X^dag X>              =", norm)
assert same(norm, theta(-h) * (theta(p) + delta(p, h) * theta(-p)))
for pv, hv, expected in [(2, -1, 1), (2, 1, 0), (-2, -1, 0), (-1, -1, 1)]:
    assert norm.subs({p: pv, h: hv}) == expected

# Two-particle expectation value: for equal spins there are two pairings,
# the direct (Hartree) one and the exchange one,
#   <c^dag_k1 c_k2 c^dag_k3 c_k4> = d(k1,k2) d(k3,k4) n_k1 n_k3
#                                  + d(k1,k4) d(k2,k3) n_k1 (1 - n_k3).
x = c(CR, k1, UP) * c(AN, k2, UP) * c(CR, k3, UP) * c(AN, k4, UP)
value = SimplifyKD(vevwick(x))
print("<c+_k1 c_k2 c+_k3 c_k4> =", value)
expected = (delta(k1, k2) * delta(k3, k4) * theta(-k1) * theta(-k3)
            + delta(k1, k4) * delta(k2, k3) * theta(-k1) * (1 - theta(-k3)))
assert same(value, expected)
# For opposite spins only the direct term remains.
y = c(CR, k1, UP) * c(AN, k2, UP) * c(CR, k3, DO) * c(AN, k4, DO)
assert same(vevwick(y), delta(k1, k2) * delta(k3, k4) * theta(-k1) * theta(-k3))
# vev and vevwick agree; vev uses the canonical order.
assert same(vev(x), value)

# --- Wick's theorem in operator form ---------------------------------------------
# c^dag_k1 c_k2 = :c^dag_k1 c_k2: + <c^dag_k1 c_k2>
w = wick(c(CR, k1, UP) * c(AN, k2, UP))
print("wick(c+_k1 c_k2)       =", w)
assert w == dd(c(CR, k1, UP), c(AN, k2, UP)) + delta(k1, k2) * theta(-k1)
# Normal-ordered products have zero expectation value, so dropping them
# gives the expectation value; ddexpand gives back the operator.
wy = wick(y)
assert same(ddreplace(wy, lambda X: 0).as_scalar(), vevwick(y))
assert ddexpand(wy) == y
print("number of terms in wick(c+ c c+ c):", len(wy.terms))

# The energy of a symbolic band is a sum over the occupied levels.
eps = sp.Function("epsilon")
E = vev(sum(eps(k) * number(c(k)), k))
print("<sum_k eps_k n_k>      =", E)
