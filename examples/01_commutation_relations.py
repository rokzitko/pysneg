# SPDX-License-Identifier: GPL-2.0-or-later
"""Canonical commutation relations (introductory).

Declares fermionic and bosonic operators and checks the relations that
define the algebra:

    {c_i, c^dag_j} = delta_ij,   {c_i, c_j} = 0        (fermions)
    [a_i, a^dag_j] = delta_ij,   [a_i, a_j] = 0        (bosons)

and some of their consequences: [n, c^dag] = c^dag, n^2 = n for one
fermionic mode, the su(2) algebra of the spin operators of an orbital, and
the Kronecker deltas that appear for symbolic indices.

Run with:  python examples/01_commutation_relations.py
"""

import sympy as sp

from pysneg import *

c = snegfermionoperators("c")          # spin-1/2 fermions c(CR|AN, site, spin)
a = snegbosonoperators("a")            # bosons a(CR|AN, mode)

# --- fermions ---------------------------------------------------------------
# Products are brought to the canonical order, creation operators first.
print("c_1up c^dag_1up       =", c(AN, 1, UP) * c(CR, 1, UP))
assert c(AN, 1, UP) * c(CR, 1, UP) == 1 - c(CR, 1, UP) * c(AN, 1, UP)

assert antikomutator(c(AN, 1, UP), c(CR, 1, UP)) == 1
assert antikomutator(c(AN, 1, UP), c(CR, 1, DO)) == 0      # different spin
assert antikomutator(c(AN, 1, UP), c(CR, 2, UP)) == 0      # different site
assert antikomutator(c(CR, 1, UP), c(CR, 2, UP)) == 0
assert c(CR, 1, UP) * c(CR, 1, UP) == 0                    # Pauli principle

# The occupation number n_1 = n_1up + n_1down counts the particles.
n1 = number(c(1))
print("n_1                   =", n1)
print("[n_1, c^dag_1up]      =", komutator(n1, c(CR, 1, UP)))
assert komutator(n1, c(CR, 1, UP)) == c(CR, 1, UP)
assert komutator(n1, c(AN, 1, UP)) == -c(AN, 1, UP)
assert pow(number(c(1), UP), 2) == number(c(1), UP)        # n^2 = n for one mode
assert pow(n1, 2) == n1 + 2 * hubbard(c(1))                # n^2 = n + 2 n_up n_down

# --- bosons -----------------------------------------------------------------
print("[a, a^dag]            =", komutator(a(AN), a(CR)))
assert komutator(a(AN), a(CR)) == 1
assert komutator(a(AN, 1), a(CR, 2)) == 0
# [a, (a^dag)^n] = n (a^dag)^(n-1)
for n in range(1, 5):
    assert komutator(a(AN), pow(a(CR), n)) == n * pow(a(CR), n - 1)
# Bosons commute with fermions.
assert komutator(a(CR), c(CR, 1, UP)) == 0

# --- symbolic indices -------------------------------------------------------
k, q = snegfreeindexes("k q")
print("c_k c^dag_q           =", c(AN, k, UP) * c(CR, q, UP))
assert antikomutator(c(AN, k, UP), c(CR, q, UP)) == sp.KroneckerDelta(k, q)

# --- spin algebra of one orbital --------------------------------------------
# S^a = (1/2) sum_{s s'} c^dag_s sigma^a_{s s'} c_{s'}
sx, sy, sz = spinxyz(c(1))
print("S^z_1                 =", sz)
assert komutator(sx, sy) == sp.I * sz
assert komutator(sy, sz) == sp.I * sx
assert komutator(sz, sx) == sp.I * sy
assert komutator(sz, spinplus(c(1))) == spinplus(c(1))
# S^2 = 3/4 on the singly occupied states and 0 otherwise.
assert spinss(c(1)) == sp.Rational(3, 4) * projector1(c(1))
# Spins of different orbitals commute; the total spin commutes with S_1.S_2.
assert komutator(sz, spinx(c(2))) == 0
total = manyspin([c(1), c(2)])                             # (S^x, S^y, S^z, S^2)
assert all(komutator(spinspin(c(1), c(2)), s).is_zero for s in total)

# --- Hermitian conjugation --------------------------------------------------
z = snegcomplexconstants("z")
assert conj(z * c(CR, 1, UP) * c(AN, 2, DO)) == sp.conjugate(z) * c(CR, 2, DO) * c(AN, 1, UP)
assert conj(sy) == sy

print("All relations hold.")
