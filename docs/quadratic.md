# Quadratic Hamiltonians and mean-field theory

The examples on this page start from

```python
from pysneg import *
import sympy as sp

c, d = snegfermionoperators("c d")
eps, U = snegrealconstants("epsilon U")
```

A Hamiltonian that is quadratic in $n$ modes $a_i$ is written as
$H = \tfrac12 \Psi^\dagger M \Psi + E_0$ with
$\Psi = (a_1, \ldots, a_n, a_1^\dagger, \ldots, a_n^\dagger)$.
`quadraticform(H, modes)` returns $M$ and $E_0$, and `bogoliubov` the
quasiparticle energies, the transformation matrix $T$ ($\Psi = T \Phi$)
and the ground-state energy. An orbital with spin stands for its two modes
(spin up first). For a level with a pairing term:

```python
>>> Delta = snegpositiveconstants("Delta")
>>> H = eps * number(c(1)) + Delta * (c(CR, 1, UP) * c(CR, 1, DO) + c(AN, 1, DO) * c(AN, 1, UP))
>>> M, E0 = quadraticform(H, [c(1)])
>>> print(M)
Matrix([[epsilon, 0, 0, Delta], [0, epsilon, -Delta, 0], [0, -Delta, -epsilon, 0], [Delta, 0, 0, -epsilon]])
>>> energies, T, Egs = bogoliubov(H, [c(1)])
>>> energies, Egs
([sqrt(Delta**2 + epsilon**2), sqrt(Delta**2 + epsilon**2)], epsilon - sqrt(Delta**2 + epsilon**2))
>>> sp.simplify(gaussianaverage(c(AN, 1, DO) * c(AN, 1, UP), H, [c(1)], 0))
-Delta/(2*sqrt(Delta**2 + epsilon**2))
```

`gaussianaverage(X, H, modes, T)` is the average of an operator of any
order in the thermal state of the quadratic Hamiltonian, by Wick's theorem.
Matrices of numbers are diagonalised numerically, for fermions and for
bosons (Colpa's method); symbolic matrices must decompose into blocks of at
most two indices. `bogoliubovrules(T, modes, qp)` gives the substitution
rules for the operators, applied with `replaceops`.

`meanfield(H, channel)` replaces every product of four or more operators
by its Wick decoupling, with the pair averages as `avg` symbols; the channel
is `"Hartree"`, `"Fock"`, `"Pairing"`, `"Normal"`, `"All"` or a list of
these. `meanfieldsolve` iterates the averages to self-consistency on a
finite set of modes:

```python
>>> meanfield(U * hubbard(d()), "Hartree")
-<d(CR, DO)*d(AN, DO)>*<d(CR, UP)*d(AN, UP)>*U + <d(CR, UP)*d(AN, UP)>*U*d(CR, DO)*d(AN, DO) + <d(CR, DO)*d(AN, DO)>*U*d(CR, UP)*d(AN, UP)
>>> r = meanfieldsolve(meanfield(-0.3 * number(d()) + hubbard(d()), "Hartree"),
...                    [d()], temperature=0.5)
>>> r["Converged"], round(r["Averages"][avg(number(d(), UP))], 6), round(r["Energy"], 6)
(True, 0.433596, -0.072152)
```

The result satisfies $n = f(\epsilon + U n)$ with the Fermi function $f$.
Initial values of the averages (needed for symmetry-broken solutions), the
temperature, the mixing parameter and a fixed particle number are optional
arguments.
