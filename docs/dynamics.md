# Thermal averages, Green's functions and open systems

The examples on this page start from

```python
from pysneg import *
import sympy as sp

d = snegfermionoperators("d")
eps, U = snegrealconstants("epsilon U")
```

## Finite temperature

`thermalaverage(X, H, orbitals, T)` and `lehmann(A, B, H, orbitals, T)`
diagonalise $H$ numerically in the Fock space of the orbitals (all particle
numbers; $k_B = 1$). For the Hubbard atom with $\epsilon = -0.5$, $U = 2$
at $T = 0.5$, the Green's function
$\langle\langle d_\uparrow; d^\dagger_\uparrow \rangle\rangle_z$ has poles
at $\epsilon$ and $\epsilon + U$ with the weights
$1 - \langle n_\downarrow \rangle$ and $\langle n_\downarrow \rangle$:

```python
>>> H = -0.5 * number(d()) + 2.0 * hubbard(d())
>>> thermalaverage(number(d(), DO), H, [d()], 0.5)
0.4342150020384342
>>> lehmann(d(AN, UP), d(CR, UP), H, [d()], 0.5)
[(-0.5, 0.5657849979615658), (1.5, 0.4342150020384342)]
```

## Equations of motion and Green's functions

The retarded Green's function in the notation of Zubarev,
$G_{AB}(z) = \langle\langle A; B \rangle\rangle_z$, obeys

$$z \langle\langle A; B \rangle\rangle_z = \langle [A, B]_\eta \rangle + \langle\langle [A, H]; B \rangle\rangle_z ,$$

with the anticommutator ($\eta = +1$) if $A$ is odd in the fermion operators
and the commutator otherwise. `eomclosure(A, H)` generates the operators $O_i$
that appear when $A$ is commuted repeatedly with $H$, and the matrix $M$ with
$[O_i, H] = \sum_j M_{ij} O_j$; `greensfunction(A, B, H, z)` solves the
resulting linear equations,

$$G_{AB}(z) = a \cdot (z - M)^{-1} \cdot N , \qquad N_i = \langle [O_i, B]_\eta \rangle .$$

For the Hubbard atom $H = \epsilon n + U n_\uparrow n_\downarrow$ two
operators suffice:

```python
>>> z = snegcomplexconstants("z")
>>> H = eps * number(d()) + U * hubbard(d())
>>> eomclosure(d(AN, UP), H)[0]
[d(AN, UP), d(CR, DO)*d(AN, DO)*d(AN, UP)]
>>> G = greensfunction(d(AN, UP), d(CR, UP), H, z)
>>> n = avg(number(d(), DO))
>>> sp.simplify(G - (1 - n) / (z - eps) - n / (z - eps - U))
0
>>> spectralmoments(d(AN, UP), d(CR, UP), H, 1)
[1, <d(CR, DO)*d(AN, DO)>*U + epsilon]
```

Expectation values that the equations do not determine are left as
symbols: `avg(x)` is linear in `x`, and `<d(CR, DO)*d(AN, DO)>` stands for
$\langle d^\dagger_\downarrow d_\downarrow \rangle$. The argument
`average` supplies their values, e.g. `average=vev` for the reference
state or thermal averages by exact diagonalisation:

```python
>>> Hn = H.subs({eps: -0.5, U: 2.0})
>>> greensfunction(d(AN, UP), d(CR, UP), Hn, z,
...                average=lambda x: thermalaverage(x, Hn, [d()], 0.5))
0.565784997961566/(z + 0.5) + 0.434215002038434/(z - 1.5)
```

`replaceavg(expr, average)` inserts values afterwards. The equations of
motion close for quadratic Hamiltonians and for small interacting systems
(22 operators for $c_{1\uparrow}$ in the Hubbard dimer); otherwise
`eomclosure` stops with an error after `maxoperators` operators.
`liouvillian(A, H, n)` lists the nested commutators and
`spectralmoments(A, B, H, n)` the moments
$\int \omega^k A_{AB}(\omega)\, d\omega = \langle [L^k A, B]_\eta \rangle$,
$L A = [A, H]$.

## Open systems

For the Lindblad master equation
$\dot\rho = -i[H, \rho] + \sum_k \gamma_k (L_k \rho L_k^\dagger - \tfrac12 \{L_k^\dagger L_k, \rho\})$,
with the jump operators given as a list of pairs $(\gamma_k, L_k)$,
`lindbladadjoint(A, H, jumps)` is the right-hand side of the equation of motion
of an observable. A level that exchanges particles with a reservoir:

```python
>>> f = snegspinlessfermionoperators("f")
>>> g1, g2 = snegpositiveconstants("gamma1 gamma2")
>>> jumps = [(g1, f(AN)), (g2, f(CR))]
>>> lindbladadjoint(number(f()), eps * number(f()), jumps)
gamma2 + (-gamma1 - gamma2)*f(CR)*f(AN)
>>> ops, M, a = lindbladclosure(number(f()), eps * number(f()), jumps)
>>> ops, M
([f(CR)*f(AN), 1], Matrix([
[-gamma1 - gamma2, gamma2],
[               0,      0]]))
```

`lindbladclosure` gives the closed set of equations
$d\langle O_i \rangle/dt = \sum_j M_{ij} \langle O_j \rangle$, and
`lindbladmatrix(H, jumps)` the matrix of the superoperator acting on the
density matrix flattened row by row, for matrices or, with a list of
orbitals as the third argument, for operator expressions.
