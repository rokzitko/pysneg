# Schrieffer-Wolff transformation

The examples on this page start from

```python
from pysneg import *

c, d = snegfermionoperators("c d")
t, U, eps = snegrealconstants("t U epsilon")
```

For $H = H_0 + V$ and a projector $P$ that commutes with $H_0$ ($Q = 1 - P$),
the transformation $H_\mathrm{eff} = e^{S} H e^{-S}$ with an anti-Hermitian,
block-off-diagonal generator $S = S_1 + S_2 + \ldots$ ($S_n$ of order $n$ in
$V$) removes the coupling between the subspaces of $P$ and $Q$ order by order.
`schriefferwolff(H0, V, P, n)` returns the list
$[P H_0 P,\ P V P,\ P H_\mathrm{eff}^{(2)} P, \ldots, P H_\mathrm{eff}^{(n)} P]$
of operator expressions. In lowest order, $[H_0, S_1] = P V Q + Q V P$ and
$H_\mathrm{eff}^{(2)} = \tfrac12 P [S_1, V] P$.

The projector is written with number operators, e.g. `projector1(d())` for
a singly occupied impurity level. The modes that appear in $P$ or in the
interaction terms of $H_0$ (products of number operators) are the *local*
modes: $H_0$ must be diagonal in their occupation numbers, and all other
operators of $V$ must be eigenoperators of the rest of $H_0$,
$[H_0, o] = \lambda o$ (free band electrons, phonons, spin operators in a
field). Energy denominators that vanish (a resonance between $P$ and $Q$)
raise an error. For the half-filled Hubbard dimer:

```python
>>> from sympy import Rational
>>> H0 = U * (hubbard(c(1)) + hubbard(c(2)))
>>> V = -t * hop(c(1), c(2))
>>> P = projector1(c(1)) * projector1(c(2))
>>> h = schriefferwolff(H0, V, P, 4)
>>> heis = P * (spinspin(c(1), c(2)) - Rational(1, 4))
>>> h[1], h[3], (h[2] - 4 * t**2 / U * heis).simplify(), (h[4] + 16 * t**4 / U**3 * heis).simplify()
(0, 0, 0, 0)
```

The second-order term is the Heisenberg exchange
$J (\mathbf{S}_1 \cdot \mathbf{S}_2 - \tfrac14)$ with $J = 4t^2/U$, and
the fourth-order term has the same form with the coefficient
$-16 t^4/U^3$, in agreement with the expansion of the exact singlet energy
$(U - \sqrt{U^2 + 16 t^2})/2$. With `generator=True` the generators are
returned as well:

```python
>>> h, (S1, S2) = schriefferwolff(H0, V, P, 2, generator=True)
>>> komutator(H0, S1) == V - P * V * P - (1 - P) * V * (1 - P), conj(S1) == -S1
(True, True)
```

For the Anderson impurity coupled to a level of energy $\epsilon_c$, the
second order in the subspace of the singly occupied impurity is the Kondo
exchange with
$J = 2V^2 [1/(\epsilon_c - \epsilon) + 1/(\epsilon + U - \epsilon_c)]$,
potential scattering, and a constant:

```python
>>> epsc, V = snegrealconstants("epsilon_c V")
>>> H0 = eps * number(d()) + U * hubbard(d()) + epsc * number(c(1))
>>> Pd = projector1(d())
>>> h2 = schriefferwolff(H0, V * hop(d(), c(1)), Pd, 2)[2]
>>> J = 2 * V**2 * (1 / (epsc - eps) + 1 / (eps + U - epsc))
>>> K = V**2 / 2 * (1 / (epsc - eps) - 1 / (eps + U - epsc))
>>> (h2 - Pd * (J * spinspin(d(), c(1)) + K * number(c(1)) - V**2 / (epsc - eps))).simplify()
0
```

A band is written with a [symbolic sum](sums.md),
`sum(epsk(k) * number(c(k)), k)` with `sum(Vk(k) * hop(d(), c(k)), k)` as the
perturbation; the result then contains double sums over the momenta.
`eigenoperators(O, H0)` gives the decomposition of an operator into
eigenoperators of $H_0$ that the transformation is based on, e.g.
$d^\dagger_\uparrow = d^\dagger_\uparrow (1 - n_\downarrow) + d^\dagger_\uparrow n_\downarrow$
with the energies $\epsilon$ and $\epsilon + U$:

```python
>>> eigenoperators(d(CR, UP), eps * number(d()) + U * hubbard(d()))
[(U + epsilon, -d(CR, DO)*d(CR, UP)*d(AN, DO)), (epsilon, d(CR, UP) + d(CR, DO)*d(CR, UP)*d(AN, DO))]
```

For a translation-invariant Hamiltonian written as sums over a lattice
index (see [Momentum space and lattices](momentum.md)),
the projector can be given as a rule `(c, f)`: the local projector
`f(c(R))` on every site. This form is available to second order. The
Hubbard chain at half filling gives the Heisenberg chain, and the rule
`(c, lambda o: 1 - hubbard(o))` (no doubly occupied sites) the $t\text{-}J$
model with its three-site terms:

```python
>>> R = sneglatticeindexes("R", snegpositiveconstants("N_s"))
>>> h = schriefferwolff(U * sum(hubbard(c(R)), R), -t * sum(hop(c(R), c(R + 1)), R),
...                     (c, projector1), 2)
>>> bond = projector1(c(R)) * projector1(c(R + 1)) * (spinspin(c(R), c(R + 1)) - Rational(1, 4))
>>> sumSimplify(h[2] - sum(4 * t**2 / U * bond, R))
0
```

The projectors in the result act on the sites of each term; the result is
to be used in the subspace in which all sites are projected. The projector
and $H_0$ can also be written with diagonal X-operators. The coefficients
are combined into single fractions and passed to `simplify` (default
`sympy.factor`; `sympy.simplify` gives more compact expressions in low
orders but is slow for the large rational functions of higher orders).

`schriefferwolffmatrix(H0, V, pind, n)` is the same transformation for
matrices: it eliminates the coupling between a subspace P (basis states
`pind`) and its complement to order $n$ in $V$, and returns the
contributions of order $0, \ldots, n$ to the effective Hamiltonian in P.
For the dimer, with P spanned by the singly occupied configurations
$|\!\uparrow, \downarrow\rangle$ and $|\!\downarrow, \uparrow\rangle$:

```python
>>> H0 = U * (hubbard(c(1)) + hubbard(c(2)))
>>> V = -t * hop(c(1), c(2))
>>> space = makebasis([c(1), c(2)])
>>> states = [vc(1, 0, 0, 1), vc(0, 1, 1, 0), vc(1, 1, 0, 0), vc(0, 0, 1, 1)]
>>> terms = schriefferwolffmatrix(matrixrepresentationvc(H0, states),
...                               matrixrepresentationvc(V, states), [0, 1], 4)
>>> print(terms[2])
Matrix([[-2*t**2/U, 2*t**2/U], [2*t**2/U, -2*t**2/U]])
>>> print(matrixrepresentationvc(spinspin(c(1), c(2)), states[:2]))
Matrix([[-1/4, 1/2], [1/2, -1/4]])
```

This is again the Heisenberg exchange; `terms[4]` has the same form with
the coefficient $-16 t^4/U^3$. The matrices can be symbolic (with diagonal
`H0`) or numerical. The indices in `pind` are counted from 0.
