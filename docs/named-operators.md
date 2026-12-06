# Named operators in an expression

The examples on this page start from

```python
from pysneg import *
import sympy as sp

c, d = snegfermionoperators("c d")
k, q = snegfreeindexes("k q")
eps = sp.Function("epsilon")
```

`SnegSimplify(expr)` rewrites an operator expression in terms of the
operators of the library: `number`, `hubbard`, `hop`, `twohop`,
`chargecharge`, `spinspin`, the spin operators `spinx`, `spiny`, `spinz`,
`spinplus`, `spinminus` of an orbital of spin-1/2 fermions, and products of
two of the one-orbital operators on different orbitals. The result is meant
for reading and for output. It is a SymPy expression in which each
recognised operator is a non-commutative symbol that keeps its value;
`releasehold` evaluates it back to an operator expression.

```python
>>> t, U, J, B = snegrealconstants("t U J B")
>>> H = (-t * hop(c(1), c(2)) + U * (hubbard(c(1)) + hubbard(c(2))) + B * (spinz(c(1)) + spinz(c(2)))).expand()
>>> len(H.terms)
10
>>> SnegSimplify(H)
B*(spinz(c(1)) + spinz(c(2))) + U*(hubbard(c(1)) + hubbard(c(2))) - t*hop(c(1), c(2))
>>> releasehold(SnegSimplify(H)) == H
True
```

The operator
$P^\dagger = c^\dagger_{1\uparrow} c^\dagger_{2\downarrow} - c^\dagger_{1\downarrow} c^\dagger_{2\uparrow}$
creates a singlet pair on two sites, and $-(J/2) P^\dagger P$ is the
exchange term of the *t*-*J* model,
$J (\mathbf{S}_1 \cdot \mathbf{S}_2 - n_1 n_2/4)$:

```python
>>> Pdag = c(CR, 1, UP) * c(CR, 2, DO) - c(CR, 1, DO) * c(CR, 2, UP)
>>> -J / 2 * Pdag * conj(Pdag)
J/2*c(CR, 1, DO)*c(CR, 2, UP)*c(AN, 1, DO)*c(AN, 2, UP) - J/2*c(CR, 1, DO)*c(CR, 2, UP)*c(AN, 1, UP)*c(AN, 2, DO) - J/2*c(CR, 1, UP)*c(CR, 2, DO)*c(AN, 1, DO)*c(AN, 2, UP) + J/2*c(CR, 1, UP)*c(CR, 2, DO)*c(AN, 1, UP)*c(AN, 2, DO)
>>> SnegSimplify(-J / 2 * Pdag * conj(Pdag))
-J*chargecharge(c(1), c(2))/4 + J*spinspin(c(1), c(2))
```

Symbolic sums are kept as sums of the recognised operators, here for the
Anderson impurity model with the band energies $\epsilon(k)$ and the
hybridisation $V(k)$:

```python
>>> V = sp.Function("V")
>>> HA = U * hubbard(d()) + sum(eps(k) * number(c(k)) + V(k) * hop(c(k), d()), k)
>>> SnegSimplify(HA)
U*hubbard(d()) + sum(V(k)*hop(c(k), d()) + epsilon(k)*number(c(k)), [k])
>>> print(sp.latex(SnegSimplify(HA)))
U \mathrm{hubbard}\left(d\right) + \sum_{k} \left(V{\left(k \right)} \mathrm{hop}\left(c_{k}, d\right) + \epsilon{\left(k \right)} \mathrm{number}\left(c_{k}\right)\right)
```

The recognition is a change of basis within small sets of operator
strings, and the identity `releasehold(SnegSimplify(x)) == x` is verified
before the result is returned:

- one orbital: $a n_\uparrow + b n_\downarrow$ is written with `number`
  ($a = b$), `spinz` ($a = -b$), with both if their coefficients are
  simpler than $a$ and $b$, and otherwise with `number(c(1), UP)` and
  `number(c(1), DO)`; $a S^+ + b S^-$ is treated in the same way with
  `spinx` and `spiny`;
- two orbitals, one-body: `hop` for equal amplitudes in both directions, for
  both spin projections or for one (`hop(c(1), c(2), UP)`);
- two orbitals, two-body: the products of
  $(n_\uparrow, n_\downarrow, S^+, S^-)$ of the first orbital with those
  of the second are also expressed with $(n, S^x, S^y, S^z)$ of one or of
  both orbitals, and the form with the fewest terms is returned. The
  products $n_1 n_2$ and $\mathbf{S}_1 \cdot \mathbf{S}_2$ appear as
  `chargecharge` and `spinspin`.

Terms that are not recognised are kept as operator strings. Only fermion
and boson operators referred to the empty state (`ordering=EMPTY`) are
examined. `SnegFullSimplify` simplifies the coefficients first.

```python
>>> SnegSimplify(c(CR, 1, UP) * c(AN, 2, DO) + number(c(1), UP) * number(c(2), UP))
c(CR, 1, UP)*c(AN, 2, DO) + number(c(1), UP)*number(c(2), UP)
```

The orbital indices can be symbolic. For two orbitals of one family the
product then contains terms with $\delta_{kq}$ and fewer operators, as in
$\mathbf{S}_k \cdot \mathbf{S}_q$ for $k = q$. These terms are part of the
named operator: the two-body operators are identified by their strings with
four operators, and their complete values are subtracted before the
one-body operators are looked for.

```python
>>> len(spinspin(c(k), c(q)).terms)
8
>>> SnegSimplify(J * spinspin(c(k), c(q)) + B * spinz(c(k)))
B*spinz(c(k)) + J*spinspin(c(k), c(q))
>>> HJ = sum(J * spinspin(c(k), c(q)), k, q)
>>> SnegSimplify(HJ)
J*sum(spinspin(c(k), c(q)), [k, q])
>>> releasehold(SnegSimplify(HJ)) == HJ
True
```
