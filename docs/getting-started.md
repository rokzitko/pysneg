# Operators, bases and matrices

## Installation

```
pip install git+https://github.com/rokzitko/pysneg
```

or, from a clone of the repository,

```
pip install -e .            # editable installation
pip install -e ".[test]"    # with pytest
```

Requires Python 3.10 or later, SymPy, NumPy and SciPy.

## Operators and their algebra

```python
from pysneg import *
import sympy as sp

c = snegfermionoperators("c")            # c, d = snegfermionoperators("c", "d")
```

`c(CR, 1, UP)` is the creation operator $c^\dagger_{1\uparrow}$ and
`c(AN, 1, UP)` the annihilation operator $c_{1\uparrow}$. The first argument
is `CR` or `AN`, the last one the spin projection (`UP` or `DO`), and any
number of indices may stand in between. `*` is the non-commutative product
(`nc(a, b, ...)` is equivalent). Products are brought to a canonical order,
with creation operators on the left:

```python
>>> c(AN, 1, UP) * c(CR, 1, UP)
1 - c(CR, 1, UP)*c(AN, 1, UP)
>>> antikomutator(c(AN, 1, UP), c(CR, 2, UP))
0
```

Indices may be symbolic. The anticommutator then gives a Kronecker delta:

```python
>>> k, q = snegfreeindexes("k q")
>>> c(AN, k, UP) * c(CR, q, UP)
KroneckerDelta(k, q) - c(CR, q, UP)*c(AN, k, UP)
>>> vev(c(AN, k, UP) * c(CR, q, UP))          # <0| c_k c^dag_q |0>
KroneckerDelta(k, q)
```

Scalars are ordinary Python numbers or SymPy expressions and commute with
everything. `snegrealconstants("t U")` returns real SymPy symbols, for which
conjugation is trivial; `snegcomplexconstants` returns complex ones.

`c(1)`, without `CR` or `AN`, denotes orbital 1 of the family `c`. Orbitals
are the arguments of the operator constructors:

```python
>>> komutator(number(c(1)), c(CR, 1, UP))     # [n_1, c^dag_{1 up}]
c(CR, 1, UP)
```

Other families: `snegspinlessfermionoperators("f")` (operators `f(CR, j)`
without a spin index), `fermion("g", spin=Rational(3, 2))`,
`snegbosonoperators("a")`. Fermions of different families anticommute,
bosons commute with everything except their own family.

## Example: Hubbard dimer

$$H = -t \sum_\sigma \left( c^\dagger_{1\sigma} c_{2\sigma} + \mathrm{h.c.} \right) +
  U \sum_{i=1,2} n_{i\uparrow} n_{i\downarrow}$$

`qsbasisvc` constructs a basis with good charge $Q$ (counted from half
filling, $Q = N - 2$ here) and total spin $S$; `makematricesbzvc` returns
the matrix of $H$ in each $(Q, S)$ subspace:

```python
>>> t, U = snegrealconstants("t U")
>>> sites = [c(1), c(2)]
>>> H = -t * hop(c(1), c(2)) + U * sum(hubbard(s) for s in sites)
>>> for qn, m in makematricesbzvc(H, qsbasisvc(sites)):
...     print(qn, m.tolist())
(-2, 0) [[0]]
(-1, 1/2) [[0, -t], [-t, 0]]
(0, 0) [[U, -sqrt(2)*t, 0], [-sqrt(2)*t, 0, -sqrt(2)*t], [0, -sqrt(2)*t, U]]
(0, 1) [[0]]
(1, 1/2) [[U, t], [t, U]]
(2, 0) [[2*U]]
```

The singlet subspace at half filling, $(Q, S) = (0, 0)$, has the eigenvalues
$U$ and $\tfrac12 \bigl(U \pm \sqrt{U^2 + 16 t^2}\bigr)$; the lower one is
the ground state energy of the dimer, which tends to the superexchange
energy $-4t^2/U$ for $U \gg t$. The spin symmetry can be checked directly:

```python
>>> singlet = dict(makematricesbzvc(H, qsbasisvc(sites)))[(0, 0)]
>>> root = sp.sqrt(U**2 + 16 * t**2)
>>> set(singlet.eigenvals()) == {U, (U - root) / 2, (U + root) / 2}
True
>>> komutator(H, manyspin(sites)[3]).expand()      # [H, S^2]
0
```

## Example: Anderson impurity coupled to one bath orbital

$$H = \epsilon\, n_d + U n_{d\uparrow} n_{d\downarrow} +
  V \sum_\sigma \left( d^\dagger_\sigma c_\sigma + \mathrm{h.c.} \right)$$

```python
d = snegfermionoperators("d")
eps, V = snegrealconstants("epsilon V")
H = eps * number(d()) + U * hubbard(d()) + V * hop(d(), c(1))

basis = qsbasisvc([d(), c(1)])
mats = dict(makematricesbzvc(H, basis))
```

In the two-electron singlet subspace the basis vectors are the doubly
occupied bath orbital, the inter-orbital singlet and the doubly occupied
impurity,

```python
>>> basis[2]
((0, 0), [-vc(0, 0, 1, 1), sqrt(2)/2*vc(0, 1, 1, 0) - sqrt(2)/2*vc(1, 0, 0, 1), -vc(1, 1, 0, 0)])
>>> print(mats[(0, 0)])
Matrix([[0, sqrt(2)*V, 0], [sqrt(2)*V, epsilon, sqrt(2)*V], [0, sqrt(2)*V, U + 2*epsilon]])
```

At the particle-hole symmetric point $\epsilon = -U/2$ the eigenvalues are
$0$ and $-U/4 \pm \tfrac14 \sqrt{U^2 + 64 V^2}$:

```python
>>> root = sp.sqrt(U**2 + 64 * V**2)
>>> set(mats[(0, 0)].subs(eps, -U/2).eigenvals()) == {0, (-U - root) / 4, (-U + root) / 4}
True
```

## Numerical matrices

`matrixrepresentationvc` returns an exact SymPy matrix.
`matrixrepresentationvcsparse` returns a `scipy.sparse.csr_matrix`; the
parameter values are passed in `subs`. The ground-state energy of the open
Hubbard chain of six sites at half filling, $t = 1$, $U = 4$, in the sector
$Q = S_z = 0$ of dimension 400:

```python
>>> from scipy.sparse.linalg import eigsh
>>> L = 6
>>> chain = [c(i) for i in range(1, L + 1)]
>>> H = hamiltonian_hubbard(c(), L, U, t, -U/2)          # open chain, mu = U/2
>>> sector = dict(qszbasisvc(chain))[(0, 0)]             # half filling, S_z = 0
>>> M = matrixrepresentationvcsparse(H, sector, subs={t: 1.0, U: 4.0})
>>> M.shape, round(float(eigsh(M, k=1, which="SA")[0][0]), 4)
((400, 400), -15.0926)
```
