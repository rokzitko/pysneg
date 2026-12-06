# pysneg

Symbolic calculations with second-quantization operators in Python.

pysneg is a Python implementation of the core of
[SNEG](https://github.com/rokzitko/sneg), a Mathematica package for
calculations with non-commuting operators of the second-quantization
algebra. It needs no proprietary software: scalar algebra is delegated to
[SymPy](https://www.sympy.org), numerical matrices to NumPy and SciPy.

This version covers

- declarations of fermionic and bosonic operators, with automatic ordering
  of operator products by the canonical (anti)commutation relations;
- commutators, Hermitian conjugation, operator powers;
- expectation values in the empty-band vacuum and in the Fermi sea, and
  Wick's theorem;
- constructors of common operators (occupation, hopping, Hubbard repulsion,
  spin, isospin, projectors);
- occupation-number vectors, bases with good charge and spin quantum
  numbers, and matrix representations of operators (symbolic or sparse
  numerical).

Not included (see [Scope](#scope)): symbolic sums over indices, Majorana,
spin and Hubbard X operators, Dirac bra-kets, Schrieffer-Wolff
transformation, mean-field and Bogoliubov tools, momentum-space tools,
equations of motion, Green's functions, Lindblad equations.

## Installation

```
pip install -e .            # from a clone of this repository
pip install -e ".[test]"    # with pytest
```

Requires Python 3.10 or later, SymPy, NumPy and SciPy.

## Operators and their algebra

```python
from pysneg import *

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

$$H = -t \sum_\sigma \left( c^\dagger_{1\sigma} c_{2\sigma} + \mathrm{h.c.} \right)
  + U \sum_{i=1,2} n_{i\uparrow} n_{i\downarrow}$$

```python
t, U = snegrealconstants("t U")
sites = [c(1), c(2)]
H = -t * hop(c(1), c(2)) + U * sum(hubbard(s) for s in sites)

for qn, m in makematricesbzvc(H, qsbasisvc(sites)):
    print(qn, m.tolist(), list(m.eigenvals()))
```

`qsbasisvc` constructs a basis with good charge $Q$ (counted from half
filling, $Q = N - 2$ here) and total spin $S$; `makematricesbzvc` returns
the matrix of $H$ in each $(Q, S)$ subspace:

```
(-2, 0)   [[0]]
(-1, 1/2) [[0, -t], [-t, 0]]
(0, 0)    [[U, -sqrt(2)*t, 0], [-sqrt(2)*t, 0, -sqrt(2)*t], [0, -sqrt(2)*t, U]]
(0, 1)    [[0]]
(1, 1/2)  [[U, t], [t, U]]
(2, 0)    [[2*U]]
```

The singlet subspace at half filling, $(Q, S) = (0, 0)$, has the eigenvalues
$U$ and $\tfrac12 \bigl(U \pm \sqrt{U^2 + 16 t^2}\bigr)$; the lower one is
the ground state energy of the dimer, which tends to the superexchange
energy $-4t^2/U$ for $U \gg t$. The spin symmetry can be checked directly:

```python
>>> komutator(H, manyspin(sites)[3]).expand()      # [H, S^2]
0
```

## Example: Anderson impurity coupled to one bath orbital

$$H = \epsilon\, n_d + U n_{d\uparrow} n_{d\downarrow}
  + V \sum_\sigma \left( d^\dagger_\sigma c_\sigma + \mathrm{h.c.} \right)$$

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
>>> mats[(0, 0)]
Matrix([[0, sqrt(2)*V, 0], [sqrt(2)*V, epsilon, sqrt(2)*V], [0, sqrt(2)*V, U + 2*epsilon]])
```

At the particle-hole symmetric point $\epsilon = -U/2$ the eigenvalues are
$0$ and $-U/4 \pm \tfrac14 \sqrt{U^2 + 64 V^2}$:

```python
>>> mats[(0, 0)].subs(eps, -U/2).eigenvals()
```

## Numerical matrices

`matrixrepresentationvc` returns an exact SymPy matrix.
`matrixrepresentationvcsparse` returns a `scipy.sparse.csr_matrix`; the
parameter values are passed in `subs`:

```python
from scipy.sparse.linalg import eigsh

L = 6
chain = [c(i) for i in range(1, L + 1)]
H = hamiltonian_hubbard(c(), L, U, t, -U/2)          # open chain, mu = U/2
sector = dict(qszbasisvc(chain))[(0, 0)]             # half filling, S_z = 0
M = matrixrepresentationvcsparse(H, sector, subs={t: 1.0, U: 4.0})
eigsh(M, k=1, which="SA")[0]                         # ground state energy, -15.0926
```

## Fermi sea and Wick's theorem

A family declared with `ordering=SEA` is referred to a filled Fermi sea. The
first index after `CR`/`AN` labels the level, with $k > 0$ above and $k < 0$
below the Fermi level, so that $c^\dagger_k$ ($k>0$) and $c_k$ ($k<0$)
create excitations. Expectation values with symbolic $k$ contain step
functions:

```python
>>> cs = fermion("c", ordering=SEA)
>>> k1, k2, k3, k4 = snegfreeindexes("k1 k2 k3 k4")
>>> SimplifyKD(vevwick(cs(CR, k1, UP) * cs(CR, k2, UP) * cs(AN, k3, UP) * cs(AN, k4, UP)))
(-KroneckerDelta(k1, k3)*KroneckerDelta(k2, k4) + KroneckerDelta(k1, k4)*KroneckerDelta(k2, k3))*Heaviside(-k1)*Heaviside(-k2)
```

The level $k = 0$ is not assigned to either side.

## Isospin and parity

`transformQStoIS` turns a basis with good charge into a basis with good
isospin $I$. The isospin (charge SU(2)) operators are
$I^+_i = (-1)^{n_i} c^\dagger_{i\uparrow} c^\dagger_{i\downarrow}$,
$I^z_i = (n_i - 1)/2$; the total isospin is conserved for nearest-neighbour
hopping on a bipartite lattice at half filling when the sublattice indices
$n_i \in \{0, 1\}$ alternate. `quickISObasis` builds the $(I, S)$ basis of
highest-weight states directly:

```python
>>> iso = quickISObasis([c(1), c(2)], [0, 1])     # orbitals, sublattice indices
>>> [(qn, len(states)) for qn, states in iso]
[((1, 0), 1), ((1/2, 1/2), 2), ((0, 1), 1), ((0, 0), 2)]
```

The 6 multiplets contain $\sum (2I+1)(2S+1) = 16$ states. `transformtoLR`
adds the parity under a reflection of the list of orbitals as a quantum
number. For the Hubbard dimer the $Q = 0$, $S = 0$ subspace separates into
an odd state and two even states:

```python
>>> H = -t * hop(c(1), c(2)) + U * (hubbard(c(1)) + hubbard(c(2)))
>>> lr = transformtoLR(qsbasis([c(1), c(2)]), [c(1), c(2)])
>>> for qn, m in makematricesbzop(H, lr):
...     if qn[:2] == (0, 0):
...         print(qn, m.tolist())
(0, 0, -1) [[U]]
(0, 0, 1) [[U, -2*t], [-2*t, 0]]
```

Related tools: `orthogvc`, `orthogop` (Gram-Schmidt orthonormalisation of
states), `decomposevc`, `decomposeop`, `transformbasis`, `lrmap` and
`maporbitals` (exchange of orbitals in expressions), and
`makeallmatricesbzvc` for operators that change the quantum numbers.

## Schrieffer-Wolff transformation

`schriefferwolffmatrix(H0, V, pind, n)` eliminates the coupling between a
low-energy subspace P (basis states `pind`) and its complement to order $n$
in $V$, and returns the contributions of order $0, \ldots, n$ to the
effective Hamiltonian in P. For the half-filled Hubbard dimer, with P
spanned by the singly occupied configurations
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

The second-order term is the Heisenberg exchange
$J (\mathbf{S}_1 \cdot \mathbf{S}_2 - \tfrac14)$ with $J = 4t^2/U$; the
fourth-order term `terms[4]` has the same form with the coefficient
$-16 t^4/U^3$, in agreement with the expansion of the exact singlet energy
$(U - \sqrt{U^2 + 16 t^2})/2$. The matrices can be symbolic (with diagonal
`H0`) or numerical. The indices in `pind` are counted from 0. The operator
form `schriefferwolff` of SNEG, which works with projectors and operator
expressions, is not implemented.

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

## Conventions

- **Order of operator strings.** Bosons precede fermions; operators that
  create an excitation of the reference state precede those that annihilate
  one; within each group the order is by family name, `CR` before `AN`,
  then by the indices (numbers before symbols). SNEG uses Mathematica's
  canonical order instead, so equal operators may be printed with their
  terms in a different order or with factors exchanged.
- **Occupation-number vectors.** For modes $c^\dagger_1, \ldots, c^\dagger_n$
  in the order given to `makebasis`, each orbital contributing its spin-up
  mode followed by its spin-down mode,
  $|n_1 \ldots n_n\rangle = (c^\dagger_1)^{n_1} \cdots (c^\dagger_n)^{n_n} |0\rangle$.
  This is the convention of SNEG.
- **Charge.** $Q = N - n/2$, where $n$ is the number of modes; $Q = 0$ at
  half filling.
- **$(Q, S)$ bases** contain the highest-weight state $S_z = S$ of each
  multiplet, constructed as in Krishna-murthy, Wilkins and Wilson,
  Phys. Rev. B 21, 1003 (1980).
- **Scalar product** `scalarproductvc(a, b)` is conjugate-linear in `a`.

## Coming from SNEG

| SNEG (Mathematica) | pysneg |
|---|---|
| `snegfermionoperators[c, d]` | `c, d = snegfermionoperators("c", "d")` |
| `snegrealconstants[t, U]` | `t, U = snegrealconstants("t", "U")` |
| `c[CR, 1, UP]` | `c(CR, 1, UP)` |
| `nc[a, b]`, `a ~nc~ b` | `a * b` or `nc(a, b)` |
| `number[c[1]]`, `hop[c[1], c[2]]` | `number(c(1))`, `hop(c(1), c(2))` |
| `ordering[c] = SEA` | `c = fermion("c", ordering=SEA)` |
| `snegfermionoperators[{g, 3/2}]` | `g = fermion("g", spin=Rational(3, 2))` |
| `hamiltonian[Hubbard, c[], n, U, t, eps]` | `hamiltonian_hubbard(c(), n, U, t, eps)` |
| `hubbard[sites]` (threads over lists) | `[hubbard(s) for s in sites]` |
| `{qn, states}` lists | lists of `(qn, states)` tuples |
| `Simplify[expr]` | `expr.simplify()` |
| `quickISObasis[ops]` with `nnop[c[i]] = n` | `quickISObasis(ops, [n1, n2, ...])` |
| `bz /. lrmap[ops]` | `maporbitals(bz, lrmap(ops))` |
| `op2ndx`, `ndx2op`, index lists in `schriefferwolffmatrix`: counted from 1 | counted from 0 |

Differences in behaviour:

- Everything that is not an operator is a commuting scalar. SNEG keeps
  undeclared symbols as unevaluated factors inside `nc`.
- Operators need `CR`/`AN` as the first argument; `c(0, 1, UP)` is an
  orbital label, not a creation operator.
- The reference state of a family is fixed when it is declared. Two
  declarations with the same name but a different spin or reference state
  are different families, whose operators anticommute.
- `vev` and `vevwick` return SymPy scalars. They give the same result;
  `vev` uses the canonical order where that suffices.
- `UnitStep` corresponds to SymPy's `Heaviside`.
- The current Fock space is set by `makebasis` and by the basis generators,
  as in SNEG; vectors keep a reference to the space they were created in.

## Scope

The following parts of SNEG are not implemented: `sum` (symbolic sums over
indices), Majorana, spin and X operators, Grassmann numbers, Dirac kets and
phonon bases, the `NONE` ordering, `wick` and `dd` (normal-ordered
products as objects), the operator form of the Schrieffer-Wolff
transformation (`schriefferwolff`), quadratic forms and mean-field theory,
lattice and momentum-space tools, equations of motion, Green's functions
from equations of motion, and Lindblad equations.

## Tests

```
python -m pytest
```

The tests in `tests/test_analytic.py` check exact identities and known
results. `tests/test_oracle.py` compares pysneg with SNEG:
`tests/oracle/cases.json` lists equivalent inputs for both systems and
`tests/oracle/fixtures.json` holds the results computed by SNEG 2.2.2. Of
the 485 cases, 300 are products, conjugates, commutators and expectation
values of randomly chosen operators, written by the seeded generator
`tools/make_random_cases.py`. A
comparison passes when the difference of the two results vanishes after
ordering and simplification, so it does not depend on formatting or on the
ordering conventions. Running the tests does not require Mathematica.
Regenerating the reference results after adding cases does:

```
wolframscript -file tools/make_fixtures.wl /path/to/sneg.m
```

SNEG 2.2.2 leaves some expectation values unevaluated that pysneg evaluates,
for example `vev[nc[a[CR], a[CR]]]` for bosons and `vev` of strings that mix
bosons and fermions. Such inputs cannot serve as references with that
version; the script reports them as errors. For these strings the random
cases use `vevwick` as the SNEG reference.

## Performance

Time in seconds for an open Hubbard chain (`benchmarks/hubbard_chain.py`
and `benchmarks/hubbard_chain.wl`; Apple M1 Max, Python 3.12,
SymPy 1.14, Mathematica with SNEG 2.2.2):

| | 4 sites, pysneg | 4 sites, SNEG | 5 sites, pysneg | 5 sites, SNEG |
|---|---|---|---|---|
| `qsbasisvc` | 0.18 | 0.09 | 0.72 | 0.46 |
| `makematricesbzvc`, $(Q, S)$ basis | 0.23 | 1.7 | 1.1 | 24 |
| `makematricesbzvc`, $(Q, S_z)$ basis | 0.23 | 2.0 | 1.1 | 19 |
| `matrixrepresentationvcsparse`, full space | 0.15 | 1.6 | 0.31 | 11 |

Operators act on occupation-number vectors through bit operations, which is
why the matrix representations are faster than in SNEG. The algebra of
operator strings itself is not optimised for long strings.

## Citing

If you use pysneg, please cite the paper that describes SNEG:
R. Žitko, *SNEG – Mathematica package for symbolic calculations with
second-quantization-operator expressions*, Comput. Phys. Commun. 182,
2259–2264 (2011), [doi:10.1016/j.cpc.2011.05.013](https://doi.org/10.1016/j.cpc.2011.05.013).

## License

GNU General Public License, version 2 or, at your option, any later version.
See [`LICENSE`](LICENSE).
