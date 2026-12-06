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
  numerical);
- bases with isospin and parity quantum numbers, thermal averages and the
  Lehmann representation by exact diagonalisation;
- the Schrieffer-Wolff transformation for operator expressions (with
  projectors, also for lattice sums) and for matrices;
- equations of motion, Green's functions and spectral moments, and the
  Lindblad master equation;
- quadratic forms, Bogoliubov transformations, averages in Gaussian states,
  and mean-field decoupling with a self-consistent solver;
- Wick's theorem for operators, with normal-ordered products as objects;
- operators without automatic ordering, Grassmann numbers with Berezin
  integration, and coherent states of fermionic and bosonic modes;
- exponentials of operators with the Baker-Hausdorff relations, power
  series of functions of operators, and the placeholder `VACUUM` for the
  reference state in products;
- spin operators of any size, also with symbolic Cartesian components,
  Majorana fermions, Hubbard X-operators, and Dirac bras and kets with spin
  and phonon bases;
- symbolic sums over indices, Fourier transformation to momentum space,
  Bloch and BdG Hamiltonians, and finite periodic clusters;
- rewriting of an expression in terms of named operators (`SnegSimplify`).

Not included (see [Scope](#scope)): some auxiliary functions of SNEG.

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

`wick(expr)` is Wick's theorem in operator form,

$$A_1 \cdots A_m = {:}A_1 \cdots A_m{:} + \sum_{(ij)} \pm \langle A_i A_j \rangle\, {:}\cdots{:} + \sum_{(ij)(kl)} \pm \langle A_i A_j \rangle \langle A_k A_l \rangle\, {:}\cdots{:} + \cdots,$$

with sums over all sets of pairs $i < j$; the normal-ordered products
contain the remaining operators and the sign is the parity of the
permutation of the fermion operators. A normal-ordered product
${:}A_1 \cdots A_m{:}$ relative to the reference state is the object
`dd(A1, ..., Am)`:

```python
>>> wick(cs(CR, k1, UP) * cs(AN, k2, UP))
Heaviside(-k1)*KroneckerDelta(k1, k2) + dd(c(CR, k1, UP)*c(AN, k2, UP))
```

`dd` is linear, its expectation value is 0, and it is inert in products.
Inside the double dots the operators commute or anticommute without
contraction terms; they are kept in the canonical order, so
`dd(cs(AN, k1, UP), cs(CR, k2, UP))` is `-dd(c(CR, k2, UP)*c(AN, k1, UP))`.
For a density-density interaction between opposite spins the theorem gives
the residual interaction, the Hartree terms and the Hartree energy (there
are no exchange terms):

```python
>>> x = cs(CR, k1, UP) * cs(AN, k2, UP) * cs(CR, k3, DO) * cs(AN, k4, DO)
>>> w = wick(x)
>>> w
Heaviside(-k1)*Heaviside(-k3)*KroneckerDelta(k1, k2)*KroneckerDelta(k3, k4) - dd(c(CR, k1, UP)*c(CR, k3, DO)*c(AN, k2, UP)*c(AN, k4, DO)) + Heaviside(-k3)*KroneckerDelta(k3, k4)*dd(c(CR, k1, UP)*c(AN, k2, UP)) + Heaviside(-k1)*KroneckerDelta(k1, k2)*dd(c(CR, k3, DO)*c(AN, k4, DO))
>>> ddreplace(w, lambda X: 0) == vevwick(x), ddexpand(w) == x
(True, True)
```

`ddreplace(expr, f)` replaces every `dd(X)` by `f(X)`; dropping the
normal-ordered products gives the expectation value. `ddexpand` writes them
as explicit operators with the inverse of the theorem,
${:}AB{:} = AB - \langle AB \rangle$ for two operators, and so gives back
the product. Sums are expanded term by term: the band energy is
$\sum_k \epsilon_k c^\dagger_k c_k = \sum_k \epsilon_k {:}c^\dagger_k c_k{:}
+ \sum_k \epsilon_k \theta(-k)$,

```python
>>> import sympy as sp
>>> k = snegfreeindexes("k")
>>> epsk = sp.Function("epsilon")
>>> wick(sum(epsk(k) * cs(CR, k, UP) * cs(AN, k, UP), k))
sum(epsilon(k)*Heaviside(-k), [k]) + sum(epsilon(k)*dd(c(CR, k, UP)*c(AN, k, UP)), [k])
```

For levels of definite sign and for the empty band the canonical order of a
product is already its normal order, and `wick` only marks it as such;
contractions arise for levels of undetermined sign.

### Operators without automatic ordering

A family declared with `ordering=NONE` is not brought to the canonical
order. Products of its operators are kept as they are written, and other
fermion (boson) operators are not moved past them; only
$(c^\dagger)^2 = c^2 = 0$ is applied to adjacent identical fermion
operators. The reference state is the empty band, so that `vev`, `vevwick`,
`wick`, `ap` and the matrix representations give the same results as for an
ordered family. This keeps an expression in a chosen form, for instance to
follow a derivation step by step:

```python
>>> e = snegspinlessfermionoperators("e", ordering=NONE)
>>> x = e(AN, 1) * e(CR, 1) * e(AN, 2) * e(CR, 2)
>>> x, vev(x)
(e(AN, 1)*e(CR, 1)*e(AN, 2)*e(CR, 2), 1)
>>> wick(e(AN, 1) * e(CR, 1))
1 - dd(e(CR, 1)*e(AN, 1))
```

Equal operators can now have different forms, and `==` compares the forms.
`withordering(expr)` writes the expression with the ordered family of the
same name (as declared by `snegspinlessfermionoperators("e")`) and brings
it to the canonical order, which is unique:

```python
>>> withordering(x)
1 - e(CR, 1)*e(AN, 1) - e(CR, 2)*e(AN, 2) - e(CR, 1)*e(CR, 2)*e(AN, 1)*e(AN, 2)
>>> e(AN, 1) * e(CR, 1) == 1 - e(CR, 1) * e(AN, 1)
False
>>> withordering(e(AN, 1) * e(CR, 1)) == withordering(1 - e(CR, 1) * e(AN, 1))
True
```

`withordering(expr, SEA)` uses the Fermi sea as the reference state of the
ordered family. The functions that read the structure of ordered products
(`quadraticform`, `blochhamiltonian`, `bdghamiltonian`, `spectralmoments`,
`eomclosure`, `greensfunction`, `lindbladclosure`, `schriefferwolff`,
`eigenoperators`) raise an error for operators without automatic ordering;
apply `withordering` first.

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

A change of the single-particle levels, $n_i = \sum_j M_{ij} o_j$ with a
unitary matrix M, is applied with `snegold2newrules`; for the even and odd
orbitals of a dimer the hopping becomes diagonal:

```python
>>> even, odd = snegfermionoperators("e o")
>>> M = sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)
>>> replaceops(hop(c(1), c(2)), snegold2newrules([c(1), c(2)], [even(), odd()], M))
e(CR, DO)*e(AN, DO) + e(CR, UP)*e(AN, UP) - o(CR, DO)*o(AN, DO) - o(CR, UP)*o(AN, UP)
```

`spindown(v)` applies the total spin-lowering operator to a state in
creation-operator form and normalises the result, and `fixspin(v, S, m)`
gives the member with $S_z = m$ of the multiplet whose highest-weight state
is v. `SU2basistensorproduct` couples the multiplets of two bases with
Clebsch-Gordan coefficients; its arguments are the two bases, functions
that give the spin of a subspace from its quantum numbers, the function for
the quantum numbers of the coupled states (`qscombinefnc`: $(Q_1 + Q_2,
S)$, `qsspincombinefnc`: $(Q_1, S)$) and the functions that lower the
states (`fixspin`, or `fixspinket` for spin kets). An orbital coupled to a
spin 1/2 gives the singlet and the triplet of the Kondo problem:

```python
>>> fixspin(c(CR, 1, UP) * c(CR, 2, UP), 1, 0)
sqrt(2)/2*c(CR, 1, DO)*c(CR, 2, UP) + sqrt(2)/2*c(CR, 1, UP)*c(CR, 2, DO)
>>> bz = SU2basistensorproduct(qsbasis([c()]), [spinbasis(sp.Rational(1, 2))[0]],
...                            lambda q: q[-1], lambda q: q[0],
...                            qsspincombinefnc, fixspin, fixspinket)
>>> bz[1], bz[2]
(((0, 0), [-sqrt(2)/2*c(CR, DO)*ket(1/2) + sqrt(2)/2*c(CR, UP)*ket(-1/2)]), ((0, 1), [c(CR, UP)*ket(1/2)]))
```

Further tools: `quickDBL` and `quickDBLSZ` (product bases of two
subsystems with separate charge or isospin quantum numbers), `mapbasis`,
`appendquantumnumber`, `spinlessbasis` (states without spin-down
electrons), and `remove1state`, `removestates` (orthogonal complement of
given vectors).

Operators with a phase: `hopphi(c(1), c(2), phi)` is the hopping
$\sum_\sigma (e^{i\phi} c^\dagger_{1\sigma} c_{2\sigma} + \mathrm{h.c.})$,
and `currentphi(c(1), c(2), phi)` the particle current into orbital 1,
$j = dN_1/dt = i[H, N_1]$; `current` is the case $\phi = 0$. Both take
the spin projection as an optional last argument. `spinfliphopphi` is the
hopping with a spin flip, `genanhop(t, c(1), c(2))` the pairing
$t\,(c^\dagger_{1\uparrow} c^\dagger_{2\downarrow} - c^\dagger_{1\downarrow}
c^\dagger_{2\uparrow}) + \mathrm{h.c.}$ with a complex amplitude, and
`projectorEphi(c(), phi)`, `projectorOphi(c(), phi)` project on the states
$(|0\rangle \pm e^{-i\phi}|2\rangle)/\sqrt2$ of an orbital
(`projectorE`, `projectorO` for $\phi = 0$).

```python
>>> phi = snegrealconstants("phi")
>>> hopphi(c(1), c(2), phi, UP)
exp(I*phi)*c(CR, 1, UP)*c(AN, 2, UP) + exp(-I*phi)*c(CR, 2, UP)*c(AN, 1, UP)
>>> currentphi(c(1), c(2), phi) == sp.I * komutator(hopphi(c(1), c(2), phi), number(c(1)))
True
```

## Schrieffer-Wolff transformation

For $H = H_0 + V$ and a projector $P$ that commutes with $H_0$
($Q = 1 - P$), the transformation $H_\mathrm{eff} = e^{S} H e^{-S}$ with an
anti-Hermitian, block-off-diagonal generator $S = S_1 + S_2 + \ldots$
($S_n$ of order $n$ in $V$) removes the coupling between the subspaces of
$P$ and $Q$ order by order. `schriefferwolff(H0, V, P, n)` returns the list
$[P H_0 P,\ P V P,\ P H_\mathrm{eff}^{(2)} P, \ldots,
P H_\mathrm{eff}^{(n)} P]$ of operator expressions. In lowest order,
$[H_0, S_1] = P V Q + Q V P$ and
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

A band is written with a [symbolic sum](#symbolic-sums),
`sum(epsk(k) * number(c(k)), k)` with `sum(Vk(k) * hop(d(), c(k)), k)` as
the perturbation; the result then contains double sums over the momenta.
`eigenoperators(O, H0)` gives the decomposition of an operator into
eigenoperators of $H_0$ that the transformation is based on, e.g.
$d^\dagger_\uparrow = d^\dagger_\uparrow (1 - n_\downarrow) +
d^\dagger_\uparrow n_\downarrow$ with the energies $\epsilon$ and
$\epsilon + U$:

```python
>>> eigenoperators(d(CR, UP), eps * number(d()) + U * hubbard(d()))
[(U + epsilon, -d(CR, DO)*d(CR, UP)*d(AN, DO)), (epsilon, d(CR, UP) + d(CR, DO)*d(CR, UP)*d(AN, DO))]
```

For a translation-invariant Hamiltonian written as sums over a lattice
index (see [Momentum space and lattices](#momentum-space-and-lattices)),
the projector can be given as a rule `(c, f)`: the local projector
`f(c(R))` on every site. This form is available to second order. The
Hubbard chain at half filling gives the Heisenberg chain, and the rule
`(c, lambda o: 1 - hubbard(o))` (no doubly occupied sites) the $t$-$J$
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
$z \langle\langle A; B \rangle\rangle = \langle [A, B]_\eta \rangle +
\langle\langle [A, H]; B \rangle\rangle$, with the anticommutator
($\eta = +1$) if $A$ is odd in the fermion operators and the commutator
otherwise. `eomclosure(A, H)` generates the operators $O_i$ that appear
when $A$ is commuted repeatedly with $H$, and the matrix $M$ with
$[O_i, H] = \sum_j M_{ij} O_j$; `greensfunction(A, B, H, z)` solves the
resulting linear equations, $G_{AB}(z) = a \cdot (z - M)^{-1} \cdot N$ with
$N_i = \langle [O_i, B]_\eta \rangle$. For the Hubbard atom
$H = \epsilon n + U n_\uparrow n_\downarrow$ two operators suffice:

```python
>>> import sympy
>>> z = snegcomplexconstants("z")
>>> H = eps * number(d()) + U * hubbard(d())
>>> eomclosure(d(AN, UP), H)[0]
[d(AN, UP), d(CR, DO)*d(AN, DO)*d(AN, UP)]
>>> G = greensfunction(d(AN, UP), d(CR, UP), H, z)
>>> n = avg(number(d(), DO))
>>> sympy.simplify(G - (1 - n) / (z - eps) - n / (z - eps - U))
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
$\dot\rho = -i[H, \rho] + \sum_k \gamma_k (L_k \rho L_k^\dagger -
\tfrac12 \{L_k^\dagger L_k, \rho\})$, with the jump operators given as a
list of pairs $(\gamma_k, L_k)$, `lindbladadjoint(A, H, jumps)` is the
right-hand side of the equation of motion of an observable. A level that
exchanges particles with a reservoir:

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

## Quadratic Hamiltonians and mean-field theory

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
>>> sympy.simplify(gaussianaverage(c(AN, 1, DO) * c(AN, 1, UP), H, [c(1)], 0))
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

## Spin operators

`S = snegspinoperators("S", size=Rational(1, 2))` declares spin operators
`S(j..., SPININDEXz)` with the component (`SPININDEXx`, `y`, `z`, `p`, `m`
for $S^x, S^y, S^z, S^+, S^-$) as the last argument; `S(j...)` without a
component labels the site. Spins on different sites commute, and spin
operators commute with fermions and bosons. Products on one site are
reduced with the declared size, which can also be a symbol; without a size
only the su(2) commutation relations are used.

```python
>>> S = snegspinoperators("S", size=Rational(1, 2))
>>> T = snegspinoperators("T", size=1)
>>> G = snegspinoperators("G")
>>> S(1, SPININDEXx) * S(1, SPININDEXy)
I/2*S(1, SPININDEXz)
>>> T(1, SPININDEXz)**3, spinspin(T(1), T(1))
(T(1, SPININDEXz), 2)
>>> komutator(G(1, SPININDEXx), G(1, SPININDEXy))
I*G(1, SPININDEXz)
```

For a declared size the result is unique: same-site products are written as
$\sum p(S^z) (S^\pm)^a$ (for spin 1/2 as a single Pauli matrix), so equal
operators have equal expressions. `spincomponents(expr, "ZPM" | "XYZ")`
converts between the component sets. `spinx`, `spiny`, `spinz`, `spinplus`,
`spinminus` and `spinspin` accept spin sites as well as fermionic orbitals,
so that `spinspin(S(), c())` is a Kondo exchange term.

Matrices of a spin Hamiltonian on a cluster, here the four-site
antiferromagnetic Heisenberg ring with its lowest energy in each sector of
total $S^z$:

```python
>>> H = spinspin(S(1), S(2)) + spinspin(S(2), S(3)) + spinspin(S(3), S(4)) + spinspin(S(4), S(1))
>>> [(qn, min(m.eigenvals())) for qn, m in spinclustermatrices(H, [S(1), S(2), S(3), S(4)])]
[((-2,), 1), ((-1,), -1), ((0,), -2), ((1,), -1), ((2,), 1)]
```

Representations by other particles are `jordanwigner`, `holsteinprimakoff`
(expansion to a given number of boson operators, exact in $s$),
`schwingerbosons` and `abrikosov`:

```python
>>> f = snegspinlessfermionoperators("f")
>>> jordanwigner(S(1, SPININDEXp) * S(2, SPININDEXm) + S(2, SPININDEXp) * S(1, SPININDEXm),
...              S, f, [(1,), (2,)])
f(CR, 1)*f(AN, 2) + f(CR, 2)*f(AN, 1)
```

`spintensor(k, q, site)` gives the spherical tensors $T_k^q$,
`stevens(k, q, site)` the Stevens operators $O_k^q$ (`stevens(2, 0, T(1))`
is $3 (S^z)^2 - 2$), and `rotatespin(expr, S, R)` rotates the spin vectors
by a 3×3 matrix.

Symbolic Cartesian components are declared with `snegspincomponentindexes`;
they take the values 1, 2, 3 ($x$, $y$, $z$) and can be summed over.
Commutators are then written with the Levi-Civita symbol `levicivita`,
$[S^\alpha_i, S^\beta_j] = i \delta_{ij} \sum_\gamma
\varepsilon_{\alpha\beta\gamma} S^\gamma_i$, with a new summation index:

```python
>>> al, be = snegspincomponentindexes("alpha beta")
>>> komutator(G(1, al), G(1, be))
sum(-I*levicivita(alpha, alpha1, beta)*G(1, alpha1), [alpha1])
>>> H = sum(G(1, al) * G(2, al), al)                 # Heisenberg exchange
>>> komutator(H, G(1, be))                           # i (S_1 x S_2)^beta
sum(I*levicivita(alpha, alpha1, beta)*G(1, alpha)*G(2, alpha1), [alpha, alpha1])
>>> komutator(H, G(1, be) + G(2, be))                # the total spin is conserved
0
>>> spincomponents(H)
G(1, SPININDEXz)*G(2, SPININDEXz) + 1/2*G(1, SPININDEXp)*G(2, SPININDEXm) + 1/2*G(1, SPININDEXm)*G(2, SPININDEXp)
```

`spincomponents` writes out the sums over the components; a sum over a
component that does not occur in the summand gives a factor 3. Products of
operators with symbolic components on a common site are kept in the given
order, since their commutator is a sum; `komutator` evaluates commutators of
such products from those of the single operators. `levicivita(a, b, c)` is
evaluated for numbers, vanishes for repeated arguments, and its symbolic
arguments are sorted with the sign of the permutation.

## Majorana fermions and X-operators

Majorana operators `g = snegmajoranaoperators("g")` are Hermitian, with
$\{\gamma_i, \gamma_j\} = \delta_{ij}$, i.e. $\gamma^2 = 1/2$; they
anticommute with other fermions.

The Hubbard operators $X^{ab}_j = |a\rangle\langle b|_j$ of a site with the
states `"0"`, `"UP"`, `"DO"`, `"2"` are declared with
`X = snegxoperators("X")` and written `X(j, a, b)`. Operators that change
the fermion parity anticommute on different sites.
`snegxoperators("Y", states, parities)` declares another set of states.

```python
>>> X = snegxoperators("X")
>>> X(1, "0", "UP") * X(1, "UP", "2"), X(1, "0", "UP") * X(1, "DO", "2")
(X(1, '0', '2'), 0)
```

`fermionstox(expr, c, X)` and `xtofermions(expr, X, c)` convert between
fermion operators and X-operators ($c^\dagger_\uparrow = X^{\uparrow 0} +
X^{2\downarrow}$, $c^\dagger_\downarrow = X^{\downarrow 0} -
X^{2\uparrow}$), `xoperator(c(j), a, b)` is a single X-operator in terms of
fermions, and `xtospin` maps the singly occupied sector to spin-1/2
operators.

## Grassmann numbers and coherent states

`sneggrassmanconstants` declares Grassmann numbers, anticommuting constants
with $\xi\eta = -\eta\xi$ and $\xi^2 = 0$. They anticommute with fermionic
operators (fermions, Majorana operators, X-operators that change the
fermion parity) and commute with bosons, spins, bras and kets; in products
they are moved to the left of the operators. The conjugate $\bar\xi$,
`conj(xi)`, is an independent generator, and
$\overline{\xi\eta} = \bar\eta\bar\xi$.

```python
>>> xi, eta = sneggrassmanconstants("xi eta")
>>> xi * eta + eta * xi, xi * xi, c(CR, 1, UP) * xi, conj(xi * eta)
(0, 0, -xi*c(CR, 1, UP), conj(eta)*conj(xi))
>>> vev(c(AN, 1, UP) * xi * c(CR, 1, UP))
-xi
```

Expectation values keep the Grassmann numbers as factors; the result is
then an operator expression without operators instead of a SymPy scalar.

`berezin(x, v1, v2, ...)` is the Berezin integral
$\int dv_1 \int dv_2 \cdots\, x$, defined by $\int d\xi\, 1 = 0$ and
$\int d\xi\, \xi = 1$. The variable is moved to the left of its term, next
to the differential, before it is removed, $\int d\xi\, \eta\xi = -\eta$,
and the integral over the last variable is evaluated first:

```python
>>> berezin(xi, xi), berezin(eta * xi, xi), berezin(xi * eta, xi, eta)
(1, -eta, -1)
```

`grassmanexp(x)` is the exponential function, a finite series because the
Grassmann part of x is nilpotent. With this convention the Gaussian
integral is
$\int \prod_i d\bar\xi_i\, d\xi_i\, \exp(-\sum_{ij} \bar\xi_i A_{ij} \xi_j) = \det A$:

```python
>>> a11, a12, a21, a22 = sp.symbols("a11 a12 a21 a22")
>>> action = (a11 * conj(xi) * xi + a12 * conj(xi) * eta
...           + a21 * conj(eta) * xi + a22 * conj(eta) * eta)
>>> berezin(grassmanexp(-action), conj(xi), xi, conj(eta), eta)
a11*a22 - a12*a21
```

`coh(xi, f())` is the operator that creates the coherent state of a
fermionic mode from the reference state,
$|\xi\rangle = e^{-\bar\xi\xi/2} e^{-\xi f^\dagger} |0\rangle
= (1 + \tfrac12 \xi\bar\xi - \xi f^\dagger)|0\rangle$. It is an eigenstate
of the annihilation operator, $f|\xi\rangle = \xi|\xi\rangle$, with the
overlaps $\langle\eta|\xi\rangle = \exp(-\bar\eta\eta/2 - \bar\xi\xi/2
+ \bar\eta\xi)$ and the resolution of the identity
$\int d\bar\xi\, d\xi\, |\xi\rangle\langle\xi| = 1$, where
$|0\rangle\langle 0| = f f^\dagger$:

```python
>>> s = coh(xi, f())
>>> s
1 + 1/2*xi*conj(xi) - xi*f(CR)
>>> zeroonvac(f(AN) * s) == zeroonvac(xi * s)
True
>>> vev(conj(coh(eta, f())) * s) == grassmanexp(
...     -conj(eta) * eta / 2 - conj(xi) * xi / 2 + conj(eta) * xi)
True
>>> berezin(s * f(AN) * f(CR) * conj(s), conj(xi), xi)
1
```

Grassmann numbers have no matrix representation; `ap` and the matrix
functions raise an error for them.

## Exponentials of operators and the reference state

`exp(X)` is the exponential of an operator expression (for a scalar it is
`sympy.exp`). It is evaluated if X is nilpotent or if $X^2 = t$ is a
number, $e^X = \cosh\sqrt t + X \sinh\sqrt t/\sqrt t$, as for the
operators of a spin 1/2 or of a single fermionic mode:

```python
>>> a = snegbosonoperators("a")
>>> alpha, beta = snegcomplexconstants("alpha beta")
>>> th, eps, t = snegrealconstants("theta epsilon t")
>>> exp(alpha * c(CR, 1, UP)), exp(th * (f(CR) + f(AN)))
(1 + alpha*c(CR, 1, UP), cosh(theta) + sinh(theta)*f(CR) + sinh(theta)*f(AN))
>>> exp(sp.I * th * S(1, SPININDEXz))
cos(theta/2) + 2*I*sin(theta/2)*S(1, SPININDEXz)
```

Otherwise the exponential is a factor of the operator products. Other
operators are not moved past it, except by the following relations, which
are applied when a product is formed (B stands for the operators between
or next to the exponentials):

- $e^Y e^X = e^{Y+X}$ if $[Y, X] = 0$, and $e^Y e^X = e^{Y+X+[Y,X]/2}$ if
  $[Y, X]$ commutes with X and Y;
- $e^Y B e^{-Y} = B + [Y, B] + \tfrac{1}{2!}[Y, [Y, B]] + \ldots$ if the
  series ends, $e^Y B e^{-Y} = e^\kappa B$ if $[Y, B] = \kappa B$, and
  $e^Y B e^{-Y} = \cosh\sqrt\kappa\, B + (\sinh\sqrt\kappa/\sqrt\kappa)\,
  [Y, B]$ if $[Y, [Y, B]] = \kappa B$;
- $B e^X = e^X B$ if $[X, B] = 0$, and $B e^X = e^X (B - [X, B])$ if
  $[X, [X, B]] = 0$;
- $e^Y B e^{-Y} = B e^{-2Y}$ if $\{Y, B\} = 0$, and
  $e^Y B e^{-Y} = (B + \{Y, B\}) e^{-2Y}$ if $\{Y, \{Y, B\}\} = 0$.

```python
>>> exp(alpha * a(CR)) * exp(beta * a(CR))
exp((alpha + beta)*a(CR))
>>> exp(alpha * a(CR)) * exp(beta * a(AN))
exp(-alpha*beta/2)*exp(alpha*a(CR) + beta*a(AN))
>>> a(AN) * exp(alpha * a(CR))
alpha*exp(alpha*a(CR)) + exp(alpha*a(CR))*a(AN)
>>> a(AN) * exp(th * a(CR) * a(AN))
a(AN)*exp(theta*a(CR)*a(AN))
```

The displacement operator of a harmonic oscillator,
$D(\alpha) = e^{\alpha a^\dagger - \bar\alpha a}$, shifts the operators,
$D^\dagger a D = a + \alpha$; the time evolution with
$H = \epsilon a^\dagger a$ gives a phase; the rotation generated by
$A = \theta (f_1^\dagger f_2 - f_2^\dagger f_1)$ mixes two levels:

```python
>>> X = alpha * a(CR) - conj(alpha) * a(AN)
>>> exp(-X) * a(AN) * exp(X), exp(-X) * a(CR) * a(AN) * exp(X)
(alpha + a(AN), alpha*conjugate(alpha) + alpha*a(CR) + conjugate(alpha)*a(AN) + a(CR)*a(AN))
>>> H = eps * a(CR) * a(AN)
>>> exp(sp.I * t * H) * a(AN) * exp(-sp.I * t * H)
exp(-I*epsilon*t)*a(AN)
>>> A = th * (f(CR, 1) * f(AN, 2) - f(CR, 2) * f(AN, 1))
>>> exp(A) * f(CR, 1) * exp(-A)
cos(theta)*f(CR, 1) - sin(theta)*f(CR, 2)
```

The exponent can contain symbolic sums. For free bosons,
$H = \sum_k \epsilon_k a^\dagger_k a_k$, the Heisenberg operator is
$e^{iHt} a_q e^{-iHt} = e^{-i\epsilon_q t} a_q$:

```python
>>> Hs = sum(sp.Function("epsilon")(k) * a(CR, k) * a(AN, k), k)
>>> exp(sp.I * t * Hs) * a(AN, q) * exp(-sp.I * t * Hs)
exp(-I*t*epsilon(q))*a(AN, q)
```

A product for which none of the relations applies is kept as written.
`snegSeries(f, X, n)` is the Taylor series of the function f to order n
(default 5) with the powers of the operator expression X, and
`snegSeries(expr, n)` replaces the exponentials in an expression by their
series:

```python
>>> snegSeries(exp(th * a(CR) * a(AN)), 2)
1 + (theta**2/2 + theta)*a(CR)*a(AN) + theta**2/2*a(CR)*a(CR)*a(AN)*a(AN)
>>> snegSeries(sp.sin, f(CR) + f(AN), 3)
5/6*f(CR) + 5/6*f(AN)
```

`VACUUM` stands for the reference state $|0\rangle$ in a product and
`conj(VACUUM)` for $\langle 0|$. A product vanishes if an operator that
annihilates the reference state stands to the left of `VACUUM`, or an
operator that creates an excitation to the right of `conj(VACUUM)`, and
`conj(VACUUM) * X * VACUUM` is the expectation value of a product X of
fermion and boson operators. Operators are not moved past the placeholders
(Grassmann numbers are).

```python
>>> c(AN, 1, UP) * VACUUM, conj(VACUUM) * c(CR, 1, UP), conj(VACUUM) * VACUUM
(0, 0, 1)
>>> conj(VACUUM) * a(AN) * a(AN) * a(CR) * a(CR) * VACUUM
2
```

For an exponential next to the reference state, the exponent is split as
$X = C + A$ with $A|0\rangle = 0$. If $[A, C]$ is a number,
$e^{C+A} B|0\rangle = e^{[A,C]/2}\, e^C (e^A B e^{-A})|0\rangle$, and
correspondingly for $\langle 0|$. The displaced vacuum is the coherent
state:

```python
>>> exp(X) * VACUUM
exp(-alpha*conjugate(alpha)/2)*exp(alpha*a(CR))*VACUUM
>>> conj(VACUUM) * exp(X) * VACUUM
exp(-alpha*conjugate(alpha)/2)
```

For a bosonic mode, `coh(alpha, a())` is the operator
$e^{-|\alpha|^2/2} e^{\alpha a^\dagger}$ that creates the coherent state
$|\alpha\rangle$ from the reference state, with
$a|\alpha\rangle = \alpha|\alpha\rangle$,
$\langle\alpha|a^\dagger a|\alpha\rangle = |\alpha|^2$ and
$\langle\beta|\alpha\rangle = \exp(-|\alpha|^2/2 - |\beta|^2/2 +
\bar\beta\alpha)$:

```python
>>> ka, kb = coh(alpha, a()) * VACUUM, coh(beta, a()) * VACUUM
>>> a(AN) * ka == alpha * ka
True
>>> conj(ka) * a(CR) * a(AN) * ka
alpha*conjugate(alpha)
>>> (conj(kb) * ka).simplify()
exp(-alpha*conjugate(alpha)/2 + alpha*conjugate(beta) - beta*conjugate(beta)/2)
>>> kf = coh(xi, f()) * VACUUM
>>> f(AN) * kf == xi * kf, conj(kf) * kf
(True, 1)
```

Exponentials have no matrix representation, and `vev` does not accept
them; use `VACUUM` or `snegSeries`. `ap(X, VACUUM)` applies X to the
vector `vacuum()` of the current Fock space.

## Bras, kets and phonons

`ket(i, j, ...)` and `bra(i, j, ...)` are Dirac kets and bras with one slot
per degree of freedom; `None` marks a slot that a factor does not act on.
Bras and kets are contracted, and kets of different slots are combined:

```python
>>> bra(1) * ket(1), ket(1, None) * ket(None, 2)
(1, ket(1, 2))
```

They serve to add spins and oscillators to fermionic bases, in operator
form (`qszbasis`, with matrices by `makematricesbzop`) or with
occupation-number vectors (`qszbasisvc`, `makematricesbzvc`).
`spinketbraX(s)`, ...,
`spinketbraOPS(s)` are the spin operators of a spin $s$ in terms of
$|m\rangle\langle m'|$, `spinbasis` and `QSZaddspinket` build the bases, and
`spinketbrarules(sites)` replaces declared spin operators by their bra-ket
form. The Kondo model with one conduction orbital, $H = J\,\mathbf{S}\cdot
\mathbf{s}$, has the singlet at $-3J/4$ and the triplet at $J/4$:

```python
>>> J = snegrealconstants("J")
>>> HK = J * (S(SPININDEXz) * spinz(c())
...           + (S(SPININDEXp) * spinminus(c()) + S(SPININDEXm) * spinplus(c())) / 2)
>>> bz = QSZaddspinket(qszbasis([c()]), [Rational(1, 2)])
>>> bz[3]
((0, 0), [c(CR, DO)*ket(1/2), c(CR, UP)*ket(-1/2)])
>>> makematricesbzop(replaceops(HK, spinketbrarules([S()])), bz)[3]
((0, 0), Matrix([
[-J/4,  J/2],
[ J/2, -J/4]]))
```

An occupation-number vector can carry a ket as its last entry,
`vc(1, 0, ket(Rational(1, 2)))`. Fermion operators act on the occupations,
bras and kets on the ket, and scalar products contract the kets:

```python
>>> bzvc = QSZaddspinket(qszbasisvc([c()]), [Rational(1, 2)])
>>> bzvc[3]
((0, 0), [vc(0, 1, ket(1/2)), vc(1, 0, ket(-1/2))])
>>> ap(replaceops(HK, spinketbrarules([S()])), vc(1, 0, ket(-Rational(1, 2))))
J/2*vc(0, 1, ket(1/2)) - J/4*vc(1, 0, ket(-1/2))
>>> makematricesbzvc(replaceops(HK, spinketbrarules([S()])), bzvc) == \
...     makematricesbzop(replaceops(HK, spinketbrarules([S()])), bz)
True
```

Oscillators with at most `nph` quanta are described by `phononbasis`,
`phononnumber`, `phononplus`, `phononminus` and `phononx`
($a^\dagger + a$); `transformtoPH(bz, [nph])` forms the product basis, e.g.
for the Holstein model. The cutoff appears in the commutator:
`komutator(phononminus(2), phononplus(2))` is
`ket(0)*bra(0) + ket(1)*bra(1) - 2*ket(2)*bra(2)`.

By default the kets are orthonormal. `addbraketrule(rule)` defines other
scalar products: `rule(b, k)` receives the slots of the bra and of the ket
and returns $\langle b|k\rangle$, or `None` for a pair that it does not
cover, which is then passed to the rules defined before and finally to the
default. The rules apply in operator products, in `ap` and `scalarproductvc`
for vectors with kets, and in the matrix representations.
`clearbraketrules()` removes them. For the coherent states of an
oscillator, written here as `ket("coh", alpha)`,
$\langle\alpha|\beta\rangle = \exp(-|\alpha|^2/2 - |\beta|^2/2 +
\bar\alpha\beta)$:

```python
>>> @addbraketrule
... def overlap(b, k):
...     if b[0] == "coh" and k[0] == "coh":
...         return sp.exp(-abs(b[1])**2 / 2 - abs(k[1])**2 / 2 + sp.conjugate(b[1]) * k[1])
>>> bra("coh", 1) * ket("coh", 2), bra("coh", 1) * ket("coh", 1), bra("n", 1) * ket("n", 2)
(exp(-1/2), 1, 0)
>>> clearbraketrules()
>>> bra("coh", 1) * ket("coh", 2)
0
```

## Symbolic sums

`sum(expr, k, sigma)` is a sum over symbolic indices. Sums are part of
operator expressions: products rename clashing summation indices, Kronecker
deltas of summation indices are summed, and factors that do not depend on
the indices are taken out.

```python
>>> import sympy as sp
>>> k, q, sigma = snegfreeindexes("k q sigma")
>>> eps = sp.Function("epsilon")
>>> H = sum(eps(k) * c(CR, k, sigma) * c(AN, k, sigma), k, sigma)
>>> komutator(H, c(CR, q, UP))
epsilon(q)*c(CR, q, UP)
>>> N = sum(c(CR, k, sigma) * c(AN, k, sigma), k, sigma)
>>> N * N
sum(c(CR, k, sigma)*c(AN, k, sigma), [k, sigma]) + sum(-c(CR, k, sigma)*c(CR, k1, sigma1)*c(AN, k, sigma)*c(AN, k1, sigma1), [k, k1, sigma, sigma1])
>>> komutator(H, N)
0
```

Sums over the same indices are collected automatically, and the names
`k, k1, ...` of the indices are brought to a standard order. Sums that
differ in the names of their indices ($\sum_k n_k$ and $\sum_q n_q$) are
combined by `sumCollect` and by `sumSimplify`. Sums of scalars are SymPy
objects (`ScalarSum`), returned for example by
`vev(sum(eps(k) * c(CR, k, UP) * c(AN, k, UP), k))` for operators referred
to the Fermi sea. For a list or a generator, `sum` is the built-in function
of Python.

Further tools: `sumAbstractIndex(expr, "i")` renames the summation indices
of all sums to the standard names `i, i1, ...`, so that sums which differ
only in the names of their indices become equal; `sumNameIndex(expr, "i",
[q, k])` names these indices again. `sumThread([A, B], k)` sums each element
of a list, and `sum2list(expr)` is the list of the terms of an expression.

```python
>>> D = sum(number(c(k)), k) - sum(number(c(q)), q)
>>> D == 0, sumAbstractIndex(D, "i") == 0
(False, True)
>>> X = sum(eps(k) * c(CR, k, UP) * c(AN, q, UP), k, q)
>>> sumAbstractIndex(X, "i")
sum(epsilon(i)*c(CR, i, UP)*c(AN, i1, UP), [i, i1])
>>> sumNameIndex(sumAbstractIndex(X, "i"), "i", [q, k])
sum(epsilon(q)*c(CR, q, UP)*c(AN, k, UP), [k, q])
>>> sumThread([number(c(k), UP), eps(k)], k)
[sum(c(CR, k, UP)*c(AN, k, UP), [k]), sum(epsilon(k), [k])]
```

## Named operators in an expression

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

## Momentum space and lattices

Unit cells and crystal momenta of a periodic lattice with $N_s$ cells are
labelled by indices declared with `sneglatticeindexes` and
`snegmomentumindexes`; displacements are integers (in one dimension) or
lattice vectors declared with `sneglatticevectors`. The convention is

$$c_{R\alpha\sigma} = N_s^{-1/2} \sum_k e^{i k\cdot R}\, c_{k\alpha\sigma},$$

with the site or momentum label as the first index after `CR`/`AN`. The
Bloch phase $e^{i k\cdot R}$ is the SymPy expression `exp(I*k*R)`, in which
the product of a momentum and a lattice label stands for the scalar product;
`blochphaseexp` substitutes components. On these index sets, sums of phases
give $N_s\,\delta$, Kronecker deltas of linear combinations are solved
($\sum_k \delta_{p,k+q} f(k) = f(p - q)$), and summation variables can be
shifted (`sumShift`; `sumSimplify` brings shifts to a standard form). Sums
with operators referred to the Fermi sea are not shifted.

```python
>>> c, ck = snegfermionoperators("c ck")
>>> f, fk = snegspinlessfermionoperators("f fk")
>>> t, U, mu, Delta = snegrealconstants("t U mu Delta")
>>> Ns = snegpositiveconstants("N_s")
>>> R = sneglatticeindexes("R", Ns)
>>> k, p, q = snegmomentumindexes("k p q", Ns)
>>> a1, a2 = sneglatticevectors("a1", "a2")
>>> H = -t * sum(hop(c(R), c(R + 1)), R) + U * sum(hubbard(c(R)), R)
>>> Hk = fourier(H, c, ck, R, k)
>>> Hk
sum((-t*exp(I*k) - t*exp(-I*k))*ck(CR, k, DO)*ck(AN, k, DO), [k]) + sum((-t*exp(I*k) - t*exp(-I*k))*ck(CR, k, UP)*ck(AN, k, UP), [k]) + sum(-U/N_s*ck(CR, k, DO)*ck(CR, k1, UP)*ck(AN, k2, DO)*ck(AN, k + k1 - k2, UP), [k, k1, k2])
>>> sumSimplifyKD(komutator(ck(AN, p, UP), sum(ck(CR, k + q, UP) * ck(AN, k, UP), k)))
ck(AN, p - q, UP)
```

`blochhamiltonian(H, orbitals, k)` returns the matrix $h(k)$ of a
translation-invariant bilinear Hamiltonian, $h_{\alpha\beta}(k) =
\{c_{k\alpha}, [H, c^\dagger_{k\beta}]\}$ (commutators for bosons); the
orbitals are templates such as `ck` or `fk("A")`, with the spin index
varying fastest. Graphene with the sublattices `"A"` and `"B"` (string
indices are constant labels):

```python
>>> Hg = -t * sum(hop(f(R, "A"), f(R, "B")) + hop(f(R, "A"), f(R - a1, "B"))
...               + hop(f(R, "A"), f(R - a2, "B")), R)
>>> h = blochhamiltonian(fourier(Hg, f, fk, R, k), [fk("A"), fk("B")], k)
>>> h[0, 1]
-t - t*exp(-I*k*a2) - t*exp(-I*k*a1)
>>> blochphaseexp(h, {k: [4 * sp.pi / 3, 0], a1: [1, 0],
...                   a2: [Rational(1, 2), sp.sqrt(3) / 2]}).applyfunc(sp.expand_complex)
Matrix([[0, 0], [0, 0]])
```

The last result is the Dirac point. Hamiltonians that are not translation
invariant for the chosen cell raise an error; `orbitalpositions=[tau_A,
tau_B]` gives $h$ in the convention with the phases $e^{ik\cdot(R +
\tau_\alpha)}$. `bdghamiltonian(H, orbitals, k)` treats anomalous terms and
returns $(H(k), E_0)$ with $H = \tfrac12 \sum_k \Psi_k^\dagger H(k) \Psi_k
+ E_0$, $\Psi_k = (c_k, c^\dagger_{-k})$; for the Kitaev chain

```python
>>> HKit = sum(-t * hop(f(R), f(R + 1)) - mu * number(f(R))
...            + Delta * (f(CR, R) * f(CR, R + 1) + f(AN, R + 1) * f(AN, R)), R)
>>> hb, E0 = bdghamiltonian(fourier(HKit, f, fk, R, k), [fk], k)
>>> hb.applyfunc(lambda e: sp.simplify(e.rewrite(sp.cos))), E0
(Matrix([
[ -mu - 2*t*cos(k), 2*I*Delta*sin(k)],
[-2*I*Delta*sin(k),  mu + 2*t*cos(k)]]), -N_s*mu/2)
```

The particle-hole symmetry of $H(k)$ relates $k$ and $-k$, so $H(k)$ is in
general not a BdG matrix of modes $(a, a^\dagger)$.
`bogoliubov(Hk, "fermion", momentum=True)` diagonalises it without this
assumption and returns all $2n$ diagonal elements of $T^\dagger H(k) T$:
the energies of the quasiparticles $\gamma_k$, followed by
$-\epsilon(-k)$ (fermions) or $\epsilon(-k)$ (bosons).
`gaussianaverage(X, Hk, orbitals, T, momentum=k)` gives averages of
operators with the momenta $k$ and $-k$ in the thermal state of
$\tfrac12 \Psi_k^\dagger H(k) \Psi_k$; the second argument can also be the
momentum-space Hamiltonian. For the BCS model,

```python
>>> xi = sp.Function("xi", real=True)
>>> HB = sum(xi(k) * number(ck(k)) - Delta * (ck(CR, k, UP) * ck(CR, -k, DO)
...                                           + ck(AN, -k, DO) * ck(AN, k, UP)), k)
>>> hk = bdghamiltonian(HB, [ck], k)[0].subs(xi(-k), xi(k))
>>> bogoliubov(hk, "fermion", momentum=True)[0]
[sqrt(Delta**2 + xi(k)**2), sqrt(Delta**2 + xi(k)**2), -sqrt(Delta**2 + xi(k)**2), -sqrt(Delta**2 + xi(k)**2)]
>>> averages = gaussianaverage([ck(AN, -k, DO) * ck(AN, k, UP), number(ck(k), UP)],
...                            hk, [ck], 0, momentum=k)
>>> [sp.simplify(v.subs({xi(k): Rational(2, 5), Delta: Rational(3, 10)})) for v in averages]
[3/10, 1/10]
```

i.e. $\langle c_{-k\downarrow} c_{k\uparrow} \rangle = \Delta/2E$ and
$v_k^2 = (1 - \xi_k/E)/2$ with $E = 1/2$; at $T > 0$ the anomalous average
is $\Delta \tanh(E/2T)/2E$.

Finite periodic clusters with $L_1 \times L_2 \times \cdots$ sites have
integer site labels $n = 0, \ldots, L - 1$ (tuples in more than one
dimension) and momentum labels $m$ with $k = (2\pi m + \theta)/L$.
`sumCluster(expr, [L1, ...], {a1: [1, 0], ...})` writes a symbolic
expression explicitly on the cluster, `clusterhop` builds hopping terms
(optionally with a twist $\theta$ of the boundary conditions),
`fourierrules(c, ck, [L1, ...])` is the explicit unitary transformation for
`replaceops`, and `momentumbasis` splits a basis by the total crystal
momentum. The half-filled four-site Hubbard ring at $t = 1$, $U = 4$, with
the lowest energy for each total momentum $K$ in the sector $Q = S_z = 0$:

```python
>>> import numpy as np
>>> HK = sumCluster(Hk, [4])
>>> bz = [b for b in momentumbasis(qszbasis([ck(m) for m in range(4)]), [4])
...       if b[0][:2] == (0, 0)]
>>> [(qn, round(float(np.linalg.eigvalsh(np.array(m.tolist(), dtype=complex))[0]), 5))
...  for qn, m in makematricesbzop(HK.subs({t: 1, U: 4}), bz)]
[((0, 0, 0), -1.80642), ((0, 0, 1), -0.82843), ((0, 0, 2), -2.10275), ((0, 0, 3), -0.82843)]
>>> HR = clusterhop(-t, c, c, 1, [4]) + U * sum(hubbard(c(n)) for n in range(4))
>>> (replaceops(HR, fourierrules(c, ck, [4])) - HK).simplify()
0
```

The ground state has $K = 2$, i.e. $k = \pi$.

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
| `ordering[c] = NONE` | `c = fermion("c", ordering=NONE)`; `withordering(expr)` for the canonical form |
| `snegfermionoperators[{g, 3/2}]` | `g = fermion("g", spin=Rational(3, 2))` |
| `hamiltonian[Hubbard, c[], n, U, t, eps]` | `hamiltonian_hubbard(c(), n, U, t, eps)` |
| `hubbard[sites]` (threads over lists) | `[hubbard(s) for s in sites]` |
| `{qn, states}` lists | lists of `(qn, states)` tuples |
| `Simplify[expr]` | `expr.simplify()` |
| `quickISObasis[ops]` with `nnop[c[i]] = n` | `quickISObasis(ops, [n1, n2, ...])` |
| `bz /. lrmap[ops]` | `maporbitals(bz, lrmap(ops))` |
| `op2ndx`, `ndx2op`, index lists in `schriefferwolffmatrix`: counted from 1 | counted from 0 |
| `greensfunction[A, B, H, z, "Average" -> f]` | `greensfunction(A, B, H, z, average=f)` |
| `avg[x]`, `expr /. avg[x_] :> f[x]` | `avg(x)`, `replaceavg(expr, f)` |
| `lindbladadjoint[A, H, {{g1, L1}, {g2, L2}}]` | `lindbladadjoint(A, H, [(g1, L1), (g2, L2)])` |
| `quadraticform[H, modes, "BdG" -> False]` | `quadraticform(H, modes, bdg=False)` |
| `bogoliubov[M, "Fermion"]` | `bogoliubov(M, "fermion")` |
| `bogoliubov[Hk, "Fermion", "Momentum" -> True]` | `bogoliubov(Hk, "fermion", momentum=True)` |
| `gaussianaverage[X, Hk, {ck}, T, "Momentum" -> k]` | `gaussianaverage(X, Hk, [ck], T, momentum=k)` |
| `schriefferwolff[H0, V, P, n, "Generator" -> True]` | `schriefferwolff(H0, V, P, n, generator=True)` |
| `schriefferwolff[H0, V, {c, projector1}, 2]` | `schriefferwolff(H0, V, (c, projector1), 2)` |
| `expr /. bogoliubovrules[T, modes, g]` | `replaceops(expr, bogoliubovrules(T, modes, g))` |
| `meanfieldsolve[H, modes, {avg[x] -> v}, "Temperature" -> T]` | `meanfieldsolve(H, modes, {avg(x): v}, temperature=T)` |
| `Function[t, (c[t, 1] + c[t, 2])/Sqrt[2]]` as a mode | `lambda t: (c(t, 1) + c(t, 2))/sqrt(2)` |
| `snegspinoperators[{S, 1/2}]`, `S[1, 3]` | `S = snegspinoperators("S", size=Rational(1, 2))`, `S(1, SPININDEXz)` |
| `expr /. spinketbrarules[{S[]}]` | `replaceops(expr, spinketbrarules([S()]))` |
| `jordanwigner[expr, S -> f, sites]` | `jordanwigner(expr, S, f, sites)` |
| `ket[1, Null]` | `ket(1, None)` |
| `vc[1, 0, ket[1/2]]` | `vc(1, 0, ket(Rational(1, 2)))` |
| `dd[nc[a, b]]` | `dd(a*b)`; `dd(a, b)` for the sequence `a`, `b` as given |
| `wick[x] /. dd[_] -> 0`, `wick[x] /. dd -> f` | `ddreplace(wick(x), lambda X: 0)`, `ddreplace(wick(x), f)` |
| `sneggrassmanconstants[z, w]` | `z, w = sneggrassmanconstants("z w")` |
| `nc[int[z], x]`, `nc[int[z], nc[int[w], x]]` | `berezin(x, z)`, `berezin(x, z, w)` |
| `coh[z, c[]]` (a state, with `VACUUM`) | `coh(z, c())` (an operator); `coh(z, c()) * VACUUM` |
| `nc[Exp[X], B, Exp[-X]]` | `exp(X) * B * exp(-X)` |
| `snegSeries[Sin, X, 3]`, `snegSeries[Exp[X], 3]` | `snegSeries(sp.sin, X, 3)`, `snegSeries(exp(X), 3)` |
| `nc[conj[VACUUM], X, VACUUM]`, `ap[X, VACUUM]` | `conj(VACUUM) * X * VACUUM`, `ap(X, VACUUM)` |
| `hopphi[c[1], c[2], UP, phi]`, `currentphi[c[1], c[2], UP, phi]` | `hopphi(c(1), c(2), phi, UP)`, `currentphi(c(1), c(2), phi, UP)` |
| `current[c[1], c[2], UP]`, `genanhop[t, c[1], c[2], UP]` | `current(c(1), c(2), UP)`, `genanhop(t, c(1), c(2), UP)` |
| `expr /. snegold2newrules[{c[1], c[2]}, {e[], o[]}, {(c[1] + c[2])/Sqrt[2], (c[1] - c[2])/Sqrt[2]}]` and a rule for the operators | `replaceops(expr, snegold2newrules([c(1), c(2)], [e(), o()], M))` with the unitary matrix M, $n_i = \sum_j M_{ij} o_j$ |
| `SU2basistensorproduct[bz1, bz2, Last, First, qsspincombinefnc, fixspin, fixspinket]` | `SU2basistensorproduct(bz1, bz2, lambda q: q[-1], lambda q: q[0], qsspincombinefnc, fixspin, fixspinket)` |
| `DownValues[braketrule] = Prepend[DownValues[braketrule], rule]` | `addbraketrule(rule)`; `clearbraketrules()` |
| `snegspincomponentindexes[a, b]`, `S[1, a]` | `a, b = snegspincomponentindexes("a b")`, `S(1, a)` |
| `sum[expr, {k, sigma}]` | `sum(expr, k, sigma)` |
| `sumThread[sum[{A, B}, {k}]]` | `sumThread([A, B], k)` |
| `sumAbstractIndex[expr, idx]`, `sumNameIndex[expr, idx, {k, q}]` | `sumAbstractIndex(expr, "idx")`, `sumNameIndex(expr, "idx", [k, q])` |
| `SnegSimplify[expr]`, `ReleaseHold[%]` | `SnegSimplify(expr)`, `releasehold(_)` |
| `sneglatticeindexes[{R}, Ns]` | `R = sneglatticeindexes("R", Ns)` |
| `fourier[H, c -> ck, R -> k, "Inverse" -> True]` | `fourier(H, c, ck, R, k, inverse=True)` |
| `blochphase[k, R]` | `exp(I*k*R)`, also written `blochphase(k, R)` |
| `expr /. fourierrules[c -> ck, {L}, "Twist" -> th]` | `replaceops(expr, fourierrules(c, ck, [L], twist=th))` |
| `sumShift[expr, k -> k + q]` | `sumShift(expr, k, k + q)` |
| `c[CR, R, "A"]` (string index) | `c(CR, R, "A")`; the label is `Label("A")` |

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
- Operators without automatic ordering (`ordering=NONE`) follow SNEG:
  products are kept as written. In addition, `vev` evaluates their products
  (SNEG: `vevwick` only), `vevwick` evaluates products that mix them with
  ordered families (SNEG up to 2.2.2 returns some of these partly
  unevaluated),
  and inside `dd` their operators are sorted like all others. `zeroonvac`
  drops the terms whose rightmost fermion or rightmost boson operator
  annihilates the reference state. `withordering` has no counterpart in
  SNEG.
- Grassmann numbers are sorted by name, the generators before the
  conjugates. `vev` of an expression with Grassmann numbers is an operator
  expression. `berezin` with several variables is the nested integral
  $\int dv_1 (\int dv_2 \cdots)$, the SNEG form
  `nc[int[v1], nc[int[v2], x]]`. The flattened SNEG product
  `nc[int[v1], int[v2], x]` does not count the measures as anticommuting
  factors and can differ from it in sign (the Gaussian integral over two
  pairs gives $-\det A$ there). `exp` and `grassmanexp` evaluate the
  exponential of an expression that is nilpotent because of its Grassmann
  numbers. `coh` returns an operator instead of a state with the
  placeholder `VACUUM`; for a fermionic mode it accepts any odd element of
  the algebra as the label. `wick` and `dd` move Grassmann numbers out of
  the normal-ordered products.
- Exponentials of operators follow the rules of SNEG, with these
  additions: $e^Y B e^{-Y}$ is also evaluated if the commutator series
  ends after more than two terms; `exp(X)` is evaluated wherever it
  appears if $X^2$ is a number (SNEG: inside `nc`); a scalar part of the
  exponent is taken out as a factor; exponentials next to `VACUUM` and
  `conj(VACUUM)` are simplified, and `conj(VACUUM) * X * VACUUM` is
  evaluated for any product X of fermion and boson operators (SNEG: if the
  placeholders become adjacent). `zeroonvac` does not look to the left of
  an exponential or of a normal-ordered product.
- Argument order: the phase of `hopphi` and `currentphi` precedes the
  optional spin projection. `snegold2newrules` takes the unitary matrix of
  the transformation and returns rules for `replaceops`. The functions
  passed to `SU2basistensorproduct` are Python callables.
- Scalar products of bras and kets are customised with functions
  (`addbraketrule`) instead of pattern rules for `braketrule`. The function
  that was added last is tried first.
- `UnitStep` corresponds to SymPy's `Heaviside`.
- The current Fock space is set by `makebasis` and by the basis generators,
  as in SNEG; vectors keep a reference to the space they were created in.
- Sums are always distributed over the terms of the summand and collected,
  and Kronecker deltas of summation indices are summed at once, so
  `sumExpand` and `sumSimplifyKD` are needed less often; `sumSimplifyKD`
  applies the lattice sums $\sum_R e^{iK\cdot R} = N_s \delta_{K,0}$.
- `FactorSeparableSumCustom` and `sumCollectSimplifyKD` are provided for
  compatibility: sums formed with `sum` are factorised and collected
  already. The standard names of `sumAbstractIndex` are `idx, idx1, ...`
  (SNEG: `idx[1], idx[2], ...`), numbered in the standard order of the
  summand instead of the order of the list of indices; the names given
  with `sumNameIndex` are subject to the standard renaming, so that `k1,
  k2` become `k, k1`. The renaming of clashing summation indices cannot be
  switched off (`sumAutoRename`). `sum2list` returns one element for each
  operator string, with the collected coefficient. `FullSimplifyKD` is the
  same as `SimplifyKD`.
- `SnegSimplify` returns a SymPy expression of held operators (SNEG:
  `HoldForm`), which `releasehold` evaluates. It finds the named operators
  by a change of basis instead of pattern rules. In addition to the forms
  that SNEG recognises it gives `spinz`, `spinplus`, `spinminus`, `hop` for
  one spin projection and for spinless fermions, and products of an
  occupation number and a spin component. For two orbitals of one family
  with symbolic indices, such as `spinspin[c[k], c[q]]`, SNEG 2.2.2 returns
  the held operator together with the terms in $\delta_{kq}$ of the product,
  so that `ReleaseHold` of its result counts these terms twice; pysneg
  returns the held operator, whose value contains them. The steps
  `SnegSimplifyNumber`,
  `SnegSimplifySpin`, `SnegSimplifyHop`, `SnegSimplifyHubbard` and
  `SnegSimplifyMisc` are not separate functions.
- `from pysneg import *` replaces the built-in `sum` by a function that
  forms a symbolic sum when it is given summation indices and otherwise
  calls the built-in `sum`.
- `dd(a*b)` corresponds to `dd[nc[a, b]]`: the product is brought to the
  canonical order first, which can produce terms outside the double dots.
  `dd(a, b)` with separate arguments is the normal-ordered product of the
  sequence as given. Inside the double dots the operators are sorted, with
  the fermionic sign, so that `dd(a, b) == -dd(b, a)` for fermions; SNEG
  keeps both forms. `wick` of a single operator `a` is `dd(a)` (SNEG leaves
  it unevaluated), and `vev` and `vevwick` evaluate products that contain
  normal-ordered products. `ddexpand` has no counterpart in SNEG.
- With symbolic spin components, `komutator` also evaluates commutators of
  products and sums (SNEG: of two single operators), and the new summation
  index is named after the alphabetically first of the two components, so
  that `komutator(a, b) == -komutator(b, a)`. Operators on different sites
  are ordered. `levicivita` with a numerical argument other than 1, 2, 3
  is 0.
- `basistensorproduct` concatenates the quantum numbers of the two factors
  by default; SNEG nests them.
- `schriefferwolff` simplifies the coefficients with `sympy.factor` by
  default (SNEG: `Simplify`). With a projector rule `(c, f)`, the local
  projectors of a term act on the sites of that term. SNEG up to 2.2.2 gives
  the diagonal terms of bonds in different directions with the projectors
  of all these sites; the two forms agree in the projected subspace.

## Scope

The following parts of SNEG are not implemented:

- `asciitosneg`, `snegtoascii`, `showbzmat`;
- functions that only make sense in Mathematica: the predicates
  (`fermionQ`, ...; use the attributes of the families, e.g.
  `c.is_fermion`), the lists of declared symbols, the rule objects
  (`rulesumFactor`, ...), `sneglinearoperator`, `snegAssuming`, `block`,
  `scalar`, and the output formatting.

Normal-ordered products are defined for fermion and boson
operators. Exponentials of operators have no matrix representation and no
expectation value other than through `VACUUM`. The functions for equations of motion, quadratic forms
and mean-field theory work with explicit, finite sets of modes; symbolic
sums are not accepted there (use `bdghamiltonian` or `sumCluster`).

## Tests

```
python -m pytest
```

The tests in `tests/test_analytic.py` check exact identities and known
results. `tests/test_oracle.py` compares pysneg with SNEG:
`tests/oracle/cases.json` lists equivalent inputs for both systems and
`tests/oracle/fixtures.json` holds the results computed by SNEG 2.2.2 with
the corrections made after that release (the section "Unreleased" of its
`CHANGELOG.md`). Of
the 882 cases, 300 are products, conjugates, commutators and expectation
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
