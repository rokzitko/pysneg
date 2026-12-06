# Isospin and parity

The examples on this page start from

```python
from pysneg import *
import sympy as sp

c = snegfermionoperators("c")
t, U = snegrealconstants("t U")
```

`transformQStoIS` turns a basis with good charge into a basis with good
isospin $I$. The isospin (charge SU(2)) operators are
$I_i^+ = (-1)^{n_i} c^\dagger_{i\uparrow} c^\dagger_{i\downarrow}$,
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
creation-operator form and normalises the result, and `fixspin(v, S, m)` gives
the member with $S_z = m$ of the multiplet whose highest-weight state is v.
`SU2basistensorproduct` couples the multiplets of two bases with Clebsch-Gordan
coefficients; its arguments are the two bases, functions that give the spin of
a subspace from its quantum numbers, the function for the quantum numbers of
the coupled states, `qscombinefnc` for $(Q_1 + Q_2, S)$ or `qsspincombinefnc`
for $(Q_1, S)$, and the functions that lower the states (`fixspin`, or
`fixspinket` for spin kets). An orbital coupled to a spin 1/2 gives the singlet
and the triplet of the Kondo problem:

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
$\sum_\sigma (e^{i\phi} c^\dagger_{1\sigma} c_{2\sigma} + \mathrm{h.c.})$, and
`currentphi(c(1), c(2), phi)` the particle current into orbital 1,
$j = dN_1/dt = i[H, N_1]$; `current` is the case $\phi = 0$. Both take the spin
projection as an optional last argument. `spinfliphopphi` is the hopping with a
spin flip, `genanhop(t, c(1), c(2))` the pairing
$t\,(c^\dagger_{1\uparrow} c^\dagger_{2\downarrow} - c^\dagger_{1\downarrow} c^\dagger_{2\uparrow}) + \mathrm{h.c.}$
with a complex amplitude, and `projectorEphi(c(), phi)`,
`projectorOphi(c(), phi)` project on the states
$(|0\rangle \pm e^{-i\phi}|2\rangle)/\sqrt2$ of an orbital (`projectorE`,
`projectorO` for $\phi = 0$).

```python
>>> phi = snegrealconstants("phi")
>>> hopphi(c(1), c(2), phi, UP)
exp(I*phi)*c(CR, 1, UP)*c(AN, 2, UP) + exp(-I*phi)*c(CR, 2, UP)*c(AN, 1, UP)
>>> currentphi(c(1), c(2), phi) == sp.I * komutator(hopphi(c(1), c(2), phi), number(c(1)))
True
```
