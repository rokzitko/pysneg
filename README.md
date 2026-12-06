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

Not included (see [Scope](docs/sneg.md#scope)): some auxiliary functions of
SNEG.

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

## Quick start

```python
from pysneg import *
import sympy as sp

c = snegfermionoperators("c")            # c, d = snegfermionoperators("c", "d")
```

`c(CR, 1, UP)` is the creation operator $c^\dagger_{1\uparrow}$ and
`c(AN, 1, UP)` the annihilation operator $c_{1\uparrow}$: the first argument
is `CR` or `AN`, the last one the spin projection (`UP` or `DO`), with any
number of indices in between. `*` is the non-commutative product. Products
are brought to a canonical order, with creation operators on the left, and
symbolic indices give Kronecker deltas:

```python
>>> c(AN, 1, UP) * c(CR, 1, UP)
1 - c(CR, 1, UP)*c(AN, 1, UP)
>>> k, q = snegfreeindexes("k q")
>>> antikomutator(c(AN, k, UP), c(CR, q, UP))
KroneckerDelta(k, q)
>>> komutator(number(c(1)), c(CR, 1, UP))     # [n_1, c^dag_{1 up}]
c(CR, 1, UP)
>>> vev(c(AN, 1, UP) * c(CR, 1, UP))          # <0| c c^dag |0>
1
```

`c(1)`, without `CR` or `AN`, denotes orbital 1 of the family `c`; orbitals
are the arguments of the operator constructors `number`, `hop`, `hubbard`,
`spinspin`, ... For the Hubbard dimer,

$$H = -t \sum_\sigma \left( c^\dagger_{1\sigma} c_{2\sigma} + \mathrm{h.c.} \right) + U \sum_{i=1,2} n_{i\uparrow} n_{i\downarrow},$$

`qsbasisvc` constructs a basis with good charge $Q$ (counted from half
filling, $Q = N - 2$ here) and total spin $S$, and `makematricesbzvc`
returns the matrix of $H$ in each $(Q, S)$ subspace:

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
>>> komutator(H, manyspin(sites)[3]).expand()      # [H, S^2]
0
```

The singlet subspace at half filling, $(Q, S) = (0, 0)$, has the eigenvalues
$U$ and $\tfrac12 \bigl(U \pm \sqrt{U^2 + 16 t^2}\bigr)$. The lower one is
the ground-state energy of the dimer, which tends to the superexchange
energy $-4t^2/U$ for $U \gg t$. The corresponding Heisenberg exchange
follows from the Schrieffer-Wolff transformation in the subspace with one
electron on each site:

```python
>>> H0 = U * (hubbard(c(1)) + hubbard(c(2)))
>>> P = projector1(c(1)) * projector1(c(2))
>>> h = schriefferwolff(H0, -t * hop(c(1), c(2)), P, 2)
>>> (h[2] - 4 * t**2 / U * P * (spinspin(c(1), c(2)) - sp.Rational(1, 4))).simplify()
0
```

## Documentation

The guide is in [`docs`](docs/index.md); every example in it is run by the
test suite. The HTML version, with the API reference, is at
<https://rokzitko.github.io/pysneg/>.

| Page | Contents |
|---|---|
| [Operators, bases and matrices](docs/getting-started.md) | Declarations, products, commutators; Hubbard dimer and Anderson impurity; symbolic and sparse numerical matrices |
| [Fermi sea and Wick's theorem](docs/wick.md) | Expectation values in a filled Fermi sea, Wick's theorem for operators, normal-ordered products, operators without automatic ordering |
| [Isospin and parity](docs/bases.md) | Bases with isospin and parity quantum numbers, transformations of orbitals, tensor products of bases |
| [Schrieffer-Wolff transformation](docs/schrieffer-wolff.md) | Effective Hamiltonians to any order: Heisenberg, Kondo and $t\text{-}J$ models; the transformation for matrices |
| [Thermal averages, Green's functions and open systems](docs/dynamics.md) | Exact diagonalisation at finite temperature, Lehmann representation, equations of motion, Lindblad equation |
| [Quadratic Hamiltonians and mean-field theory](docs/quadratic.md) | Quadratic forms, Bogoliubov transformations, Gaussian averages, mean-field decoupling |
| [Spin operators, Majorana fermions and X-operators](docs/spins.md) | Spin algebras of any size, symbolic components, representations by fermions and bosons |
| [Grassmann numbers and coherent states](docs/grassmann.md) | Berezin integration, Gaussian integrals, fermionic coherent states |
| [Exponentials of operators and the reference state](docs/exponentials.md) | Baker-Hausdorff relations, power series, the placeholder `VACUUM`, bosonic coherent states |
| [Bras, kets and phonons](docs/kets.md) | Dirac notation for spins and oscillators coupled to fermions |
| [Symbolic sums](docs/sums.md) | Sums over symbolic indices in operator expressions |
| [Named operators in an expression](docs/named-operators.md) | `SnegSimplify`: an expression rewritten with `number`, `hop`, `spinspin`, ... |
| [Momentum space and lattices](docs/momentum.md) | Fourier transformation, Bloch and BdG Hamiltonians, finite periodic clusters |
| [Conventions](docs/conventions.md) | Order of operator strings, occupation-number vectors, quantum numbers |
| [Coming from SNEG](docs/sneg.md) | Translation table, differences in behaviour, parts of SNEG that are not implemented |
| [Tests and performance](docs/development.md) | Test suite, reference results from SNEG, tested documentation, timings |

Runnable scripts are in [`examples`](examples), described in
[`docs/examples.md`](docs/examples.md): commutation relations, the Hubbard
dimer, two spins and the Fermi sea (introductory); the Anderson impurity at
finite temperature, BCS mean-field theory and tight-binding bands
(intermediate); the Schrieffer-Wolff transformation to the Kondo and $t\text{-}J$
models, equations of motion and the Lindblad equation (advanced).

All public functions have docstrings, the most frequently used ones with a
short example; `help(hop)` shows one in an interactive session. The
[API reference](https://rokzitko.github.io/pysneg/api/) is generated from
them together with the HTML version of the guide. To build the pages
locally:

```
pip install -e ".[docs]"
python -m sphinx -b html docs docs/_build/html
```

## Tests

```
python -m pytest
```

The tests check exact identities and known results, compare pysneg with
reference results computed by SNEG (stored in the repository, so that
Mathematica is not needed to run them), and run the examples of the
documentation. See [Tests and performance](docs/development.md).

## Citing

If you use pysneg, please cite the paper that describes SNEG:
R. Žitko, *SNEG – Mathematica package for symbolic calculations with
second-quantization-operator expressions*, Comput. Phys. Commun. 182,
2259–2264 (2011), [doi:10.1016/j.cpc.2011.05.013](https://doi.org/10.1016/j.cpc.2011.05.013).

## License

GNU General Public License, version 2 or, at your option, any later version.
See [`LICENSE`](LICENSE).
