# pysneg

Symbolic calculations with second-quantization operators in Python.

pysneg is a Python implementation of the core of
[SNEG](https://github.com/rokzitko/sneg), a Mathematica package for
calculations with non-commuting operators of the second-quantization
algebra. Scalar algebra is delegated to [SymPy](https://www.sympy.org),
numerical matrices to NumPy and SciPy.

The guide pages below can be read in any order after the first one; each
page declares the operators and constants that its examples use. All
examples are run by the test suite.

| Page | Contents |
|---|---|
| [Operators, bases and matrices](getting-started.md) | Installation; declarations, products, commutators; Hubbard dimer and Anderson impurity; symbolic and sparse numerical matrices |
| [Fermi sea and Wick's theorem](wick.md) | Expectation values in a filled Fermi sea, Wick's theorem for operators, normal-ordered products, operators without automatic ordering |
| [Isospin and parity](bases.md) | Bases with isospin and parity quantum numbers, transformations of orbitals, tensor products of bases |
| [Schrieffer-Wolff transformation](schrieffer-wolff.md) | Effective Hamiltonians to any order: Heisenberg, Kondo and $t\text{-}J$ models; the transformation for matrices |
| [Thermal averages, Green's functions and open systems](dynamics.md) | Exact diagonalisation at finite temperature, Lehmann representation, equations of motion, Lindblad equation |
| [Quadratic Hamiltonians and mean-field theory](quadratic.md) | Quadratic forms, Bogoliubov transformations, Gaussian averages, mean-field decoupling |
| [Spin operators, Majorana fermions and X-operators](spins.md) | Spin algebras of any size, symbolic components, representations by fermions and bosons |
| [Grassmann numbers and coherent states](grassmann.md) | Berezin integration, Gaussian integrals, fermionic coherent states |
| [Exponentials of operators and the reference state](exponentials.md) | Baker-Hausdorff relations, power series, the placeholder `VACUUM`, bosonic coherent states |
| [Bras, kets and phonons](kets.md) | Dirac notation for spins and oscillators coupled to fermions |
| [Symbolic sums](sums.md) | Sums over symbolic indices in operator expressions |
| [Named operators in an expression](named-operators.md) | `SnegSimplify`: an expression rewritten with `number`, `hop`, `spinspin`, ... |
| [Momentum space and lattices](momentum.md) | Fourier transformation, Bloch and BdG Hamiltonians, finite periodic clusters |
| [Examples](examples.md) | Runnable scripts, from commutation relations to the Schrieffer-Wolff transformation |
| [Conventions](conventions.md) | Order of operator strings, occupation-number vectors, quantum numbers |
| [Coming from SNEG](sneg.md) | Translation table, differences in behaviour, parts of SNEG that are not implemented |
| [Tests and performance](development.md) | Test suite, reference results from SNEG, tested documentation, building the HTML pages, timings |
| [API reference](api/index.md) | All public functions, generated from the docstrings |

```{toctree}
:hidden:
:caption: Guide

getting-started
wick
bases
schrieffer-wolff
dynamics
quadratic
spins
grassmann
exponentials
kets
sums
named-operators
momentum
examples
```

```{toctree}
:hidden:
:caption: Reference

conventions
sneg
development
api/index
```
