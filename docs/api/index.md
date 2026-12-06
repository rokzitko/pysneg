# API reference

All public names are available with `from pysneg import *`. The reference
is generated from the docstrings of the modules below. The examples in the
docstrings assume

```
from pysneg import *
import sympy as sp
from sympy import Rational
```

and are run by the test suite (`tests/test_docs.py`).

| Module | Contents |
|---|---|
| [`pysneg.core`](core.md) | Declarations of operators, constants and indices; operator products and their ordering; commutators, conjugation, exponentials |
| [`pysneg.ops`](ops.md) | Constructors of common operators: occupation, hopping, repulsion, spin, isospin, projectors |
| [`pysneg.vev`](vev.md) | Expectation values in the reference state, Wick's theorem, normal-ordered products |
| [`pysneg.fock`](fock.md) | Occupation-number vectors and bases with charge and spin quantum numbers |
| [`pysneg.matrices`](matrices.md) | Matrix representations of operators |
| [`pysneg.basistools`](basistools.md) | Decomposition, orthogonalisation and transformation of bases; isospin and parity |
| [`pysneg.kets`](kets.md) | Dirac bras and kets, spin and phonon bases |
| [`pysneg.spin`](spin.md) | Spin algebras, representations of spins by other particles, Hubbard X-operators |
| [`pysneg.grassmann`](grassmann.md) | Berezin integration and coherent states |
| [`pysneg.sums`](sums.md) | Symbolic sums; lattice and momentum indices |
| [`pysneg.simplify`](simplify.md) | `SnegSimplify`: named operators in an expression |
| [`pysneg.momentum`](momentum.md) | Fourier transformation, Bloch and BdG Hamiltonians, finite clusters |
| [`pysneg.quadratic`](quadratic.md) | Quadratic forms, Bogoliubov transformations, Gaussian averages, mean-field theory |
| [`pysneg.eom`](eom.md) | Equations of motion, Green's functions, spectral moments, Lindblad equation |
| [`pysneg.exactdiag`](exactdiag.md) | Thermal averages and the Lehmann representation; Schrieffer-Wolff transformation of matrices |
| [`pysneg.sw`](sw.md) | Schrieffer-Wolff transformation of operator expressions |
| [`pysneg.latex`](latex.md) | LaTeX output |

## Constants

| Name | Meaning |
|---|---|
| `CR`, `AN` | Creation and annihilation operator, the first argument of `c(CR, ...)` |
| `UP`, `DO` | Spin projections of spin-1/2 fermions, the last index of an operator (the integers 1 and 0) |
| `EMPTY`, `SEA`, `NONE` | Reference state of a family: empty band, filled Fermi sea, or no automatic ordering |
| `SPININDEXx`, `SPININDEXy`, `SPININDEXz`, `SPININDEXp`, `SPININDEXm` | Components $S^x$, $S^y$, $S^z$, $S^+$, $S^-$ of a spin operator, its last index |
| `VACUUM` | The reference state $\vert 0\rangle$ in a product; `conj(VACUUM)` is $\langle 0\vert$ |
| `PauliX`, `PauliY`, `PauliZ` | Pauli matrices |
| `PauliPlus`, `PauliMinus` | $\sigma^x \pm i\sigma^y$ |
| `PROJ0`, `PROJUP`, `PROJDO`, `PROJ2`, `PROJ1`, `PROJ02` | Subspaces of a spin-1/2 orbital for `projector`: empty, spin up, spin down, doubly occupied, singly occupied, empty or doubly occupied |

```{toctree}
:hidden:

core
ops
vev
fock
matrices
basistools
kets
spin
grassmann
sums
simplify
momentum
quadratic
eom
exactdiag
sw
latex
```
