# Examples

The directory [`examples`](../examples) contains scripts that can be run as
they are, for instance

```
python examples/02_hubbard_dimer.py
```

Each script states the model and the expected results in its docstring,
prints the results, and checks them against known expressions with
`assert`. The scripts are run by the test suite. They need no packages
beyond the dependencies of pysneg; the longest one takes a few seconds.

## Introductory

| Script | Contents |
|---|---|
| [`01_commutation_relations.py`](../examples/01_commutation_relations.py) | Canonical (anti)commutation relations of fermions and bosons, $[n, c^\dagger] = c^\dagger$, symbolic indices, the su(2) algebra of the spin of an orbital, Hermitian conjugation |
| [`02_hubbard_dimer.py`](../examples/02_hubbard_dimer.py) | Conserved quantities, the basis with good charge and spin, symbolic blocks and eigenvalues of the Hubbard dimer, the singlet energy $(U - \sqrt{U^2 + 16t^2})/2$ and its expansion for $U \gg t$ |
| [`03_two_spins.py`](../examples/03_two_spins.py) | Spin operators of a declared size: $(\mathbf{S}_1 \cdot \mathbf{S}_2)^2 = 3/16 - \mathbf{S}_1 \cdot \mathbf{S}_2/2$, singlet and triplet projectors, the exchange operator, the Heisenberg dimer, two spins 1, and the same algebra with fermions |
| [`04_fermi_sea.py`](../examples/04_fermi_sea.py) | Operators referred to a filled Fermi sea: $\langle n_k \rangle = \theta(-k)$, particle-hole excitations, direct and exchange terms of a two-particle expectation value, Wick's theorem with normal-ordered products |

## Intermediate

| Script | Contents |
|---|---|
| [`05_anderson_impurity.py`](../examples/05_anderson_impurity.py) | Anderson impurity with one bath orbital: ground-state singlet, occupancy, double occupancy, local moment and spin correlation as functions of temperature; Lehmann representation of the impurity Green's function and its sum rules |
| [`06_bcs_mean_field.py`](../examples/06_bcs_mean_field.py) | Bogoliubov transformation of one level; the reduced BCS Hamiltonian decoupled with `meanfield` and solved with `meanfieldsolve`, compared with the gap equation; critical temperature and the ratio $2\Delta(0)/T_c$ |
| [`07_tight_binding_bands.py`](../examples/07_tight_binding_bands.py) | Bands from real-space Hamiltonians with `fourier` and `blochhamiltonian`: the chain and a ring of 8 sites, the SSH chain and its gap $2\vert v - w\vert$, graphene with its Dirac points and Fermi velocity |

## Advanced

| Script | Contents |
|---|---|
| [`08_schrieffer_wolff.py`](../examples/08_schrieffer_wolff.py) | Schrieffer-Wolff transformation: Kondo exchange and potential scattering of the Anderson impurity, the generator $S_1$; Heisenberg exchange of the Hubbard dimer to fourth order; the $t\text{-}J$ model with three-site terms from lattice sums, compared with the Hubbard model on a ring of four sites |
| [`09_equations_of_motion.py`](../examples/09_equations_of_motion.py) | Equations of motion for Green's functions: the Hubbard atom with its two poles and spectral moments, a resonant level with the hybridisation function, and the Hubbard dimer (22 operators) compared with the Lehmann representation |
| [`10_lindblad.py`](../examples/10_lindblad.py) | Lindblad equation: a level coupled to a reservoir and detailed balance, the damped harmonic oscillator, and the stationary current through two coupled levels, compared with the stationary state of the superoperator |
