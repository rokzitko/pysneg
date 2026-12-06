# Momentum space and lattices

The examples on this page start from

```python
from pysneg import *
import sympy as sp
from sympy import Rational
```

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
>>> print(blochphaseexp(h, {k: [4 * sp.pi / 3, 0], a1: [1, 0],
...                         a2: [Rational(1, 2), sp.sqrt(3) / 2]}).applyfunc(sp.expand_complex))
Matrix([[0, 0], [0, 0]])
```

The last result is the Dirac point. Hamiltonians that are not translation
invariant for the chosen cell raise an error; `orbitalpositions=[tau_A,
tau_B]` gives $h$ in the convention with the phases $e^{ik\cdot(R +
\tau_\alpha)}$. `bdghamiltonian(H, orbitals, k)` treats anomalous terms and
returns $(H(k), E_0)$ with
$H = \tfrac12 \sum_k \Psi_k^\dagger H(k) \Psi_k + E_0$, $\Psi_k = (c_k, c^\dagger_{-k})$; for the Kitaev chain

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
