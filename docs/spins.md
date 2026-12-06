# Spin operators, Majorana fermions and X-operators

The examples on this page start from

```python
from pysneg import *
from sympy import Rational
```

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
$[S^\alpha_i, S^\beta_j] = i \delta_{ij} \sum_\gamma \varepsilon_{\alpha\beta\gamma} S^\gamma_i$,
with a new summation index:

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

`fermionstox(expr, c, X)` and `xtofermions(expr, X, c)` convert between fermion
operators and X-operators
($c^\dagger_\uparrow = X^{\uparrow 0} + X^{2\downarrow}$,
$c^\dagger_\downarrow = X^{\downarrow 0} - X^{2\uparrow}$),
`xoperator(c(j), a, b)` is a single X-operator in terms of fermions, and
`xtospin` maps the singly occupied sector to spin-1/2 operators.
