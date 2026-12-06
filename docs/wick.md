# Fermi sea and Wick's theorem

The examples on this page start from

```python
from pysneg import *
```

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
$\sum_k \epsilon_k c^\dagger_k c_k = \sum_k \epsilon_k {:}c^\dagger_k c_k{:} + \sum_k \epsilon_k \theta(-k)$,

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

## Operators without automatic ordering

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
