# Bras, kets and phonons

The examples on this page start from

```python
from pysneg import *
import sympy as sp
from sympy import Rational

c = snegfermionoperators("c")
S = snegspinoperators("S", size=Rational(1, 2))
```

`ket(i, j, ...)` and `bra(i, j, ...)` are Dirac kets and bras with one slot
per degree of freedom; `None` marks a slot that a factor does not act on.
Bras and kets are contracted, and kets of different slots are combined:

```python
>>> bra(1) * ket(1), ket(1, None) * ket(None, 2)
(1, ket(1, 2))
```

They serve to add spins and oscillators to fermionic bases, in operator form
(`qszbasis`, with matrices by `makematricesbzop`) or with occupation-number
vectors (`qszbasisvc`, `makematricesbzvc`). `spinketbraX(s)`, ...,
`spinketbraOPS(s)` are the spin operators of a spin $s$ in terms of
$|m\rangle\langle m'|$, `spinbasis` and `QSZaddspinket` build the bases, and
`spinketbrarules(sites)` replaces declared spin operators by their bra-ket
form. The Kondo model with one conduction orbital,
$H = J\,\mathbf{S}\cdot \mathbf{s}$, has the singlet at $-3J/4$ and the triplet
at $J/4$:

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

By default the kets are orthonormal. `addbraketrule(rule)` defines other scalar
products: `rule(b, k)` receives the slots of the bra and of the ket and returns
$\langle b|k\rangle$, or `None` for a pair that it does not cover, which is
then passed to the rules defined before and finally to the default. The rules
apply in operator products, in `ap` and `scalarproductvc` for vectors with
kets, and in the matrix representations. `clearbraketrules()` removes them. For
the coherent states of an oscillator, written here as `ket("coh", alpha)`,
$\langle\alpha|\beta\rangle = \exp(-|\alpha|^2/2 - |\beta|^2/2 + \bar\alpha\beta)$:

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
