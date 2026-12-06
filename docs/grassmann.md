# Grassmann numbers and coherent states

The examples on this page start from

```python
from pysneg import *
import sympy as sp

c = snegfermionoperators("c")
f = snegspinlessfermionoperators("f")
```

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
overlaps
$\langle\eta|\xi\rangle = \exp(-\bar\eta\eta/2 - \bar\xi\xi/2 + \bar\eta\xi)$
and the resolution of the identity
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
