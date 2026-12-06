# Symbolic sums

The examples on this page start from

```python
from pysneg import *
import sympy as sp

c = snegfermionoperators("c")
```

`sum(expr, k, sigma)` is a sum over symbolic indices. Sums are part of
operator expressions: products rename clashing summation indices, Kronecker
deltas of summation indices are summed, and factors that do not depend on
the indices are taken out.

```python
>>> k, q, sigma = snegfreeindexes("k q sigma")
>>> eps = sp.Function("epsilon")
>>> H = sum(eps(k) * c(CR, k, sigma) * c(AN, k, sigma), k, sigma)
>>> komutator(H, c(CR, q, UP))
epsilon(q)*c(CR, q, UP)
>>> N = sum(c(CR, k, sigma) * c(AN, k, sigma), k, sigma)
>>> N * N
sum(c(CR, k, sigma)*c(AN, k, sigma), [k, sigma]) + sum(-c(CR, k, sigma)*c(CR, k1, sigma1)*c(AN, k, sigma)*c(AN, k1, sigma1), [k, k1, sigma, sigma1])
>>> komutator(H, N)
0
```

Sums over the same indices are collected automatically, and the names
`k, k1, ...` of the indices are brought to a standard order. Sums that
differ in the names of their indices ($\sum_k n_k$ and $\sum_q n_q$) are
combined by `sumCollect` and by `sumSimplify`. Sums of scalars are SymPy
objects (`ScalarSum`), returned for example by
`vev(sum(eps(k) * c(CR, k, UP) * c(AN, k, UP), k))` for operators referred
to the Fermi sea. For a list or a generator, `sum` is the built-in function
of Python.

Further tools: `sumAbstractIndex(expr, "i")` renames the summation indices
of all sums to the standard names `i, i1, ...`, so that sums which differ
only in the names of their indices become equal; `sumNameIndex(expr, "i",
[q, k])` names these indices again. `sumThread([A, B], k)` sums each element
of a list, and `sum2list(expr)` is the list of the terms of an expression.

```python
>>> D = sum(number(c(k)), k) - sum(number(c(q)), q)
>>> D == 0, sumAbstractIndex(D, "i") == 0
(False, True)
>>> X = sum(eps(k) * c(CR, k, UP) * c(AN, q, UP), k, q)
>>> sumAbstractIndex(X, "i")
sum(epsilon(i)*c(CR, i, UP)*c(AN, i1, UP), [i, i1])
>>> sumNameIndex(sumAbstractIndex(X, "i"), "i", [q, k])
sum(epsilon(q)*c(CR, q, UP)*c(AN, k, UP), [k, q])
>>> sumThread([number(c(k), UP), eps(k)], k)
[sum(c(CR, k, UP)*c(AN, k, UP), [k]), sum(epsilon(k), [k])]
```
