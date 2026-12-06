# Coming from SNEG

| SNEG (Mathematica) | pysneg |
|---|---|
| `snegfermionoperators[c, d]` | `c, d = snegfermionoperators("c", "d")` |
| `snegrealconstants[t, U]` | `t, U = snegrealconstants("t", "U")` |
| `c[CR, 1, UP]` | `c(CR, 1, UP)` |
| `nc[a, b]`, `a ~nc~ b` | `a * b` or `nc(a, b)` |
| `number[c[1]]`, `hop[c[1], c[2]]` | `number(c(1))`, `hop(c(1), c(2))` |
| `ordering[c] = SEA` | `c = fermion("c", ordering=SEA)` |
| `ordering[c] = NONE` | `c = fermion("c", ordering=NONE)`; `withordering(expr)` for the canonical form |
| `snegfermionoperators[{g, 3/2}]` | `g = fermion("g", spin=Rational(3, 2))` |
| `hamiltonian[Hubbard, c[], n, U, t, eps]` | `hamiltonian_hubbard(c(), n, U, t, eps)` |
| `hubbard[sites]` (threads over lists) | `[hubbard(s) for s in sites]` |
| `{qn, states}` lists | lists of `(qn, states)` tuples |
| `Simplify[expr]` | `expr.simplify()` |
| `quickISObasis[ops]` with `nnop[c[i]] = n` | `quickISObasis(ops, [n1, n2, ...])` |
| `bz /. lrmap[ops]` | `maporbitals(bz, lrmap(ops))` |
| `op2ndx`, `ndx2op`, index lists in `schriefferwolffmatrix`: counted from 1 | counted from 0 |
| `greensfunction[A, B, H, z, "Average" -> f]` | `greensfunction(A, B, H, z, average=f)` |
| `avg[x]`, `expr /. avg[x_] :> f[x]` | `avg(x)`, `replaceavg(expr, f)` |
| `lindbladadjoint[A, H, {{g1, L1}, {g2, L2}}]` | `lindbladadjoint(A, H, [(g1, L1), (g2, L2)])` |
| `quadraticform[H, modes, "BdG" -> False]` | `quadraticform(H, modes, bdg=False)` |
| `bogoliubov[M, "Fermion"]` | `bogoliubov(M, "fermion")` |
| `bogoliubov[Hk, "Fermion", "Momentum" -> True]` | `bogoliubov(Hk, "fermion", momentum=True)` |
| `gaussianaverage[X, Hk, {ck}, T, "Momentum" -> k]` | `gaussianaverage(X, Hk, [ck], T, momentum=k)` |
| `schriefferwolff[H0, V, P, n, "Generator" -> True]` | `schriefferwolff(H0, V, P, n, generator=True)` |
| `schriefferwolff[H0, V, {c, projector1}, 2]` | `schriefferwolff(H0, V, (c, projector1), 2)` |
| `expr /. bogoliubovrules[T, modes, g]` | `replaceops(expr, bogoliubovrules(T, modes, g))` |
| `meanfieldsolve[H, modes, {avg[x] -> v}, "Temperature" -> T]` | `meanfieldsolve(H, modes, {avg(x): v}, temperature=T)` |
| `Function[t, (c[t, 1] + c[t, 2])/Sqrt[2]]` as a mode | `lambda t: (c(t, 1) + c(t, 2))/sqrt(2)` |
| `snegspinoperators[{S, 1/2}]`, `S[1, 3]` | `S = snegspinoperators("S", size=Rational(1, 2))`, `S(1, SPININDEXz)` |
| `expr /. spinketbrarules[{S[]}]` | `replaceops(expr, spinketbrarules([S()]))` |
| `jordanwigner[expr, S -> f, sites]` | `jordanwigner(expr, S, f, sites)` |
| `ket[1, Null]` | `ket(1, None)` |
| `vc[1, 0, ket[1/2]]` | `vc(1, 0, ket(Rational(1, 2)))` |
| `dd[nc[a, b]]` | `dd(a*b)`; `dd(a, b)` for the sequence `a`, `b` as given |
| `wick[x] /. dd[_] -> 0`, `wick[x] /. dd -> f` | `ddreplace(wick(x), lambda X: 0)`, `ddreplace(wick(x), f)` |
| `sneggrassmanconstants[z, w]` | `z, w = sneggrassmanconstants("z w")` |
| `nc[int[z], x]`, `nc[int[z], nc[int[w], x]]` | `berezin(x, z)`, `berezin(x, z, w)` |
| `coh[z, c[]]` (a state, with `VACUUM`) | `coh(z, c())` (an operator); `coh(z, c()) * VACUUM` |
| `nc[Exp[X], B, Exp[-X]]` | `exp(X) * B * exp(-X)` |
| `snegSeries[Sin, X, 3]`, `snegSeries[Exp[X], 3]` | `snegSeries(sp.sin, X, 3)`, `snegSeries(exp(X), 3)` |
| `nc[conj[VACUUM], X, VACUUM]`, `ap[X, VACUUM]` | `conj(VACUUM) * X * VACUUM`, `ap(X, VACUUM)` |
| `hopphi[c[1], c[2], UP, phi]`, `currentphi[c[1], c[2], UP, phi]` | `hopphi(c(1), c(2), phi, UP)`, `currentphi(c(1), c(2), phi, UP)` |
| `current[c[1], c[2], UP]`, `genanhop[t, c[1], c[2], UP]` | `current(c(1), c(2), UP)`, `genanhop(t, c(1), c(2), UP)` |
| `expr /. snegold2newrules[{c[1], c[2]}, {e[], o[]}, {(c[1] + c[2])/Sqrt[2], (c[1] - c[2])/Sqrt[2]}]` and a rule for the operators | `replaceops(expr, snegold2newrules([c(1), c(2)], [e(), o()], M))` with the unitary matrix M, $n_i = \sum_j M_{ij} o_j$ |
| `SU2basistensorproduct[bz1, bz2, Last, First, qsspincombinefnc, fixspin, fixspinket]` | `SU2basistensorproduct(bz1, bz2, lambda q: q[-1], lambda q: q[0], qsspincombinefnc, fixspin, fixspinket)` |
| `DownValues[braketrule] = Prepend[DownValues[braketrule], rule]` | `addbraketrule(rule)`; `clearbraketrules()` |
| `snegspincomponentindexes[a, b]`, `S[1, a]` | `a, b = snegspincomponentindexes("a b")`, `S(1, a)` |
| `sum[expr, {k, sigma}]` | `sum(expr, k, sigma)` |
| `sumThread[sum[{A, B}, {k}]]` | `sumThread([A, B], k)` |
| `sumAbstractIndex[expr, idx]`, `sumNameIndex[expr, idx, {k, q}]` | `sumAbstractIndex(expr, "idx")`, `sumNameIndex(expr, "idx", [k, q])` |
| `SnegSimplify[expr]`, `ReleaseHold[%]` | `SnegSimplify(expr)`, `releasehold(_)` |
| `sneglatticeindexes[{R}, Ns]` | `R = sneglatticeindexes("R", Ns)` |
| `fourier[H, c -> ck, R -> k, "Inverse" -> True]` | `fourier(H, c, ck, R, k, inverse=True)` |
| `blochphase[k, R]` | `exp(I*k*R)`, also written `blochphase(k, R)` |
| `expr /. fourierrules[c -> ck, {L}, "Twist" -> th]` | `replaceops(expr, fourierrules(c, ck, [L], twist=th))` |
| `sumShift[expr, k -> k + q]` | `sumShift(expr, k, k + q)` |
| `c[CR, R, "A"]` (string index) | `c(CR, R, "A")`; the label is `Label("A")` |

## Differences in behaviour

- Everything that is not an operator is a commuting scalar. SNEG keeps
  undeclared symbols as unevaluated factors inside `nc`.
- Operators need `CR`/`AN` as the first argument; `c(0, 1, UP)` is an
  orbital label, not a creation operator.
- The reference state of a family is fixed when it is declared. Two
  declarations with the same name but a different spin or reference state
  are different families, whose operators anticommute.
- `vev` and `vevwick` return SymPy scalars. They give the same result;
  `vev` uses the canonical order where that suffices.
- Operators without automatic ordering (`ordering=NONE`) follow SNEG:
  products are kept as written. In addition, `vev` evaluates their products
  (SNEG: `vevwick` only), `vevwick` evaluates products that mix them with
  ordered families (SNEG up to 2.2.2 returns some of these partly
  unevaluated),
  and inside `dd` their operators are sorted like all others. `zeroonvac`
  drops the terms whose rightmost fermion or rightmost boson operator
  annihilates the reference state. `withordering` has no counterpart in
  SNEG.
- Grassmann numbers are sorted by name, the generators before the
  conjugates. `vev` of an expression with Grassmann numbers is an operator
  expression. `berezin` with several variables is the nested integral
  $\int dv_1 (\int dv_2 \cdots)$, the SNEG form
  `nc[int[v1], nc[int[v2], x]]`. The flattened SNEG product
  `nc[int[v1], int[v2], x]` does not count the measures as anticommuting
  factors and can differ from it in sign (the Gaussian integral over two
  pairs gives $-\det A$ there). `exp` and `grassmanexp` evaluate the
  exponential of an expression that is nilpotent because of its Grassmann
  numbers. `coh` returns an operator instead of a state with the
  placeholder `VACUUM`; for a fermionic mode it accepts any odd element of
  the algebra as the label. `wick` and `dd` move Grassmann numbers out of
  the normal-ordered products.
- Exponentials of operators follow the rules of SNEG, with these
  additions: $e^Y B e^{-Y}$ is also evaluated if the commutator series
  ends after more than two terms; `exp(X)` is evaluated wherever it
  appears if $X^2$ is a number (SNEG: inside `nc`); a scalar part of the
  exponent is taken out as a factor; exponentials next to `VACUUM` and
  `conj(VACUUM)` are simplified, and `conj(VACUUM) * X * VACUUM` is
  evaluated for any product X of fermion and boson operators (SNEG: if the
  placeholders become adjacent). `zeroonvac` does not look to the left of
  an exponential or of a normal-ordered product.
- Argument order: the phase of `hopphi` and `currentphi` precedes the
  optional spin projection. `snegold2newrules` takes the unitary matrix of
  the transformation and returns rules for `replaceops`. The functions
  passed to `SU2basistensorproduct` are Python callables.
- Scalar products of bras and kets are customised with functions
  (`addbraketrule`) instead of pattern rules for `braketrule`. The function
  that was added last is tried first.
- `UnitStep` corresponds to SymPy's `Heaviside`. In a product with
  $\delta_{kq}$, `SimplifyKD` writes the step functions of both indices with
  one of them, $\delta_{kq}\,\theta(q) = \delta_{kq}\,\theta(k)$, so that
  $\delta_{kq} [\theta(k) - \theta(q)] = 0$ as in SNEG; this also reduces
  $\delta_{kq}\,\theta(k)\,\theta(q)$ to $\delta_{kq}\,\theta(k)$ and
  follows chains such as $\delta_{kq}\,\delta_{pq}$, which SNEG leaves as
  they are.
- The current Fock space is set by `makebasis` and by the basis generators,
  as in SNEG; vectors keep a reference to the space they were created in.
- Sums are always distributed over the terms of the summand and collected,
  and Kronecker deltas of summation indices are summed at once, so
  `sumExpand` and `sumSimplifyKD` are needed less often; `sumSimplifyKD`
  applies the lattice sums $\sum_R e^{iK\cdot R} = N_s \delta_{K,0}$.
- `FactorSeparableSumCustom` and `sumCollectSimplifyKD` are provided for
  compatibility: sums formed with `sum` are factorised and collected
  already. The standard names of `sumAbstractIndex` are `idx, idx1, ...`
  (SNEG: `idx[1], idx[2], ...`), numbered in the standard order of the
  summand instead of the order of the list of indices; the names given
  with `sumNameIndex` are subject to the standard renaming, so that `k1,
  k2` become `k, k1`. The renaming of clashing summation indices cannot be
  switched off (`sumAutoRename`). `sum2list` returns one element for each
  operator string, with the collected coefficient. `FullSimplifyKD` is the
  same as `SimplifyKD`.
- `SnegSimplify` returns a SymPy expression of held operators (SNEG:
  `HoldForm`), which `releasehold` evaluates. It finds the named operators
  by a change of basis instead of pattern rules. In addition to the forms
  that SNEG recognises it gives `spinz`, `spinplus`, `spinminus`, `hop` for
  one spin projection and for spinless fermions, and products of an
  occupation number and a spin component. For two orbitals of one family
  with symbolic indices, such as `spinspin[c[k], c[q]]`, SNEG 2.2.2 returns
  the held operator together with the terms in $\delta_{kq}$ of the product,
  so that `ReleaseHold` of its result counts these terms twice; pysneg
  returns the held operator, whose value contains them. The steps
  `SnegSimplifyNumber`,
  `SnegSimplifySpin`, `SnegSimplifyHop`, `SnegSimplifyHubbard` and
  `SnegSimplifyMisc` are not separate functions.
- `from pysneg import *` replaces the built-in `sum` by a function that
  forms a symbolic sum when it is given summation indices and otherwise
  calls the built-in `sum`.
- `dd(a*b)` corresponds to `dd[nc[a, b]]`: the product is brought to the
  canonical order first, which can produce terms outside the double dots.
  `dd(a, b)` with separate arguments is the normal-ordered product of the
  sequence as given. Inside the double dots the operators are sorted, with
  the fermionic sign, so that `dd(a, b) == -dd(b, a)` for fermions; SNEG
  keeps both forms. `wick` of a single operator `a` is `dd(a)` (SNEG leaves
  it unevaluated), and `vev` and `vevwick` evaluate products that contain
  normal-ordered products. `ddexpand` has no counterpart in SNEG.
- With symbolic spin components, `komutator` also evaluates commutators of
  products and sums (SNEG: of two single operators), and the new summation
  index is named after the alphabetically first of the two components, so
  that `komutator(a, b) == -komutator(b, a)`. Operators on different sites
  are ordered. `levicivita` with a numerical argument other than 1, 2, 3
  is 0.
- `basistensorproduct` concatenates the quantum numbers of the two factors
  by default; SNEG nests them.
- `schriefferwolff` simplifies the coefficients with `sympy.factor` by
  default (SNEG: `Simplify`). With a projector rule `(c, f)`, the local
  projectors of a term act on the sites of that term. SNEG up to 2.2.2 gives
  the diagonal terms of bonds in different directions with the projectors
  of all these sites; the two forms agree in the projected subspace.

## Scope

The following parts of SNEG are not implemented:

- `asciitosneg`, `snegtoascii`, `showbzmat`;
- functions that only make sense in Mathematica: the predicates
  (`fermionQ`, ...; use the attributes of the families, e.g.
  `c.is_fermion`), the lists of declared symbols, the rule objects
  (`rulesumFactor`, ...), `sneglinearoperator`, `snegAssuming`, `block`,
  `scalar`, and the output formatting.

Normal-ordered products are defined for fermion and boson
operators. Exponentials of operators have no matrix representation and no
expectation value other than through `VACUUM`. The functions for equations of motion, quadratic forms
and mean-field theory work with explicit, finite sets of modes; symbolic
sums are not accepted there (use `bdghamiltonian` or `sumCluster`).
