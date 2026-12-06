# Conventions

- **Order of operator strings.** Bosons precede fermions; operators that
  create an excitation of the reference state precede those that annihilate
  one; within each group the order is by family name, `CR` before `AN`,
  then by the indices (numbers before symbols). SNEG uses Mathematica's
  canonical order instead, so equal operators may be printed with their
  terms in a different order or with factors exchanged.
- **Occupation-number vectors.** For modes $c^\dagger_1, \ldots, c^\dagger_n$
  in the order given to `makebasis`, each orbital contributing its spin-up
  mode followed by its spin-down mode,
  $|n_1 \ldots n_n\rangle = (c^\dagger_1)^{n_1} \cdots (c^\dagger_n)^{n_n} |0\rangle$.
  This is the convention of SNEG.
- **Charge.** $Q = N - n/2$, where $n$ is the number of modes; $Q = 0$ at
  half filling.
- **$(Q, S)$ bases** contain the highest-weight state $S_z = S$ of each
  multiplet, constructed as in Krishna-murthy, Wilkins and Wilson,
  Phys. Rev. B 21, 1003 (1980).
- **Scalar product** `scalarproductvc(a, b)` is conjugate-linear in `a`.
