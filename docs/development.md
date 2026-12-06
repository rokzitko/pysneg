# Tests and performance

## Tests

```
python -m pytest
```

The tests in `tests/test_analytic.py` check exact identities and known
results. `tests/test_oracle.py` compares pysneg with SNEG:
`tests/oracle/cases.json` lists equivalent inputs for both systems and
`tests/oracle/fixtures.json` holds the results computed by SNEG 2.2.2 with
the corrections made after that release (the section "Unreleased" of its
`CHANGELOG.md`). Of
the 884 cases, 300 are products, conjugates, commutators and expectation
values of randomly chosen operators, written by the seeded generator
`tools/make_random_cases.py`. A
comparison passes when the difference of the two results vanishes after
ordering and simplification, so it does not depend on formatting or on the
ordering conventions. Running the tests does not require Mathematica.
Regenerating the reference results after adding cases does:

```
wolframscript -file tools/make_fixtures.wl /path/to/sneg.m
```

SNEG 2.2.2 leaves some expectation values unevaluated that pysneg evaluates,
for example `vev[nc[a[CR], a[CR]]]` for bosons and `vev` of strings that mix
bosons and fermions. Such inputs cannot serve as references with that
version; the script reports them as errors. For these strings the random
cases use `vevwick` as the SNEG reference.

## Tested documentation

`tests/test_docs.py` runs the examples of the documentation:

- the `python` code blocks of `README.md` and of the guide pages
  `docs/*.md`. The blocks of a page are run in order in one namespace;
  lines that begin with `>>>` are compared with the output printed below
  them, and blocks without `>>>` are executed;
- the `>>>` examples in the docstrings, each in a namespace prepared with
  `from pysneg import *`, `import sympy as sp` and
  `from sympy import Rational`;
- the scripts in `examples/`, which check their own results with `assert`.

Outputs are compared after normalisation of white space, and
floating-point numbers with a relative tolerance of $10^{-9}$. An example
whose output changes, for instance with a new version of SymPy that prints
an expression in a different order, fails the test and is then corrected in
the documentation.

## Building the documentation

The guide pages are Markdown files that can be read as they are. The HTML
version with the API reference, generated from the docstrings, is built
with [Sphinx](https://www.sphinx-doc.org) and the MyST parser:

```
pip install -e ".[docs]"
python -m sphinx -b html docs docs/_build/html
```

The start page is then `docs/_build/html/index.html`. The pages of the
`main` branch are built by the continuous integration, where warnings are
errors, and published at <https://rokzitko.github.io/pysneg/>.

GitHub's Markdown renderer is stricter with formulas than MyST: an inline
formula must be on one line, must not be enclosed in parentheses if it ends
with a closing parenthesis, and its opening `$` must not follow a hyphen.
`python tools/check_github_math.py` renders the pages with GitHub's renderer
(through the GitHub CLI `gh`) and lists the formulas that are left
unrendered. The blocks `{toctree}` and `{eval-rst}` are directives for
Sphinx; GitHub shows them as code.

## Performance

Time in seconds for an open Hubbard chain (`benchmarks/hubbard_chain.py`
and `benchmarks/hubbard_chain.wl`; Apple M1 Max, Python 3.12,
SymPy 1.14, Mathematica with SNEG 2.2.2):

| | 4 sites, pysneg | 4 sites, SNEG | 5 sites, pysneg | 5 sites, SNEG |
|---|---|---|---|---|
| `qsbasisvc` | 0.18 | 0.09 | 0.72 | 0.46 |
| `makematricesbzvc`, $(Q, S)$ basis | 0.23 | 1.7 | 1.1 | 24 |
| `makematricesbzvc`, $(Q, S_z)$ basis | 0.23 | 2.0 | 1.1 | 19 |
| `matrixrepresentationvcsparse`, full space | 0.15 | 1.6 | 0.31 | 11 |

Operators act on occupation-number vectors through bit operations, which is
why the matrix representations are faster than in SNEG. The algebra of
operator strings itself is not optimised for long strings.

`meanfieldsolve` for the reduced BCS Hamiltonian of
`examples/06_bcs_mean_field.py` takes 0.4 s with 20 levels (40 modes) and
1.9 s with 40 levels, for 70 iterations. Most of this time is the
construction of the matrix of the quadratic form (`quadraticform`); the
decoupling of the interaction with `meanfield` takes 0.2 s and 0.7 s.
