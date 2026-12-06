# SPDX-License-Identifier: GPL-2.0-or-later
"""The examples of the documentation are run as tests.

- ``README.md`` and the guide pages ``docs/*.md``: the ``python`` code
  blocks of a page are run in order in one namespace. Lines that begin with
  ``>>>`` are compared with the output that follows them; blocks without
  ``>>>`` are executed.
- The ``>>>`` examples in the docstrings of the package, each in a namespace
  prepared with ``from pysneg import *``, ``import sympy as sp`` and
  ``from sympy import Rational``.
- The scripts in ``examples/``, which check their results with ``assert``.

Outputs are compared after normalisation of white space. Floating-point
numbers are compared with a relative tolerance of 1e-9, so that the tests
do not depend on the last digits of a numerical diagonalisation.
"""

import contextlib
import doctest
import importlib
import io
import pathlib
import pkgutil
import re
import runpy

import pytest

import pysneg

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = sorted([ROOT / "README.md", *(ROOT / "docs").glob("*.md")])
SCRIPTS = sorted((ROOT / "examples").glob("*.py"))

_FLOAT = re.compile(r"(?<![\w.])-?\d+\.\d+(?:[eE][-+]?\d+)?")
_FLAGS = doctest.NORMALIZE_WHITESPACE


class _Checker(doctest.OutputChecker):
    def check_output(self, want, got, optionflags):
        if super().check_output(want, got, optionflags):
            return True
        fw, fg = _FLOAT.findall(want), _FLOAT.findall(got)
        if not fw or len(fw) != len(fg):
            return False
        if not super().check_output(_FLOAT.sub("#", want), _FLOAT.sub("#", got), optionflags):
            return False
        return all(abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))
                   for a, b in zip(fw, fg))


def _reset():
    pysneg.clearbraketrules()


def _run(test):
    """Run a doctest; return the report of its failures ('' if it passed)."""
    runner = doctest.DocTestRunner(checker=_Checker(), optionflags=_FLAGS, verbose=False)
    report = []
    runner.run(test, out=report.append, clear_globs=False)
    return "".join(report)


def _codeblocks(path):
    """(line number, text) of the fenced ``python`` blocks of a Markdown file."""
    blocks, start, lines = [], None, []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if start is None:
            if line.strip() == "```python":
                start, lines = n, []
        elif line.strip() == "```":
            blocks.append((start, "\n".join(lines) + "\n"))
            start = None
        else:
            lines.append(line)
    return blocks


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_page(path):
    _reset()
    globs = {"__name__": "__main__"}
    parser = doctest.DocTestParser()
    failures = []
    for lineno, text in _codeblocks(path):
        name = f"{path.name}:{lineno}"
        if ">>>" in text:
            test = parser.get_doctest(text, globs, name, str(path), lineno)
            test.globs = globs          # the pages define names for later blocks
            failures.append(_run(test))
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(text, name, "exec"), globs)
    _reset()
    failures = [f for f in failures if f]
    assert not failures, "\n".join(failures)


def _docstring_tests():
    finder = doctest.DocTestFinder(exclude_empty=True)
    tests = []
    for info in pkgutil.iter_modules(pysneg.__path__):
        module = importlib.import_module(f"pysneg.{info.name}")
        tests.extend(t for t in finder.find(module, module.__name__) if t.examples)
    return sorted(tests, key=lambda t: t.name)


@pytest.mark.parametrize("test", _docstring_tests(), ids=lambda t: t.name)
def test_docstring(test):
    _reset()
    test.globs.clear()
    exec("from pysneg import *\nimport sympy as sp\nfrom sympy import Rational", test.globs)
    report = _run(test)
    _reset()
    assert not report, report


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_example_script(path):
    _reset()
    with contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path(str(path), run_name="__main__")
    _reset()
