"""Comparison with reference results computed by the Mathematica package SNEG.

tests/oracle/cases.json lists pairs of equivalent inputs for SNEG ("wl") and
for pysneg ("py"); tests/oracle/fixtures.json holds the SNEG results, written
by tools/make_fixtures.wl. A case passes if the difference between the two
results vanishes after canonical ordering and simplification, so the tests do
not depend on how either system orders or formats an expression.
"""

import json
import pathlib
import re

import pytest
import sympy as sp
from sympy.core.function import AppliedUndef, UndefinedFunction
from sympy.parsing.mathematica import parse_mathematica

from conftest import make_namespace
from pysneg import (Expr, OpType, ScalarSum, SimplifyKD, SpinComponentIndex, SpinIndex, bra,
                    conj, dd, exp, ket, levicivita, sumSimplify, vc)
from pysneg import sum as symsum
from pysneg.core import Species
from pysneg.sums import LatticeIndex, _like, _root
from pysneg.fock import State, current_space

HERE = pathlib.Path(__file__).parent / "oracle"
CASES = json.loads((HERE / "cases.json").read_text())["cases"]
FIXTURES = json.loads((HERE / "fixtures.json").read_text())["results"]


# Functions that parse_mathematica leaves as undefined functions.
MATHEMATICA_FUNCTIONS = {
    "KroneckerDelta": sp.KroneckerDelta,
    # UnitStep[x, y, ...] is the product of the step functions
    "UnitStep": lambda *args: sp.Mul(*[sp.Heaviside(i) for i in args]),
    "Conjugate": sp.conjugate,
    "Abs": sp.Abs,
    "blochphase": lambda k, x: sp.exp(sp.I * sp.expand(k * x)),
    "sum": lambda a, it: ScalarSum(a, *it),
    "levicivita": levicivita,
}


def symbol(s, ns):
    """The test symbol with the name of s. Summation indices renamed by SNEG
    (k1, k2, ... from k) are lattice or momentum indices or spin components
    like their root."""
    known = ns.get(s.name)
    if isinstance(known, sp.Symbol):
        return known
    root = ns.get(_root(s.name))
    return _like(root, s.name) if isinstance(root, (LatticeIndex, SpinComponentIndex)) else s


def scalar(text, ns):
    """Parse a Mathematica InputForm scalar and map it to the test symbols."""
    # InputForm writes 1.5*10^-7 as 1.5*^-7.
    text = re.sub(r"\*\^(-?\d+)", r"*10^(\1)", text)
    e = parse_mathematica(text)
    e = e.xreplace({s: symbol(s, ns) for s in e.free_symbols})
    # functions declared in the test namespace, e.g. the band energy epsf(k)
    e = e.replace(lambda u: isinstance(u, AppliedUndef)
                  and isinstance(ns.get(u.func.__name__), UndefinedFunction),
                  lambda u: ns[u.func.__name__](*u.args))
    for name, fn in MATHEMATICA_FUNCTIONS.items():
        e = e.replace(lambda u, name=name: isinstance(u, sp.Function) and u.func.__name__ == name,
                      lambda u, fn=fn: fn(*u.args))
    return e


def zero(e):
    e = sp.sympify(e)
    if e.has(sp.Float):
        # Results of numerical linear algebra agree to rounding errors. With
        # symbols present, the difference is evaluated at three fixed points.
        if e.is_number:
            return abs(complex(e)) < 1e-9
        syms = sorted(e.free_symbols, key=str)
        for k in range(3):
            point = {s: sp.Float(0.37 + 0.29 * i + 0.53 * k) + (0 if s.is_real else sp.I * sp.Float(0.41 + 0.17 * i))
                     for i, s in enumerate(syms)}
            if abs(complex(e.subs(point))) > 1e-9:
                return False
        return True
    if e == 0 or sp.simplify(e) == 0:
        return True
    if e.has(ScalarSum):
        return sumSimplify(e) == 0
    return SimplifyKD(e) == 0


def build_op(o, ns):
    """Operator from its serialised form: a name and InputForm arguments."""
    name = o["name"]
    if name in ("ket", "bra"):
        slots = [None if a == "Null" else scalar(a, ns) for a in o["args"]]
        return (ket if name == "ket" else bra)(*slots)
    if "exp" in o:
        # exponential of an operator expression
        return exp(build_expr(o["exp"], ns))
    if "conj" in o:
        # Grassmann number, or the placeholder VACUUM of the reference state
        return conj(ns[name]) if o["conj"] else ns[name]
    species = ns[name]
    assert isinstance(species, Species)
    # State labels of X-operators can be strings.
    args = [a[1:-1] if a.startswith('"') else scalar(a, ns) for a in o["args"]]
    if species.is_spin:
        if isinstance(args[-1], SpinComponentIndex):
            return species(*args)
        return species(*args[:-1], SpinIndex(int(args[-1])))
    if species.is_majorana or species.is_xoperator:
        return species(*args)
    return species(OpType(int(args[0])), *args[1:])


def build_terms(terms, ns):
    res = Expr(0)
    for term in terms:
        if "sum" in term:
            indices = [symbol(sp.Symbol(name), ns) for name in term["sum"]]
            res = res + symsum(build_terms(term["body"], ns), *indices) * scalar(term["coeff"], ns)
            continue
        if "dd" in term:
            # normal-ordered product of the listed operators
            res = res + dd(*[build_op(o, ns) for o in term["dd"]]) * scalar(term["coeff"], ns)
            continue
        prod = Expr(1)
        for o in term["ops"]:
            prod = prod * build_op(o, ns)
        res = res + prod * scalar(term["coeff"], ns)
    return res


def build_expr(fx, ns):
    return build_terms(fx["terms"], ns)


def build_state(fx, ns):
    space = current_space()
    res = State(space, {})
    for term in fx["terms"]:
        if "ket" in term:
            # vector with a ket as its last entry
            slots = [None if a == "Null" else scalar(a, ns) for a in term["ket"]]
            res = res + vc(*map(int, term["occ"]), ket(*slots)) * scalar(term["coeff"], ns)
            continue
        mask = 0
        for bit in term["occ"]:
            mask = (mask << 1) | int(bit)
        res = res + State(space, {mask: sp.Integer(1)}) * scalar(term["coeff"], ns)
    return res


def compare(py, fx, ns, where="result"):
    kind = fx["type"]
    assert kind != "error", f"{where}: reference evaluation failed"
    if kind == "list":
        if isinstance(py, sp.MatrixBase):
            py = py.tolist()
        assert isinstance(py, (list, tuple)), f"{where}: expected a list, got {py!r}"
        assert len(py) == len(fx["items"]), f"{where}: length {len(py)} != {len(fx['items'])}"
        for i, (p, f) in enumerate(zip(py, fx["items"])):
            compare(p, f, ns, f"{where}[{i}]")
    elif kind == "scalar":
        if isinstance(py, Expr):
            py = py.as_scalar()
        elif isinstance(py, State):
            assert py.is_zero, f"{where}: expected a scalar, got {py!r}"
            py = 0
        ref = scalar(fx["value"], ns)
        assert zero(py - ref), f"{where}: {py} != {ref}"
    elif kind == "expr":
        ref = build_expr(fx, ns)
        diff = (Expr(py) - ref).map_coeffs(lambda c: 0 if zero(c) else c)
        if not diff.is_zero and diff._summed():
            # equivalent sums can differ by shifts of the summation indices
            diff = sumSimplify(diff).map_coeffs(lambda c: 0 if zero(c) else c)
        assert diff.is_zero, f"{where}: {py!r} != {ref!r}"
    elif kind == "state":
        assert isinstance(py, State), f"{where}: expected a vector, got {py!r}"
        diff = (py - build_state(fx, ns)).map_coeffs(lambda c: 0 if zero(c) else c)
        assert diff.is_zero, f"{where}: {py!r} != {build_state(fx, ns)!r}"
    else:
        raise AssertionError(f"unknown fixture type {kind}")


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_against_sneg(case):
    ns = make_namespace()
    if "py_setup" in case:
        exec(case["py_setup"], ns)
    result = eval(case["py"], ns)
    compare(result, FIXTURES[case["id"]], ns)


def test_every_case_has_a_reference():
    assert {c["id"] for c in CASES} == set(FIXTURES)
