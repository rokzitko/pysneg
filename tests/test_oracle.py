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
from sympy.parsing.mathematica import parse_mathematica

from conftest import make_namespace
from pysneg import Expr, OpType, SimplifyKD
from pysneg.core import Species
from pysneg.fock import State, current_space

HERE = pathlib.Path(__file__).parent / "oracle"
CASES = json.loads((HERE / "cases.json").read_text())["cases"]
FIXTURES = json.loads((HERE / "fixtures.json").read_text())["results"]


# Functions that parse_mathematica leaves as undefined functions.
MATHEMATICA_FUNCTIONS = {
    "KroneckerDelta": sp.KroneckerDelta,
    "UnitStep": sp.Heaviside,
    "Conjugate": sp.conjugate,
}


def scalar(text, ns):
    """Parse a Mathematica InputForm scalar and map it to the test symbols."""
    # InputForm writes 1.5*10^-7 as 1.5*^-7.
    text = re.sub(r"\*\^(-?\d+)", r"*10^(\1)", text)
    e = parse_mathematica(text)
    for name, fn in MATHEMATICA_FUNCTIONS.items():
        e = e.replace(lambda u, name=name: isinstance(u, sp.Function) and u.func.__name__ == name,
                      lambda u, fn=fn: fn(*u.args))
    return e.subs({s: ns[s.name] for s in e.free_symbols
                   if isinstance(ns.get(s.name), sp.Symbol)})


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
    return SimplifyKD(e) == 0


def build_expr(fx, ns):
    res = Expr(0)
    for term in fx["terms"]:
        prod = Expr(scalar(term["coeff"], ns))
        for o in term["ops"]:
            species = ns[o["name"]]
            assert isinstance(species, Species)
            args = [scalar(a, ns) for a in o["args"]]
            prod = prod * species(OpType(int(args[0])), *args[1:])
        res = res + prod
    return res


def build_state(fx, ns):
    space = current_space()
    res = State(space, {})
    for term in fx["terms"]:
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
