#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Append randomly generated comparison cases to tests/oracle/cases.json.

    python tools/make_random_cases.py

The cases are products of randomly chosen operators (several families,
numerical and symbolic indices, both reference states), their expectation
values, conjugates and commutators. The generator is seeded, so the output is
reproducible; existing cases with the prefix "rnd-" are replaced. Afterwards
regenerate the reference results with tools/make_fixtures.wl.
"""
import json
import pathlib
import random

SEED = 20261205
N_PRODUCTS, N_VEV, N_SEA, N_CONJ, N_CMT = 120, 60, 60, 30, 30

rng = random.Random(SEED)
T = ["CR", "AN"]
SPIN = ["UP", "DO"]


def op(fam):
    """A random operator of a family as (Mathematica text, Python text)."""
    t = rng.choice(T)
    if fam == "c":
        args = [t, rng.choice(["1", "2", "k", "q"]), rng.choice(SPIN)]
    elif fam == "d":
        args = [t, rng.choice(SPIN)]
    elif fam == "f":
        args = [t, rng.choice(["1", "2", "k"])]
    elif fam == "a":
        args = [t]
    elif fam == "b":
        args = [t, rng.choice(["1", "k"])]
    elif fam == "cs":          # Fermi sea, numerical level index
        args = [t, rng.choice(["-2", "-1", "1", "2"]), rng.choice(SPIN)]
    elif fam == "csk":         # Fermi sea, symbolic level index
        fam = "cs"
        args = [t, rng.choice(["k1", "k2", "k3"]), rng.choice(SPIN)]
    else:
        raise ValueError(fam)
    return f"{fam}[{', '.join(args)}]", f"{fam}({', '.join(args)})"


def product(families, lengths):
    ops = [op(rng.choice(families)) for _ in range(rng.choice(lengths))]
    return ("nc[" + ", ".join(o[0] for o in ops) + "]", "nc(" + ", ".join(o[1] for o in ops) + ")")


cases = []


def add(wl, py):
    cases.append({"id": f"rnd-{len(cases) + 1:03d}", "wl": wl, "py": py})


VAC = ["c", "c", "d", "f", "a", "b"]
for _ in range(N_PRODUCTS):
    add(*product(VAC + ["cs", "csk"], (2, 3, 4, 5)))
for i in range(N_VEV):
    # vev[] of SNEG 2.2.2 evaluates strings of fermions. It leaves some
    # strings with bosons unevaluated, for which vevwick[] is the reference
    # instead.
    if i % 2:
        wl, py = product(["c", "c", "d", "f"], (2, 4, 4, 6))
        add(f"vev[{wl}]", f"vev({py})")
    else:
        wl, py = product(VAC if i % 4 else ["a", "b"], (2, 4, 4, 6))
        add(f"vevwick[{wl}]", f"vev({py})")
for i in range(N_SEA):
    if i % 2:
        wl, py = product(["cs"], (2, 4, 4, 6))
        add(f"vev[{wl}]", f"vev({py})")
    else:
        wl, py = product(["csk", "csk", "cs"], (2, 4))
        add(f"vevwick[{wl}]", f"vevwick({py})")
for _ in range(N_CONJ):
    wl, py = product(VAC + ["cs"], (2, 3, 4))
    add(f"conj[z {wl}]", f"conj(z*{py})")
for _ in range(N_CMT):
    (w1, p1), (w2, p2) = product(VAC, (1, 2, 3)), product(VAC, (1, 2, 3))
    add(f"komutator[{w1}, {w2}]", f"komutator({p1}, {p2})")

path = pathlib.Path(__file__).resolve().parent.parent / "tests" / "oracle" / "cases.json"
data = json.loads(path.read_text())
data["cases"] = [c for c in data["cases"] if not c["id"].startswith("rnd-")] + cases
path.write_text(json.dumps(data, indent=1) + "\n")
print(f"{len(cases)} random cases (seed {SEED}); {len(data['cases'])} cases in total")
