"""Timing of basis generation and matrix representations for a Hubbard chain.

    python benchmarks/hubbard_chain.py [number of sites, default 4]

Counterpart for Mathematica SNEG: benchmarks/hubbard_chain.wl
"""
import sys
import time

from pysneg import (hamiltonian_hubbard, makematricesbzvc, matrixrepresentationvc,
                    matrixrepresentationvcsparse, nonebasisvc, qsbasisvc, qszbasisvc,
                    snegfermionoperators, snegrealconstants)

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
c = snegfermionoperators("c")
t, U = snegrealconstants("t U")
sites = [c(i) for i in range(1, n + 1)]


def timed(label, f):
    t0 = time.perf_counter()
    r = f()
    print(f"{label:<46s} {time.perf_counter() - t0:8.3f} s")
    return r


print(f"Hubbard chain, {n} sites, Hilbert space dimension {4 ** n}")
h = timed("Hamiltonian", lambda: hamiltonian_hubbard(c(), n, U, t, 0))
bqsz = timed("qszbasisvc", lambda: qszbasisvc(sites))
bqs = timed("qsbasisvc", lambda: qsbasisvc(sites))
timed("makematricesbzvc, (Q,Sz) basis, symbolic", lambda: makematricesbzvc(h, bqsz))
timed("makematricesbzvc, (Q,S) basis, symbolic", lambda: makematricesbzvc(h, bqs))
full = nonebasisvc(sites)[0][1]
if n <= 4:
    timed("matrixrepresentationvc, full space, symbolic", lambda: matrixrepresentationvc(h, full))
m = timed("matrixrepresentationvcsparse, full space",
          lambda: matrixrepresentationvcsparse(h, full, subs={t: 1.0, U: 4.0}))
print(f"non-zero matrix elements: {m.nnz}")
