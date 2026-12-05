(* Timing of basis generation and matrix representations for a Hubbard chain
   with Mathematica SNEG.

   wolframscript -file benchmarks/hubbard_chain.wl /path/to/sneg.m [sites]

   Counterpart of benchmarks/hubbard_chain.py *)
args = Rest[$ScriptCommandLine];
Get[args[[1]]];
n = If[Length[args] > 1, ToExpression[args[[2]]], 4];
snegfermionoperators[c];
snegrealconstants[t, U];
sites = Table[c[i], {i, n}];
timed[label_, expr_] := Module[{r = AbsoluteTiming[expr]},
  Print[StringPadRight[label, 46], " ", ToString[NumberForm[r[[1]], {8, 3}]], " s"]; r[[2]]];
SetAttributes[timed, HoldRest];
Print["Hubbard chain, ", n, " sites, Hilbert space dimension ", 4^n];
h = timed["Hamiltonian", hamiltonian[Hubbard, c[], n, U, t, 0]];
bqsz = timed["qszbasisvc", qszbasisvc[sites]];
bqs = timed["qsbasisvc", qsbasisvc[sites]];
timed["makematricesbzvc, (Q,Sz) basis, symbolic", makematricesbzvc[h, bqsz]];
timed["makematricesbzvc, (Q,S) basis, symbolic", makematricesbzvc[h, bqs]];
full = nonebasisvc[sites][[1, 2]];
If[n <= 4, timed["matrixrepresentationvc, full space, symbolic", matrixrepresentationvc[h, full]]];
m = timed["matrixrepresentationvcsparse, full space",
  matrixrepresentationvcsparse[h /. {t -> 1, U -> 4}, full]];
Print["non-zero matrix elements: ", Length[ArrayRules[m]] - 1];
