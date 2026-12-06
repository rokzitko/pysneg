(* SPDX-License-Identifier: GPL-2.0-or-later

   Generate reference results for the pysneg test suite with the Mathematica
   package SNEG.

   Usage:  wolframscript -file tools/make_fixtures.wl /path/to/sneg.m

   Reads tests/oracle/cases.json, evaluates the "wl" input of every case and
   writes tests/oracle/fixtures.json. The results are stored in a neutral
   form (operator strings as lists, scalars as InputForm strings), so that
   the Python tests do not need Mathematica. *)

args = Rest[$ScriptCommandLine];
If[Length[args] < 1,
  Print["usage: wolframscript -file tools/make_fixtures.wl /path/to/sneg.m"]; Exit[2]];
If[Get[args[[1]]] === $Failed, Print["cannot load ", args[[1]]]; Exit[2]];

root = DirectoryName[DirectoryName[$InputFileName]];
casefile = FileNameJoin[{root, "tests", "oracle", "cases.json"}];
outfile = FileNameJoin[{root, "tests", "oracle", "fixtures.json"}];
data = Import[casefile, "RawJSON"];

Scan[ToExpression, data["preamble_wl"]];

str[x_] := ToString[x, InputForm];

(* Grassmann numbers z and conj[z] are stored as factors of the operator
   strings, with the name of the generator and a flag for the conjugate. *)
gQ[x_] := MatchQ[x, s_Symbol /; TrueQ[grassmanQ[s]]] ||
  MatchQ[x, HoldPattern[conj[s_Symbol]] /; TrueQ[grassmanQ[s]]];
baseopQ[x_] := MatchQ[x, (h_Symbol)[___] /; TrueQ[operatorQ[h]]] || MatchQ[x, _ket | _bra] || gQ[x];
(* The placeholder of the reference state, VACUUM and conj[VACUUM], and
   exponentials of operator expressions, E^X, are factors of the operator
   strings. The exponent is stored as an expression. *)
vacQ[x_] := x === VACUUM || MatchQ[x, HoldPattern[conj[VACUUM]]];
expQ[x_] := MatchQ[x, HoldPattern[Power[E, y_]] /; !FreeQ[y, _?baseopQ]];
opQ[x_] := baseopQ[x] || vacQ[x] || expQ[x];
(* A symbolic sum of operators, sum[body, {k, ...}], is stored with its
   summation indexes and the terms of the summand. *)
opsumQ[x_] := Head[x] === sum && !FreeQ[x, _?opQ];
(* A normal-ordered product dd[nc[...]] is stored with the list of the
   operators inside the double dots. *)
opfactorQ[x_] := Head[x] === nc || opQ[x] || opsumQ[x] || Head[x] === dd;
ddops[HoldPattern[dd[x_nc]]] := List @@ x;
ddops[HoldPattern[dd[x_]]] := {x};
serop[x_?gQ] := If[Head[x] === conj,
  <|"name" -> SymbolName[x[[1]]], "args" -> {}, "conj" -> 1|>,
  <|"name" -> SymbolName[x], "args" -> {}, "conj" -> 0|>];
serop[x_?vacQ] := <|"name" -> "VACUUM", "args" -> {}, "conj" -> If[x === VACUUM, 0, 1]|>;
serop[x_?expQ] := <|"name" -> "Exp", "args" -> {}, "exp" -> ser[x[[2]]]|>;
serop[x_] := <|"name" -> SymbolName[Head[x]], "args" -> Map[str, List @@ x]|>;

(* One term of an expanded expression: scalar * (operator string | vc | 1) *)
serterm[t_] := Module[{fs, o, v, sc, ops},
  fs = If[Head[t] === Times, List @@ t, {t}];
  o = Select[fs, opfactorQ];
  v = Select[fs, Head[#] === vc &];
  sc = Times @@ Select[fs, !(opfactorQ[#] || Head[#] === vc) &];
  If[Length[o] > 1 || Length[v] > 1 || (o =!= {} && v =!= {}), Throw["unsupported term: " <> str[t]]];
  (* The last entry of a vector can be a ket, vc[1, 0, ket[1/2]]. *)
  If[v =!= {} && Length[v[[1]]] > 0 && Head[Last[v[[1]]]] === ket,
    Return[<|"coeff" -> str[sc], "occ" -> List @@ Most[v[[1]]],
      "ket" -> Map[str, List @@ Last[v[[1]]]]|>]];
  If[v =!= {},
    Return[<|"coeff" -> str[sc], "occ" -> List @@ v[[1]]|>]];
  If[o =!= {} && Head[o[[1]]] === dd,
    If[!(And @@ Map[opQ, ddops[o[[1]]]]), Throw["unsupported factor in: " <> str[t]]];
    Return[<|"coeff" -> str[sc], "dd" -> Map[serop, ddops[o[[1]]]]|>]];
  If[o =!= {} && opsumQ[o[[1]]],
    Return[<|"coeff" -> str[sc], "sum" -> Map[str, o[[1, 2]]],
      "body" -> Map[serterm, terms[Expand[sumExpand[o[[1, 1]]]]]]|>]];
  ops = Which[o === {}, {}, Head[o[[1]]] === nc, List @@ o[[1]], True, o];
  If[!(And @@ Map[opQ, ops]), Throw["unsupported factor in: " <> str[t]]];
  If[!FreeQ[sc, _?opfactorQ], Throw["operator inside a scalar: " <> str[t]]];
  <|"coeff" -> str[sc], "ops" -> Map[serop, ops]|>
];

terms[e_] := Which[e === 0, {}, Head[e] === Plus, List @@ e, True, {e}];

ser[x_List] := <|"type" -> "list", "items" -> Map[ser, x]|>;
ser[x_] := Module[{e = Expand[x]},
  Which[
    !FreeQ[e, _vc],
      <|"type" -> "state", "terms" -> Map[serterm, terms[e]]|>,
    !FreeQ[e, _?opfactorQ],
      <|"type" -> "expr", "terms" -> Map[serterm, terms[e]]|>,
    True,
      <|"type" -> "scalar", "value" -> str[x]|>
  ]
];

runcase[case_] := Module[{res, out},
  res = Check[TimeConstrained[ToExpression[case["wl"]], 300, $Aborted], $Failed];
  out = If[res === $Failed || res === $Aborted,
    <|"type" -> "error", "message" -> "evaluation failed"|>,
    Catch[ser[res]] /. s_String /; StringStartsQ[s, "unsupported"] || StringStartsQ[s, "operator inside"] :>
      <|"type" -> "error", "message" -> s|>
  ];
  If[out["type"] === "error", Print["ERROR in case ", case["id"], ": ", out["message"]]];
  case["id"] -> out
];

results = Association[Map[runcase, data["cases"]]];
Export[outfile, <|"sneg_version" -> ToString[$SnegVersion],
  "mathematica_version" -> $VersionNumber, "results" -> results|>, "RawJSON"];
Print["wrote ", Length[results], " results to ", outfile, "; errors: ",
  Count[Values[results], r_ /; r["type"] === "error"]];
