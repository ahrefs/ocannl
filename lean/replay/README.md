# A3 · Inferring shapes once

A Lean 4.36.0 and Std experiment for [gh-ocannl-2979](https://github.com/ahrefs/ocannl/issues/2979).
Run `lake build` here. The default target checks proofs and concrete examples,
treats warnings as errors and prints the main theorems’ axioms.

## What a trace must preserve

[Eliminate.lean](Replay/Eliminate.lean) starts at a list of dimension equalities.
An atom is a natural number or a variable. The ports are argument and result
axes, parameter dimensions and dimension captures. A temporary belongs to the
body of one call. `trace` eliminates temporaries by substituting through the
remaining equations. For example, `t = x, y = t, t = c` yields `y = x, x = c`.
Dropping the three equations that mention the private variable would lose both
the result shape and the tie to the capture.

`project_correct` works for every choice of variables to hide. An assignment
satisfies the residual exactly when some assignment agreeing on every visible
variable solves the original system. This preserves correlations between
unknowns even if neither side has a concrete size. Hiding all variables gives
a decision procedure for consistency, proved correct by `consistent_iff`.

The model assumes a complete list of equalities, including any equations the
solver introduced. It does not recover that list from an OCaml trace. See
[shape schemes](../../docs/shape_inference.md#shape-schemes) for the solution
equations and anchors real traces carry. There is no model of row variables,
mixed row and dimension captures, basis tags, broadcasting, bounds, affine
constraints, staged closing or projection failures. This is a separate Lake
project with no compiler or timing claim.
