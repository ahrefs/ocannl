# A1 · From shapes to iteration spaces

Run `lake build` in `lean/shape` with Elan. The project pins Lean 4.36.0, uses
only Std, treats warnings as errors and prints the axioms of the main results.
The [research umbrella](https://github.com/ahrefs/ocannl/issues/2976) tracks
the correspondence to the compiler. The models build separately from OCaml.

## A growth bound for the rank graph

[Rank.lean](Shape/Rank.lean) models a fixed family of chains of row variables.
When a deficit exposes k axes, the old head points to its successor and to the
operand with weight k. A third edge, the **anchor**, points from the successor
to that same operand with weight zero. The residual inequality entails this
rank comparison even if the two marker positions differ.

* `Trace.residual_model` proves that ranks satisfying the original comparisons
  and covering the initial heights also satisfy these edges after subtracting
  already exposed axes.
* `Trace.anchored_length` bounds the number of strict growths by
  `(H + B*m)*m` for m chains, initial heights at most H and a common upper
  bound B on the original signed offsets. Each prefix must admit a potential
  for its edges. The bound is independent of the potential and of fairness.
* `Delayed.basic_prefix` admits **every** finite prefix of alternating growth
  under two inconsistent inequalities when only the weighted edges are present.
  `Delayed.first_anchor_blocks` rules out even the second growth with the first
  anchor. This schedule illustrates a gap in the fairness argument. The OCaml
  regression uses shifted flanks, a separate way to miss a zero edge.

The proof counts growth steps, not solver passes. To deduce total termination
one must still reduce every infinite solver execution to such traces, handling
aliases, fresh variables, stored bounds, retries and the steps between growths.
[Issue #2978](https://github.com/ahrefs/ocannl/issues/2978) tracks this reduction.

## Computing an operation on closed shapes

[Projection.lean](Shape/Projection.lean) starts with **operation-local** class
names and bounded pins. For example, summing the self outer product of [2,3]
visits all four pairs and gives 25. Reusing the same label for both occurrences
keeps only the diagonal and gives 13. A singleton broadcast reads a pin at zero.

The direct semantics enumerates addresses of the individual occurrences
independently and keeps the tuples a single valuation explains. The generator
loops on the first occurrence of each label and reuses its index thereafter.
`generate_correct`, `mem_generate` and `generate_once` identify the ordered
list and its exact coverage. `run_correct` transfers this result to a streaming
fold with arbitrary state, without assuming that reordering is harmless.

For positive label sizes, `output_injective_iff` and
`output_surjective_iff` prove the coverage criteria of Proposition 7.6(i–ii).
An empty factor can make the output map vacuously injective, so the positivity
hypothesis matters. How the OCaml solver obtains these classes from open
shapes, and what happens when a backend changes the order, remain separate
questions.

## Can two consumers share a marker?

[Placement.lean](Shape/Placement.lean) enumerates every split of a flat operand
row for the fragment with exact explicit axes and a single gap. `positions_iff`
proves the enumeration exact for an arbitrary list of consumers. The row [3,5]
can expand to [3,9,5] only with the marker in the middle, and to [9,3,5] only
with the marker at the left. Each use is individually satisfiable, yet the two
uses together admit no placement. The enumeration retains this distinction.

`observable_eq_iff` characterizes equality under **all** such consumers.
Two marked rows accept the same consumers exactly when both their prefixes
and their suffixes agree. The shortest accepted row identifies the flat
content. To distinguish splits, insert either 2 or 3 at the earlier marker.
A longer prefix would have to prescribe both values at the same position.
This works even when the row contains repeated dimensions.

Which of these probes a surface program can declare or observe remains open.
Singleton broadcasting on explicit axes and basis variables are outside this
model.
