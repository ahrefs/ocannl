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
