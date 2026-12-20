# A4 · Which write does a tensor read observe?

Run `lake build` here with Elan. Lean 4.36.0 and Std suffice. The default build
checks proofs and examples with warnings as errors and prints axiom reports.
This is a standalone experiment for [#2980](https://github.com/ahrefs/ocannl/issues/2980).
It changes no compiler or backend.

## A certificate for a finished schedule

[Checker.lean](Observations/Checker.lean) takes the complete finite set of
dynamic accesses in one possible execution order. Each event names one concrete
physical cell, a load or store and an occurrence tag. The full triple is its
identity. The caller supplies a strict ordering relation, initial coverage by
cell, and the intended source of each read. `none` means the initial state.

* `feasible` guarantees a legal execution. The input listing witnesses acyclicity.
  Duplicate occurrences and self edges fail the check.
* `ordered` requires an edge in one direction for each same-cell conflict,
  including two writes even if nobody reads their result.
* `sound` quantifies over **every** permutation respecting the edges. For any
  split at a read, scanning its executed prefix backwards finds the certified
  writer. A claimed writer must actually write the right cell and precede the
  read. Each competitor must precede that writer or follow the read. An initial
  read needs declared coverage and every writer must follow it.

The relation should include implied ordering edges. The checker never assumes
an absent edge by transitivity, so incomplete relations can cause refusals.
[Controls.lean](Observations/Controls.lean) tests stale and missing producers,
cycles, conflicting stores and [#1976](https://github.com/ahrefs/ocannl/issues/1976).
A hole matters only if accessed without an intervening write.

The model assumes one workgroup, ordinary sequentially consistent accesses,
fixed dynamic events, in-bounds addresses with aliases already resolved and
truthful ordering facts. It does not infer order or coverage from emitted code,
validate uniform participation, or justify a collective's internal behavior.

## Comparison with the sequential reference

[Reference.lean](Observations/Reference.lean) specializes the certificate to
reordering the same dynamic events. `validate` checks the permutation and derives
each intended source from the reference prefix. For each requested output, name
a readback event (add a synthetic one to both traces if necessary). It must see
the final reference writer and follow every candidate write to its cell.

`sources` and `finalSources` prove identity of the respective writers, including
the initial case. `preserves` deduces value equality in any legal interleaving
when corresponding producers and initial cells have matching values. This
shared interpretation is a hypothesis. Arithmetic, store elimination, cloned
accesses, changing layouts and arbitrary reductions need separate reasoning.
The caller chooses the complete set of outputs.

[Fusion.lean](Observations/Fusion.lean) models [#2951](https://github.com/ahrefs/ocannl/issues/2951)
with two cells and two iterations. Each iteration zeros both cells and writes
its own result. A forward memory interpreter computes the tail with bias 10.
Moving the first tail read beside its store changes [10,12] to [11,12]. The
sequential candidate passes the conflict test and fails validation even without
output probes. Zero only the current cell and the same relocation passes. An
early read is also tested as an invalid report of final memory.
