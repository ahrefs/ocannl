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

The initial examples assume one workgroup, ordinary sequentially consistent accesses,
fixed dynamic events, in-bounds addresses with aliases already resolved and
truthful ordering facts. The base checker takes these facts as inputs. The
lane programs below derive order and check participation for a finite grid.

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

[Dataflow.lean](Observations/Dataflow.lean) allows a store to compute its
value from previous events, including loads of other cells. Check both
`validate` and `dataflow`. The latter checks the declared operand lists,
which preserve order and multiplicity. `available` proves that these operands
occur before the store in every legal execution. A load of one cell feeding
a store to another illustrates why same-cell checks alone miss a dependency.

`computedValues` proves that any two evaluations satisfying the same initial
values, deterministic computations and operand lists agree at every event.
The proof follows reference order, using the writer theorem for loads and
the values of earlier operands for stores. It assumes the two evaluations
exist and keeps the per-event computations fixed. Checking that a backend
really implements those computations remains open.

[Fusion.lean](Observations/Fusion.lean) models [#2951](https://github.com/ahrefs/ocannl/issues/2951)
with two cells and two iterations. Each iteration zeros both cells and writes
its own result. A forward memory interpreter computes the tail with bias 10.
Moving the first tail read beside its store changes [10,12] to [11,12]. The
sequential candidate passes the conflict test and fails validation even without
output probes. Zero only the current cell and the same relocation passes. An
early read is also tested as an invalid report of final memory.

## Two lanes and scoped barriers

[Barriers.lean](Observations/Barriers.lean) models [#963](https://github.com/ahrefs/ocannl/issues/963).
When both lanes read the old cell and only lane 0 updates it, one of three
shuffles gives lane 1 the new value. A single writer is insufficient.

In the two-lane model of the tensorized fallback, lanes zero separate cells,
lane 0 writes back cell 1 and both lanes read cell 1. A uniform fence creates a
new epoch only for covered memory. The checker uses lane order and epoch order.
An independent replay enumerates lane shuffles, keeps nondecreasing epochs and
runs the forward interpreter, using distinct tags for the stored values.

| Fences covering device memory | Shuffles admitted by epoch order | Both reads agree | Checker |
| --- | ---: | ---: | --- |
| Both | 4 | 4 | Accept |
| Trailing only | 6 | 4 | Refuse |
| Leading only | 6 | 4 | Refuse |
| Neither (threadgroup only) | 10 | 4 | Refuse |

The threadgroup-only twin passes for threadgroup cells. The counts are checked
by reduction on this example. The general proofs do not rely on shuffle
enumeration. The checker and replay share the assumed epoch assignment.
These are abstract memory orders, with missing visibility modeled by dropping
order edges. The counts do not predict hardware behavior in a race.

## Inferring edges from lane programs

[Program.lean](Observations/Program.lean) starts a step earlier. Supply the
physical roster of (workgroup, lane) pairs and one finite list of accesses
and barriers per lane. Include even lanes with no accesses. For this model
all accesses target **one** memory space, either device or threadgroup.
Physical cell numbers must already distinguish separate workgroups' local
allocations. Device cells can alias across groups.

`uniform` requires exactly the roster, without duplicates. Within a group
it compares the complete ordered list of barrier sites and fence masks,
including barriers whose fences miss the selected space. `sharedCuts`
proves that all participants then have the same visibility points. These are
named by group and dynamic barrier ordinal. Executing one site twice
therefore produces two distinct points when its fence covers the space.

A visibility run is a shuffle of the lane words. Each lane occurs as a
subsequence. A shared cut occurs once in the entire shuffle and each
access is private to its issuing lane. `executes` checks this directly.
A barrier missing the selected space contributes no cut, so an accepted
shuffle models an order of memory observations. Hardware may issue the
instructions in a different order.

`order` consults only the lane programs. It orders accesses in one lane
and accesses on opposite sides of a shared cut. `order_sound` proves every
inferred edge points forward in every such shuffle. `legal` shows that
erasing cuts always yields a legal run for the checker. This proves soundness
relative to the shuffle semantics. The caller must still establish that the
roster is complete, unrolling is faithful, each site identifies the intended
barrier and the backend really supplies these visibility guarantees. When
different loop iterations must rendezvous separately, include their identity
in the site label. Equal counts of visits to a static site alone can hide
different iterations skipped by different lanes.

## Certifying all shuffles and multiple groups

[Certificate.lean](Observations/Certificate.lean) combines these checks with
`validate` and `dataflow`. Supply one concrete visibility shuffle to demonstrate
that the program has a run. `observations` proves all reads and reported final
sources agree with the sequential reference for **every** shuffle. `values`
transfers this to event values for any two evaluations using the same initial
values and deterministic store computations.

`conflictLocal` proves that in a successful certificate every conflicting
pair comes from lanes of one workgroup. The proof recovers a unique issuing
lane for each access, then checks that every edge used to order a conflict
stays within a group. A device fence changes the space it covers but does
not enlarge the participating group.

[Grid.lean](Observations/Grid.lean) checks two groups with matching barriers
at the same site. The sample shuffle puts the write first. A different valid
shuffle lets a reader in the other group observe the initial contents, and
the checker rejects that program. Giving the reader its own initialized
cell passes, as does having both groups read a shared initial cell.

## Executing the checked program

[Interpreter.lean](Observations/Interpreter.lean) discharges the existence
assumption of `values`. The interpreter folds over accesses, updating memory,
loading the current contents and recording one value per occurrence for
later operand lookup. It has no access to the reference's intended writers,
fence scopes or the inferred order.

`execute_correct` proves that for every certified program, every visibility
shuffle, every initial memory and every fixed family of deterministic store
computations, the interpreter agrees with the reference on **every event
value** and the **final memory** of each reported cell. In particular, the
arbitrary default used for unexecuted operands is never needed. The proof
uses `dataflow` to put every operand before its consumer. In the two-lane
copy example the first lane adds one load to itself and the second reads
the result after a fence. Reordering an unrelated load still gives `x + x`
for every natural input `x`.

## Rechecking the two-lane example

[Scoped.lean](Observations/Scoped.lean) starts with the two lane programs
from #963. `epochAgreement` checks the inferred edges against the earlier
manual epoch assignment for all 25 ordered pairs, both spaces and all four
device fence combinations. `accepted` proves that the device example needs
both fences to publish device memory. The threadgroup variant passes in
all four cases. Changing one lane's site or mask alone can leave the
threadgroup observations unchanged. The participation check still refuses
both mismatches.

For every fence combination the supplied shuffle gives the reference
answer. The interpreter also checks two alternative device shuffles
where the result should be 37.

| Missing coverage | What changes | Lane 1 reads | Final cell |
| --- | --- | ---: | ---: |
| Trailing | Lane 1 reads before writeback | 0 | 37 |
| Leading | Lane 1 zeroes after writeback | 0 | 0 |

Comparing only final memory would miss the first failure. These are concrete
counterexamples within the abstract model. The [finished-kernel judgment](../../docs/design/gh-ocannl-1463.md)
still needs a faithful extraction of the emitted accesses and synchronization.
Mixed memory spaces, atomics, reduction trees and the internal behavior of
collectives require separate reasoning. The checks here enumerate accesses
and search lane words for pairs. Cost and conservative refusals on real
schedules remain open.

## Replaying the cases on compiler IR

[read_observations.ml](../../test/operations/read_observations.ml) walks
concrete low-level programs with `Access_fold`. The fixtures identify each
access by its site and occurrence, with a fixed order within each site,
distinct buffers and unchanged store computations. The experiment compares
writer identities with those in the reference prefix. It also runs a
separate memory interpreter, `Ll_test.interpret`, on the examples.

* Moving a tail past a whole-buffer zero changes one result, while narrowing
  the zero to the current cell makes the same motion safe. An uncovered
  cell matters only if read.
* Mutating the caller's index array after building a candidate leaves the
  validated candidate unchanged (its `Index_vec.t` is immutable,
  gh-ocannl-2923), still reading 11. A second candidate built with read
  index 1 instead of 0 still satisfies `Schedule.Validated.check`
  individually while changing the result from 11 to 22; extracting its
  events exposes the change in their relationship.
* In the two-lane case, removing trailing device coverage admits six
  interleavings. All six give the expected final shared cell and only
  four give both expected reads.

This test supplies the two expanded lanes and the fence coverage.
It checks neither hardware visibility nor arbitrary emitted kernels.
The production schedule checks are unchanged.
