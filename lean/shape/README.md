# A0 and A1 · From shape inference to iteration spaces

Run `lake build` in `lean/shape` with Elan. The project pins Lean 4.36.0, uses
only Std, treats warnings as errors and prints the axioms of the main results.
[A0](https://github.com/ahrefs/ocannl/issues/2983) tracks global inference.
[A1](https://github.com/ahrefs/ocannl/issues/2976) tracks observable alignment
and elaboration. The models build separately from OCaml.

See the [related work and novelty assessment](../../docs/research/a1-related-work.md) for the closest prior results and remaining uncertainties.

## Global inference

The [A0 proof guide](../../docs/research/a0-solver.md) connects
[Caps](Shape/Caps.lean), [Binding](Shape/Binding.lean),
[Principal](Shape/Principal.lean) and [Scheduler](Shape/Scheduler.lean)
to the technical report and the executable bounded solver. The proofs
share the rank preflight and the semantics of marked operand expansion
with the developments below.

The [inference results](../../docs/research/a0-solver.md#certified-search)
link generation, replay, bounded search and componentwise cutoffs on the
same store. See [forwarding](../../docs/research/a0-forwarding.md) for path
and sharing laws and [the rank guard](../../docs/research/a0-termination.md)
for a trace comparison with OCaml. The default build includes these modules.

## Attention weight rank

For the [one-block graph](../../docs/research/a0-coverage.md#how-much-rank-does-an-interior-marker-save),
let X be 2 followed by n−1 threes and S be X with a 5 inserted after 2.
The two literals have trailing batch markers. For every n ≥ 2,
`Shape.Attention.replaySeparation` gives the **minimum batch rank of the
weights** as n+1 with arbitrary markers and 2n+1 with endpoints only.
Each tensor port has its own marker, shared across all its uses. All
other ranks are unbounded.

* [Contiguous](Shape/Contiguous.lean) proves that exact contiguous
  blocks survive pointwise expansion at either endpoint, even when
  neighboring axes are broadcast tops.
* [Attention](Shape/Attention.lean) uses `Generation.acceptsGraph` for
  all 14 operations on 21 tensors. The score path preserves X as a
  block under endpoint alignment. The context spec forces a prefix
  from S but leaves the final weight and value batch axes distinct.
  Their equality is unnecessary for the lower bound.
* [AttentionRank](Shape/AttentionRank.lean) constructs two complete
  assignments. The shorter one uses interior markers on the exponential,
  the sum and the projection. The longer one gives the weights S X and
  the residual X S X. Both supply the local labels and meet the remaining
  input, output and parameter constraints.
* [AttentionReplay](Shape/AttentionReplay.lean) gives each inferred port
  its own variable. `replayed_iff` proves that projecting solutions of
  the generated store, including the h, d and e pins, gives exactly the
  direct solutions. `replaySeparation` transfers both minima to replay.

Run `lake --wfail build Shape.AttentionReplay` here for the proof and
axiom audit. This is a theorem about the declarative graph with separate
value source. It makes no claim about acceptance by the OCaml solver.

## A decision before the first template request

[RankCheck.lean](Shape/RankCheck.lean) keeps both signed offsets and a
pinned zero for closed rows. Start all ranks at zero. In each round
each target takes its largest incoming requirement or zero if larger.
If N distinct vertices occur as targets, N rounds suffice. A strict
increase in the next round would require N+1 distinct targets, by
following edges with nonincreasing slack against any satisfying assignment.
The resulting ranks are pointwise least. They are at most N times
the maximum positive offset (or zero if there is none).

[Preflight.lean](Shape/Preflight.lean) translates both sides of each
initial comparison, including both orientations of an equality.
`dichotomy` either excludes every rank model or gives a witness, an
exposure bound and a step bound for the deferred queue below. The
separate OCaml rank graph records only certain nonnegative edges.
Rejecting inconsistent ranks is sound, but accepting ranks says
nothing about dimension compatibility or placement.

[Closing.lean](Shape/Closing.lean) asks whether exact ground ranks can be
chosen together. For an initially feasible problem, `pairs` proves that
every conflict has a witness of one or two choices. For example, a ≥ b
allows a = 0 alone and b = 1 alone. Their combination fails. The proof
takes the least extension of each lower bound in turn and combines
these by pointwise maximum. This also explains why the old least ranks
cannot simply be reused after pinning b.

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

## From growth to termination of a rank worklist

[Worklist.lean](Shape/Worklist.lean) gives each open row a slot and an
explicit flank count. Each slot has a current head and an exposure. An
inspection can park a job, or commit a positive deficit with all three
edges and reopen every job. The slot survives the change of head. The
guard requires a potential on the resulting graph. A different potential
can witness each prefix.

* `inspection_bound` extracts the growth subsequence of an arbitrary
  segment between substitutions. For `L` jobs in total, add the initial
  queue length to `(L+1) * (H+B*m)*m` to bound **all** inspections.
* `replace_rank` proves that eliminating one slot by an oriented equality
  preserves row ranks under the binding. Substitution folds the current
  exposures into the flanks of every pending and stored occurrence. This
  can change the offset bound. For example, binding `a = b + 2` wakes
  `b + 1 ≥ a` as a self-deficit, blocked for every choice of fresh head.
* `terminates` proves well-foundedness for a finite nonempty slot universe.
  Each binding eliminates a live slot. Each external reopening consumes a
  pass. Recompute the inspection bound between these changes. No fairness
  or satisfying rank assignment is needed. Even arbitrary parking is allowed,
  so termination alone says nothing about success or completeness.

[Issue #2978](https://github.com/ahrefs/ocannl/issues/2978) remains open.
The OCaml solver queues a template equality before it commits the binding.
Several such requests may overlap. The Lean worklist commits growth atomically
and does not model dimension processing, newly generated comparisons, search
or rollback.

## Overlapping template requests

[Deferred.lean](Shape/Deferred.lean) models the deficit arm of
`solve_row_ineq` in [row.ml](../../tensor/row.ml). It names each cached
head by the parent and the signed trailing and leading differences,
within one uninterrupted cache lifetime. A signed key `(k+1, -k)`
exposes just one trailing position for every natural k. The exposure
alone cannot identify the key.

A rank model of the input variables extends recursively to those names.
`split` proves the deficit and anchor edges, the equality queued for
later and the replacement inequality. It also charges the deficit to
the inequality immediately, even on a cache hit. `replace_job` shows
that substituting a rank-correct binding preserves full ranks and can
only decrease the outstanding charge. This includes substitution into
an earlier, still pending request.

[DeferredQueue.lean](Shape/DeferredQueue.lean) proves termination of this
fragment on rank-satisfiable input. In the vocabulary of §5.4 of the
technical report, only the **inequality** lineage continues uniquely.
The extra row equality is a genuine second row job. A scheduling step can
act on any comparison, even a stored one, and leave earlier requests
pending. A binding consumes one equality and substitutes through every
other job. An inert step must either shorten the pending queue or use one
of finitely many passes.

* Let C be the sum of hidden result ranks of the inequality occurrences
  under any one input rank model. `bounds` limits total inequality-deficit
  exposure to C, hence bounds the number of requests and cache insertions
  too. This needs no bound on the signed cache keys.
* An asymmetric equality can allocate a fresh head even when C is zero.
  For instance, `[2].<a> = <b>.[2,2,2]` binds a to `<fresh>.[2,2]` and
  leaves a balanced crossing. `Action.cross` rewrites all jobs, keeping
  any common outer flanks on both sides of the residual equality. Either
  leading or trailing exposure is allowed in this rank abstraction.
* Charge an equality the sum of its two hidden ranks. Charge an inequality
  of full result rank r and hidden result rank h the amount (2r + 2)h.
  A crossing decreases the equality charge. A deficit leaves r unchanged
  and decreases h by at least one, covering the emitted equality's charge
  of at most 2r and one extra job. Substitution cannot raise other charges.
* Let B sum these charges, the job count and passes left. An active step
  strictly decreases B. It may wake all stored jobs. `accounting` proves
  that B² plus the pending length decreases at **every** step.
  `terminates` excludes infinite schedules without a fairness premise.

This proof uses no rank-cycle check. It does require that other rules
do not duplicate inequalities or generate additional comparisons. The
fragment omits dimension solving, closing guesses, cache retirement and
rollback. It cannot settle [#2978](https://github.com/ahrefs/ocannl/issues/2978)
on rank-inconsistent inputs.

[DeferredControls.lean](Shape/DeferredControls.lean) gives a tight family.
For n inequalities requiring aᵢ to cover aᵢ₊₁ followed by one axis, the
least hidden ranks are n, n−1, …, 0. `stairs_bound` and `attainable` prove
the maximum total exposure is n(n+1)/2. Processing the last job first
and immediately binding each template exposes 1, 2, …, n axes in just n
requests. Exposure and the number of cache entries differ.

A second, executable schedule appends requests after older jobs. Every
prefix comes with a proof that it follows the queue rules. For n = 5
it exposes all 15 axes through 15 distinct cache keys. Six unit deficits
at one parent occupy four keys. Equating two parents before their unit
deficits instead of after reduces their keys from two to one. These
examples correspond to the Stage1 measurements in
[test_row_crossed_templates.ml](../../test/einsum/test_row_crossed_templates.ml).
The Lean scheduler and Stage1 need not choose the same interleavings.

## Why forwarding needs a marker check

[Forward.lean](Shape/Forward.lean) characterizes forwarding for exact
axes. In a chain V ≼ E ≼ W, every consumer of E accepts W exactly when
W requires a prefix of E’s left flank and a suffix of its right flank.
Just insert 2 and 3 separately at E’s marker. Both must work. E ≼ W
alone checks the flat E and misses this distinction.

* [Issue #2982](https://github.com/ahrefs/ocannl/issues/2982) has
  V = [2,9], E = [2]· and W = ·[2]. The forwarded constraint would
  compare 9 with 2. The [chain test](../../test/einsum/test_row_marker_chain.ml)
  also reaches this case with two ReLUs. Of six orders of calling
  Shape.set_equal, the four that register V before the final call
  read nine zeros then nine ones. The other two raise the mismatch.
* [Issue #2981](https://github.com/ahrefs/ocannl/issues/2981) gives a
  variable two closed result caps [2]· and ·[2]. They agree on the
  flat result. Intersecting their flanks independently loses the full
  axis and blocks a late rank-one witness. For equal total lengths the
  number of lost axes equals the distance between the two markers.

These observations describe revision `8c45729dc`. See the linked tests for
current behavior. Neither case proves divergence.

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

## Which placements can composition distinguish?

[Surface.lean](Shape/Surface.lean) gives the left tensor of a composition
a literal input row of positive default-basis dimensions. The right tensor
supplies the operand output row. Its explicit axes may be ordinary dimensions
or the broadcast top `1_(bcast_if_1)`. This models the inner inequality of
`Compose` in [shape.ml](../../tensor/shape.ml) and the closed-row and
ground-dimension cases of `solve_row_ineq` and `solve_dim_ineq` in
[row.ml](../../tensor/row.ml). Assume all unrelated constraints have been
discharged. The observation is the shape verdict before projection inference.
`accepts_exact` relates this to `Placement.accepts` for exact axes.

* `observable_iff` identifies the entire observation with two rows, the flat
  pattern and its expansion by one inserted top. `shift_iff` shows that moving
  the marker across a block is invisible exactly when **every** axis in that
  block is a broadcast top. In particular, a singleton of basis `default`
  distinguishes the two placements.
* `eight_probes` decides agreement at *all* ranks with at most eight literal
  consumers. For each operand, take the two patterns above. Replace all tops
  by 2 in one copy and 3 in another. Both copies pass for the original operand.
  If the second operand requires an exact dimension at a wildcard, at least
  one copy fails. Mutual acceptance recovers both patterns. These consumers
  require no special basis annotations or choice of a result marker.

The statements concern mathematical widths, independent of allocation and
machine limits. Other bases, symbolic dimensions and open consumers remain
outside this model.

## Which splits can the program declare?

[Identity.lean](Shape/Identity.lean) models an identity `Permute` whose two
sides repeat a row of fresh, pairwise distinct explicit names and one named
ellipsis. `reassemble` follows the open/closed case of `Row.unify_row`. It
matches both flanks against the flat input, keeps the unconsumed parts of
the original flanks in the ellipsis, then splices them between the same names.

For a rank-`n` input with marker `i`, put `a` names before the ellipsis and
`b` after it. `permute_eq` proves failure for `a + b > n` and otherwise
reconstructs the flat row with marker `i` clamped to `[a, n-b]`.

* **Vary the spec.** Every split is declarable by writing all the axes
  explicitly around an empty ellipsis (`declare_split`).
* **Fix the spec on a left-marked literal.** The deterministic match selects
  `a`. Flat matching alone permits every split of the captured block.
  `policy_independent` proves that every such split agrees with the
  deterministic one on all composition probes exactly when the captured
  block consists entirely of broadcast tops.

For [3,5], `..r.. => ..r..` captures both axes and inherits split 0.
Composition against [3,9,5] fails. An arbitrary flat solution can instead
split after the 3. To *declare* this split write
`i,..r..,j => i,..r..,j`, which captures an empty row and succeeds.
These proofs model closed-input matching, without parser, variable-solving
order, deferred substitutions or a general reconstruction theorem.

## From composition to contraction events

[Alignment.lean](Shape/Alignment.lean) labels the consumer axes from left
to right. Project the operand prefix from the start and its suffix from
the end. An explicit top reads coordinate zero. An inserted axis adds a
consumer loop without adding an operand coordinate. This is the intended
alignment in `Row.get_proj_equations` for the composition inequality.
`accepts_iff_aligned` proves the shape check is exactly a rank check and
equality of the generated operand extents with its declared widths.

`events_iff` lifts the eight-probe test to equality of **all** ordered
contraction traces, counting rejection as its own outcome. For any one
consumer, successful alignment alone does not force equal traces. With
[3,3,5] as consumer and [3,5] as operand, split 0 reads the second
size-three coordinate and split 1 reads the first. The streaming fold
on row-major range data gives 7770 and 9270 for the respective first
output elements. The model uses exact arithmetic and one fixed order.
It does not verify the OCaml projection solver or backend scheduling.

For one fixed wider literal accepted under both placements,
`fixed_consumer` gives a different criterion. The operand addresses agree
at every consumer coordinate exactly when **all crossed axes have width
one**, whatever their basis in this fragment. An exact singleton always
reads zero on a common consumer, yet can rule out other consumers.
`event_iff` connects these address calculations to the generated tuples.
The proof of necessity sets one of the displaced loop coordinates to 1
and all others to 0, isolating the changed read even at repeated widths.

## Reconstructing local iteration after global closing

[Program.lean](Shape/Program.lean) studies a finite program of row bindings
followed by contraction uses. A literal row can contain named positive
widths and broadcast tops. An identity declaration refers to a previous
binding and puts a fixed number of fresh names on each side of one named
ellipsis. A use names one operand and supplies a consumer row of positive
constants or named widths. Names for widths are global. A binding can have
arbitrarily many users. Each contraction computes one reduction at a fixed
outer position.

The two evaluations meet at `execution` for **every** proposed width
substitution, including those that fail.

1. Infer symbolic rows by clamping the marker in each identity. Collect
   equations from every use before looking up any named width. Closing
   checks the shared equations and keeps the closed marked rows.
2. With those rows, re-read each use independently. Label its consumer
   axes by position, derive the operand labels and pins and check their
   extents. Run the resulting loop nest with a fresh index environment.
3. For comparison, substitute into the original declarations first and
   remove and splice the captured flanks. Check fit by expanding the
   resulting operand. [Contraction.lean](Shape/Contraction.lean) independently
   enumerates **all** pairs of physical addresses in lexicographic order,
   keeping only pairs that agree at the required flanks with zeroes at
   broadcast tops. This reference has no input of projection classes.

`close_iff` connects symbolic inference with direct declaration replay and
acceptance of every use. `reconstruct` guarantees a local plan per use on
successful closing. `bounded` proves a physical bound for every coordinate
in each generated pair. `ordered` proves equality of the ordered address
lists. Thus `execution` includes rejection and arbitrary stateful folds,
even when changing the order would change the answer.

## What must a shared binding retain?

[Sharing.lean](Shape/Sharing.lean) proves `clients`. Fix the width
substitution and export all the bindings of two successfully checked
programs in order. Every possible new client has the same outcome on
either list of bindings **if and only if** their lists of signatures
agree. A signature consists of the flat pattern and its expansion by one
wildcard. The client may introduce further identities and literals, use
any available binding repeatedly and observe each contraction by a fold.
It sees the new results or rejection. It cannot inspect the old results,
raw marker positions or tensor contents outside the supplied fold.

For sufficiency, clamping two marker positions to the same interval
either coincides or crosses a subblock of the original difference. A
difference consisting only of broadcast tops therefore remains invisible.
For necessity, a single literal consumer distinguishes unequal signatures
even if its accumulator ignores every address. A missing binding fails on
every probe, while a present one always admits a literal consumer. The
eight-probe test per corresponding pair of rows consequently suffices for
all these clients.

The shared example in
[test_marker_composition.ml](../../test/einsum/test_marker_composition.ml)
uses a middle-marked [3,5] twice, then its left-marked view. The first
output elements are 9270, 37215 and 7770 in both Lean evaluators.
The [3,9,5] and [9,3,5] consumers cannot use the same split. An explicit
view for the latter makes the pair valid. The fragment fixes the ranks of
literals and consumers and uses the inherited marker policy. It excludes
general einsum equations, open input ranks, feeding contraction results
into further contractions, the OCaml solver implementation and backend
reordering.

## Running a program without supplying a width assignment

[Solve.lean](Shape/Solve.lean) supplies a small equation solver for this
grammar. Bind a variable to a variable or a constant, and reject two
different constants. The returned symbolic substitution fixes every
solution, and instantiating it at arbitrary positive widths always gives a
solution. Instantiating the remaining representatives at one gives the
pointwise least solution. It is independent of the order of the uses,
even when the chosen representatives differ. This is ordinary unification
on flat width equations after the declared marker policy has fixed the
alignment. It does not search for other marker placements.

[Data.lean](Shape/Data.lean) adds a source reference to each loop plan.
Two different literals can have identical plans and different data.
The reference evaluator carries array values through the bindings.
Compiled kernels instead resolve identity chains to the original input
positions. Each use has its own weight array. The theorem `end_to_end`
starts from the program and these arrays alone.

* On failure, no positive width assignment makes the reference evaluator
  succeed under the declared policy.
* On success, there is exactly one kernel per use. Executing them gives
  the same list of exact integer scalars as the reference evaluator at
  the least closing. The theorem `numerical` also compares both paths at
  any supplied assignment, including failure.

The executable [OCaml example](../../test/einsum/test_marker_composition.ml)
uses one operand twice with different numbers of extra axes and takes an
explicitly re-marked view for a third contraction. Reversing the order of
construction leaves the three independently calculated results unchanged.
It also checks rejection when a second consumer would require a different
split of the same binding. This exercises the implementation on examples.

The signature theorem above compares already closed metadata. For example,
a variable and an exact singleton may both close to one. Adding a consumer
requiring two **before** closing can separate them. The variable can
adapt, while the singleton cannot. Re-solving an extended program and
reusing a closed environment are different questions.

## Can scalar answers alone distinguish placements?

[Values.lean](Shape/Values.lean) answers this for exact integer contractions.
For a given consumer accepted by both operands, the scalar answers agree for
all weight and operand arrays exactly when every read agrees. A weight of
one at a single coordinate and zero elsewhere queries that coordinate. An
operand with a single one then tests the predicted read. Across all literal
consumers, observing rejection as well as the scalar recovers the eight
shape probes above. At one fixed consumer the shape verdict alone is too
weak. Binary labels for the nontrivial consumer axes give a baseline of
one test per bit of the rank, with one test at rank zero.

[Stripe.lean](Shape/Stripe.lean) uses the single gap to do better.
**One scalar test suffices for equal physical operand shapes**, given a
reference placement and any candidate already accepted at the same
consumer. Let g be the excess consumer rank. Each non-unit operand axis
at position i reads either i or i+g. For positive g, put the weight spike
at the consumer coordinate whose bits alternate in blocks of g, forcing
singleton coordinates to zero. Put the operand spike at the reference
read. Every displaced non-unit axis now reads the opposite bit. At zero
gap there is no displacement. For instance, at coordinate 0011 the three
placements of a 2×2 operand read 11, 01 and 00. Only the middle placement
returns one for an operand spike at 01. The OCaml test runs all three.

Without the equal-shape assumption, a second test complementing the bits
on non-singletons suffices. The data are functions restricted to each
operand's own domain. For a known reference and unknown candidate of equal
rank but possibly different widths, `one_can_miss` shows why one consumer
spike can fail, even allowing arbitrary operand spikes. This lower bound
concerns that particular observation model.
