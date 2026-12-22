# What the A0 attention graph actually requires

This comparison fixes the earlier all-leading convention for literal rows.
[Production replay](a0-evaluation.md) passes the `prefix_batch` flag to the
same graph builder to anchor literal batches on the left. The two stores
can differ when ranks grow.


The [workshop manuscript](../ocannl_workshop_article_human.md) gives two
attention contractions. Between them, softmax rewrites scores without
changing their conventional shape. Does adding those operations preserve
which shapes the *constraints* admit? The answer depends on the gap choices
of intermediate tensors.

Run `python3 -B docs/research/a0_coverage.py` at the repository root.
The [script](a0_coverage.py) constructs marked constraints and replays
certificates using the Python standard library. It uses the same input
family as the OCaml attention experiment. It does not call OCANNL.

## Translation

Each block has its own four parameter matrices and returns
`x + w_o * context`. The queries, keys and values come from three separate
matrix products sharing x, except in the controls with a separate value
source. The input has batch [3], [2,3] or [2,5,3], empty input row and
output [8]. The last batch axis is sequence length. Each parameter has
empty batch, as in `Tensor.param`. Its input and output are open. The next
block reads the previous residual directly, sharing all its variables.
There is **no output rank annotation**. Even the residual can grow.

| Operation | Generated comparisons per block |
|---|---:|
| Four compositions | 20 |
| Score and context contractions | 18 |
| Two heads, key width 4 and value width 3 | 3 |
| Residual addition | 6 |
| Raw total | 47 |
| Square root and division by the scale | 9 |
| Two reductions to a fixed index | 12 |
| Subtraction, exponential and final division | 15 |
| Full total | 83 |

The raw variant uses the scores directly. The full variant divides by
`sqrt (dim d)` and expands the default-temperature
[softmax](../../lib/nn_blocks.ml). The [generation rules](a0-generation.md)
give three port comparisons per pointwise operand and five per composition.
Both contractions use flat equations for every slot on all three ports.
For example, the pattern `... s | h d` denotes (ρ[s], ι, ◇[h,d]) with an
implicit input ellipsis ι shared with the key slot. The context contraction
uses fresh labels, including its own h. Sharing between contractions goes
through the intervening tensors. Each reduction gets fresh batch and output
row labels.

This translation targets a projection of the forward problem.

* Dimensions are positive default-basis atoms and the broadcast top.
  The three size setters become exact one-axis equations in that alphabet.
  The pinned sizes all exceed one. OCANNL's size-only constraint can also
  preserve a non-default basis outside this fragment.
* The embedded dimension has output [⊤] and otherwise empty rows. Fixed
  index 0 introduces a fresh axis with minimum width one, automatic in this
  alphabet. Its projection index is outside the shape problem.
* The graph starts with tensor ports. It omits random initialization,
  packed counters, gradient nodes, schemes, parameter diagnostics and
  closing actions. A pure witness certifies the given comparisons only.
  The experiment compares a hand translation with observed shapes. It
  does not establish equivalence with OCaml constraint generation.

## Two ways to close a shared graph

For each of the 24 combinations (raw or full, three batch shapes, depths
1, 2, 4 and 8), the script first takes the simultaneous least feasible
ranks and puts every marker at the start. It solves the resulting scalar
problem with [the bounded reference](a0_bounded.py). Independently, it
reconstructs the expected tensor shapes and supplies concrete slot
witnesses. Both certificates pass direct replay of the original graph.
Giving the score label h value 1 fails replay.

For one full block with batch [2,3], the second assignment has query and
key outputs [2,4], value and context outputs [2,3], scores and normalized
weights [2,3] | [3] → [2], and residual [2,3] | [] → [8]. All markers
are leading. The two reductions have input [⊤]. In the least-rank assignment
the query matrix can have **empty output**. The composition only requires
the query output [2,4] to refine the matrix output. A scalar can broadcast
there. This explains why the least-rank certificate alone says little
about the intended trainable parameters.

## Three changes to the value source

Hold x at batch [2,3]. Use a separate value source with the same feature
row [8]. First use the historical all-leading declarations.

* **[2,4]** changes the sequence length. The score contraction requires its
  key label to equal 3. The context contraction requires its key label
  to equal 4. Both contractions place that label on a rank-one input row.
  Along the intervening chain the input ranks can only increase, so every
  one must be one. The rigid 3 therefore propagates all the way to the 4.
  This is impossible even with unlimited rank in the other ports.
* **[7,3]** and **[2,5,3]** keep sequence length 3. In the raw graph the
  query and key force the penultimate score batch axis to 2. The context
  contraction shares that axis with the value, which demands 7 or 5.
  Neither choice works. In the full graph both admit a larger solution.

Write m = 7 or 5 respectively. Starting from the second certificate above,
change only the following batch rows and the corresponding local labels.

| Tensor | New batch |
|---|---|
| Exponential and sum | [2]◇[3] |
| Normalized weights, value and context | ◇[2,m,3] |
| Output projection | [2,m]◇[3] |
| Residual | ◇[2,m,2,3] |

The normalized weights insert the m axis into their two operands. At the
residual, the projection expands to [2,m,⊤,3] while x expands to [⊤,⊤,2,3].
Both fit. Returning just one of the exponential, sum or projection markers
to the start breaks replay while preserving every width. These placements
witness a difference between the declarative graphs. They require choices
that the production closing policy does not promise to find.

The negative test `suffix_conflict` keeps only scalar comparisons that every
placement must satisfy. Count k from the right, starting at one. A known
trailing axis is exact. The k-th axis inside a hole is shared across all
its occurrences whenever the rank lower bound guarantees that axis. For a
fixed hole rank we can also read through it to the leading flank. Skip
uncertain positions. Flat equality aligns these offsets in both directions.
A directional comparison aligns them only in the operand's explicit suffix
or when rank bounds force zero padding. Inconsistent scalar consequences
refute the store. Absence of a conflict proves nothing. The script checks
the wrong sequence length at every depth and batch shape too, always
obtaining the same rank bounds as the corresponding positive graph.

If all markers are leading, every operand with empty leading flank aligns
along its whole suffix. Running the stronger check rejects both expanded
examples at **all ranks** under that restriction. In the normalized graph
at least one nonleading marker is therefore necessary. An increase in the
available rank alone cannot explain the change.

### Why the sequence control changes with prefix batches

With today's declarations, [2,4]◇ fixes the first two value axes.
The context contraction reads the **last** axis of the projected value V.
Those positions need not coincide. In the raw graph K and V have equal
batch words. They share the prefix through the scores and their final
labels coincide through the scores' input row. The two declared prefixes
[2,3] and [2,4] therefore conflict at every rank.

In the full graph, if the weight batch has rank two, both K and V must
still have rank two. The same input-row conflict between 3 and 4 applies.
The script checks this by bounding the weight batch with two fresh labels
and running `suffix_conflict`. At rank three the following assignment works.

* Extend V to [2,4,3]. Give the exponential and sum [2]◇[3] so that the
  weights can insert 4. Both key labels are now 3.
* Give the context [2,4,3] and the projection [2]◇[4,3]. The residual
  [2,3,4,3] preserves the prefix of x and inserts 3 into the projection.

With endpoint markers, rank three cannot fit the contiguous [2,3] from
the scores into a weight batch starting with [2,4]. At rank four use
[2,4,2,3] on V, weights, context and projection and [2,3,2,4,2,3] on
the residual. Both witnesses replay all three ports. Neither makes a
length-four sequence interchangeable with a length-three one. In both
solutions 4 has become an outer batch axis.

### Replaying both rank witnesses in OCaml

[Direct replay](../../test/operations/attention_replay.ml) supplies
the marked tensor rows of both [rank witnesses](#how-much-rank-does-an-interior-marker-save)
at n = 2. It registers the original 14 forward operations with
`Shape.propagate_shapes`, sharing the same shape objects across uses.
Only the fixed-index reduction widths are left for closure. Both become
broadcast singletons. OCaml accepts weight batches [2,5,3] and
[2,5,3,2,3], and derives projections for every step. Moving just the
exponential or sum marker to the front forces 2 against 5. Moving just
the projection marker to the front forces 2 against 3.

This isolates checking a supplied solution from [inferring the open
ports](a0-evaluation.md). The test adds no identity views and executes
no kernels. Run it with
`tools/test-run.sh run build @test/operations/runtest-attention_replay`.

## Recovering a witness from a closing

For a generated store and a table of concrete tensor rows, `recover`
reconstructs the operation-local variables. It takes exactly the ports in
`visible_names(store)`, such as `0.scores.i` for the first score tensor's
input. Each supplied value is a pair of ground flanks in an
`a0_bounded.Row`. Literals, including the empty batch of each weight, are
already in the store. In the raw graph the normalization step is absent and
the context reads the scores directly.

Every local row variable occurs only in flat equations against visible
ports. Slice off the pattern's leading and trailing axes to recover the
middle word. Reject if a slot is too short or two uses demand different
words. Any marker realizes that word here, so choose a leading one.
With every row fixed, scalar saturation determines whether any label
assignment works. Finally replay against the original comparisons. The
script checks that this procedure recovers the concrete slot witnesses of
both the conventional and expanded solutions. It rejects a changed query
width and each independently reset marker in the expanded graphs.

## How far rank certificates reach

For a comparison of a result x with an operand y, let w count explicit
axes. Draw an arc from the result hole to the operand hole of cost
w(x) − w(y). An equation adds the reverse arc with opposite cost. Use
vertex 0 for absent holes and add a zero-cost arc from each hole to 0.
Each arc bounds the destination rank by the source rank plus cost. Hence
distances from 0 give upper bounds where finite. Negated distances to 0
give simultaneous least ranks by the triangle inequality. A negative
cycle refutes rank feasibility.

The table uses x with batch [2,3]. The finite and exact columns count
holes with a finite upper bound and with coincident bounds respectively.
The last four columns count **parts**, the weak components of comparisons
between open holes. A part includes every comparison touching those holes.
Purely closed comparisons have no part. Scalar names can link multiple
parts, so successful per-part solutions would still need to agree on those
names.

| Variant | Depth | Comparisons | Holes | Finite | Exact | Parts | Sync | Star | Forest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 1 | 47 | 33 | 9 | 6 | 13 | 9 | 9 | 13 |
| Raw | 2 | 94 | 66 | 18 | 12 | 19 | 14 | 15 | 17 |
| Raw | 4 | 188 | 132 | 36 | 24 | 31 | 24 | 27 | 29 |
| Raw | 8 | 376 | 264 | 72 | 48 | 55 | 44 | 51 | 53 |
| Full | 1 | 83 | 58 | 25 | 21 | 13 | 9 | 7 | 12 |
| Full | 2 | 166 | 116 | 50 | 42 | 19 | 14 | 11 | 17 |
| Full | 4 | 332 | 232 | 100 | 84 | 31 | 24 | 19 | 29 |
| Full | 8 | 664 | 464 | 200 | 168 | 55 | 44 | 35 | 53 |

* **Sync** uses [the synchronized path criterion](a0_small_model.py).
  For example, the output projection must cover the context batch.
  In a single block no path bounds the projection batch in terms of the
  context batch. The pair falls outside this test.
* **Star** counts parts where every comparison of distinct holes has
  the same result hole, is directional and uses a consistent width
  difference per operand hole. This is the star criterion on the
  occurring names. Choose F at least one and at least every explicit
  width, center bias F and leaf bias F + w(x) − w(y). Singleton parts
  qualify vacuously.
* **Forest** uses the optional companion module `a0_forest`. Put it on
  the Python path and add `--forest` to reproduce this column. It tests
  the structure with `classify`, including a separate whole-store check.
  One raw block qualifies. In a full block, subtraction consumes both
  the scaled scores and their maximum. Their batch words coincide via
  reduction, but two different operand holes connect the same groups.
  Stacking raw blocks also leaves the fragment. The next residual uses
  the preceding residual both directly and through the attention branch.

These are overlapping sufficient criteria. They measure applicability,
without enumerating the resulting bounds or timing a solver. Even though
the forest test covers 53 of 55 parts at depth eight, it misses the
components containing the shared batch and input rows. A complete
decision for those graphs with unrestricted markers needs more work.

## A complete decision when every marker leads

In the historical all-leading translation, every explicit axis is
**after** the hole and closed terms also have empty left flanks.
Restricting assignments to leading markers then gives a complete
decision even for components with cycles. All 24 historical positive
graphs have a solution in this fragment. The expanded solutions to the
two historical batch controls show the cost of the restriction.

Today's prefix declarations violate the closed-term hypothesis.
The [sequence control](#why-the-sequence-control-changes-with-prefix-batches)
gives a counterexample to dropping it. For the full graph with source
[2,4], the least feasible ranks put the weights at rank two, which
forces a conflict. The rank-four witness has **leading markers on
every inferred row**, including the local labels. Restricting only the
inferred markers therefore does not justify checking only the least ranks.

[Shape.Leading](../../lean/shape/Shape/Leading.lean) proves completeness
for finite stores with empty left flanks throughout. Dimension names and row
names may repeat without restriction. Scalar constraints, flat equality,
marked equality and directional comparison all remain available.

1. Take any leading model and any smaller or equal vector of ranks that
   satisfies the rank constraints. Replace each row with the suffix of
   its new length, preserving the leading marker and all scalar variables.
   Each term now evaluates to the corresponding suffix of its old value.
   Equality takes equally long suffixes. A directional comparison still
   fits because the operand suffix is no longer than the result suffix,
   and every compared pair keeps its original offset from the right.
   `restrict` proves that all comparisons survive simultaneously.
2. The [rank preflight](../../lean/shape/Shape/GenerationRank.lean)
   computes ranks that are least on all occurring names when the rank
   constraints are feasible. By `minimum_model`, if a leading model
   exists then this very vector works. It is enough to check one joint
   rank choice, with no externally supplied rank limit.
3. Replace each hole x with one fresh scalar (x,i) per surviving axis.
   Reuse those scalars in every occurrence. `scalar_iff` proves equivalence
   to a store with no row holes. `solve_iff` and `sound` certify the
   executable search and its returned valuation. Lean uses finite
   enumeration of scalar values. The Python experiment instead propagates
   atom requirements and independently replays positives. Its
   implementation is outside the Lean proof.

For the [source operations](a0-generation.md), `generated` shows the
syntactic condition follows from empty leading flanks on declared layouts
and on every einsum pattern. `graph_iff` equates successful search with a
leading assignment of visible variables accepted by the direct graph
semantics. Local labels are unrestricted because only their flat words
are observed. Extra size setters in the attention experiment are handled
as store equations. The Lean graph theorem covers the parsed operation
fragment before those extra equations.

Both hypotheses matter. The Lean examples use two mutually refining holes
x and y, with x required to refine ◇[2] and a two-axis result required
to refine y. Result ◇[3,2] works at rank one with leading markers. Swap
the result axes and [2]◇ works, but no leading model remains. Separately,
allowing an explicit prefix in the result [2]x of a comparison with
operand ◇[3] permits x = ◇[3] while the least rank zero fails. Thus
leading assignments alone do not justify truncation.

## How much rank does an interior marker save?

Consider the full one-block graph with the current literal convention.
Keep the existing three axis roles, operand order, graph and two
declared batches fixed. Allow each inferred tensor row its own marker.
Compare the minimum batch rank of the attention weights to the minimum
when each inferred marker must sit at either endpoint. All other ranks
are unbounded. This is the hand-translated forward model with a separate
value source. The library's self-attention wrapper instead uses the same
source for Q, K and V and equates the result batch with the query batch.
The current compiler rejects the changed source in the first example.

Let X = [2] U with U a nonempty word of threes, and let the value
source have batch S = [2,5] U. Write n for the length of X. Then

| Allowed markers | Minimum weight batch rank | Example for X = [2,3] |
|---|---:|---|
| Anywhere | n+1 | [2,5,3] |
| Either endpoint per row | 2n+1 | [2,5,3,2,3] |

**Lower bounds.** The value projection V starts with S because the
source has a trailing marker. The context contraction requires equal
batch ranks for V and the weights and equates every batch coordinate
except the last. Thus their rank r is at least n+1.

The query starts with X. Its entire batch equals the score batch by
the first contraction. Follow the path from scores through scaling,
centering, exponential and division to the weights. Each comparison
preserves the operand's exact atoms. With endpoint markers it can
only add a prefix or suffix, so the weights contain X as a contiguous
block. At r = n+1 the forced prefix of the weights is S without its
last axis. Its only 2 is followed by 5, so X cannot start there.
The remaining one free axis is too short. At r ≥ n+2 all of S is
forced and the same obstruction holds. A fresh copy of X must fit
after S, giving r ≥ 2n+1. Even though the two sequence axes in the
context contraction have different labels, this argument needs no
equality between them.

**Witnesses.** Use the [reference certificate](a0_coverage.py) through
the exponential and sum, with batch X on the nonscalar activations.
Leave input and output rows unchanged throughout.

* With interior markers, give both exponential and sum the split [2]◇U.
  The weights can insert 5. Give weights, V, context and projected
  context batch S. Mark the projection [2]◇[5] U and use X [5] U for
  the residual, inserting U after the first axis of the projection.
* With endpoint markers, put the marker before the exponential and
  sum batches. Give weights, V, context and projection batch S X.
  Give the projection a leading marker and use X S X for the residual.
  All remaining inferred rows can use leading markers.

Thus the absolute rank difference grows with n. The raw graph has no
intervening normalization path. It would equate the second axis of X
with the 5 in S, which is impossible. For the other changed source
[7,3], the first axes already disagree in the raw graph. In the full
graph the endpoint construction works with X = [2,3] and S = [7,3].

Run `python3 -B docs/research/a0_coverage.py`. The prefix-batch checks
recover the local labels and replay all 17 witnesses (n = 2 through 9
and the [7,3] case). They enumerate candidate block offsets below and
at the endpoint threshold. Moving any one of the three specified
interior markers to either endpoint while keeping those ports fixed
fails recovery.

**Lean proof.** [`Shape.Attention.replaySeparation`](../../lean/shape/Shape/AttentionReplay.lean)
proves both minima for every n ≥ 2 on the 83 generated constraints.
The [lower bounds](../../lean/shape/Shape/Attention.lean) allow arbitrary
positive exact widths with basis tags and broadcast top. The
[attaining assignments](../../lean/shape/Shape/AttentionRank.lean)
use only default-basis atoms and top. The proof covers the full one-block
family X, S above. The translation from OCaml into that graph remains
manual. The raw graph and the alternative [7,3] source are outside this
theorem. See the [proof guide](../../lean/shape/README.md#attention-weight-rank).
