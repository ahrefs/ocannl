# A2 · Storage in the backward pass

Run `lake build` in `lean/adjoint` with Elan. The project pins Lean 4.36.0 and
uses only Std. The build checks the proofs and concrete examples, treats warnings
as errors and prints the axioms of the main theorems. This is a mathematical
model for [#2977](https://github.com/ahrefs/ocannl/issues/2977), separate from
the OCaml build.

## What reverses

[Routing.lean](Adjoint/Routing.lean) starts with a finite list of events. Each
event reads two operands at addresses `p i` and `q i`, multiplies by a fixed
weight and accumulates at `r i`. Repeated events contribute repeatedly.

* `linearization` expands the perturbed contraction including its quadratic term.
* `adjoint` pairs the linear term with an output cotangent. Exchanging the output
  with each input in turn gives the two pullbacks, even with overlapping reads.
* `Examples.mask_overwrite` reproduces the mechanism behind
  [overlapping window gradients](../../test/operations/overlapping_window_grads.ml).
  For windows [3,2] and [2,1], the middle input loses then wins. Saving a single
  mask bit per input with the last write winning sends gradient 18 instead of 11
  to the middle input.

The model uses formal polynomial coefficients over integers. A mask is fixed for
the pullback. The routing theorems leave ties to the gate producer and give no
floating-point, parallel scheduling or compiler refinement guarantee.

## Which cells can be shared?

[Storage.lean](Adjoint/Storage.lean) checks direct reads on a finite event list.
A layout declares a capacity and a slot per event. For fixed data, `store_iff`
requires in-bounds slots and equal values whenever two events share a slot.
For an unknown function of a supplied dependency key, `supports_iff` instead
requires equal keys at each collision. A key that omits a dependency invalidates
the application of the result. An overly detailed key can waste space.

`choose_spec` minimizes allocated cells among supplied layouts. With arbitrary
address arithmetic, `packed_safe` and `packed_minimal` show that exactly one cell
per distinct active key suffices and is necessary for the universal guarantee.
The reference decision procedure checks pairs of events. It does not infer keys
from OCaml code or price the cost of computing addresses.

For two overlapping width-two windows the example selector chooses 2 cells for
an output-only key, 3 for input-only and 4 for the pair. Even restricted to
actual max gates, `Windows.max_gate_lower_bound` proves the 4-cell lower bound
for one fixed layout over all inputs. Two inputs suffice to distinguish every
pair of events. A winner index decoded on read, a packed bit encoding or
recomputation uses a different model.

## Deriving the key for max gates

[MaxGate.lean](Adjoint/MaxGate.lean) treats each occurrence as a comparison
between one address and all the taps in its window. Scores at distinct
addresses are independent natural numbers. Every tied maximizer wins, as in
the overlapping-window tests. A rival is a distinct address in that window
other than the selected one.

`same_iff` proves that two gates agree on **every** input exactly when their
keys agree. Use the selected address and the set of rivals as the key. If
there are no rivals, use one common always-true key. Raising one address over
a background of zeros identifies the gates that count it as a rival. Lowering
one address against a background of ones then distinguishes different selected
addresses whenever the rival set is nonempty.

`supports_iff_wins` turns the generic layout test into an exact decision for
these gates. `optimal` proves that the packed layout uses the fewest cells
of any fixed direct layout. Windows [0,1] and [1,2] need four cells. Windows
[0,1] and [1,0,1] need only two for five events. This counts address sets
without regard to tap order, but the backward pass keeps every occurrence.
The reference key enumerates the whole address domain. Inferring windows from
the compiler, handling padding and NaNs, and proving
race-free writes are separate problems.

## What selection preserves

[Backward.lean](Adjoint/Backward.lean) connects these results.
`selected_pullbacks` proves that materializing a function of the supplied key
and reading it at the chosen addresses leaves both pullbacks unchanged.
`maxGate_pullbacks` specializes this to the mask computed by direct
comparisons. With the five events above and all scores tied, reloading two
cells gives contributions [2,3], preserving the repeated tap.

The executable examples run selection through the backward assignment. With
the same windows and cotangents, an output-only weight uses two cells and
gives [14,47,33], while the max gate uses four and gives [7,11,0]. These are
logical capacities. The reference store models the contents of each cell by a
list search. It makes no claim about a particular allocation or a speedup.

## Which binary tropical gates agree?

[Tropical.lean](Adjoint/Tropical.lean) uses arbitrary independent integer
arrays x and y. An occurrence selecting (a,b) wins if every active tap
(i,j) has x[i] + y[j] ≤ x[a] + y[b]. All ties win. This comparison also
makes sense for an empty tap list, where the gate is true.

`covers_iff` decides whether winning one gate entails a single comparison.
Cancel any coordinate common to both sides. Every selected address left
after cancellation must match that of the gate. A one-sided comparison
must occur among its taps after cancellation. A mixed comparison follows
exactly when the gate includes the tap (i,j) or **both** (i,b) and (a,j).
In the latter case the two one-sided inequalities add up to it.

For necessity, suppose both (i,j) and (i,b) are missing and i ≠ a, j ≠ b.
Set x[i], y[j] and y[b] to one and all other entries to zero. The selected
sum is one. Every tap scores at most one, yet the challenger scores two.
The symmetric construction covers a missing (a,j). In fact, `binary_iff`
proves that **zero and one suffice for every failure of implication**.
This gives a small exhaustive oracle independent of the symbolic test.

`same_iff` tests implication in both directions. For a fixed list of gates,
`key_iff` proves that two members agree on all inputs exactly when their
rows in the Boolean implication matrix are equal. This key uses addresses
alone. The proof requires independence between the two input arrays.
Floating-point rounding can even change whether a common offset preserves
a tie, so cancellation requires its own justification there.

## Inferring a direct layout from the assignment

[TropicalLayout.lean](Adjoint/TropicalLayout.lean) starts with active product
occurrences and their three projections. `gate_iff` derives the max gate by
collecting operand pairs with the same output. `supports_iff_gate` decides
whether a candidate direct layout is safe for every pair of integer input
arrays. `binary_safe` proves that safety on all binary arrays gives exactly
the same answer. `selection` minimizes over a candidate list and
`packed_optimal` gives the unrestricted minimum for direct layouts.
`pullbacks` shows that the two scatters from any safe saved mask agree with
recomputing each comparison. This includes every contribution in a tie.

| Assignment | Active occurrences | Minimum gate cells | One cell per left address safe? |
| --- | ---: | ---: | --- |
| `o<+k; k => o`, two windows, width two | 4 | 4 | No |
| `2*o<+k; k => o`, same extents | 4 | 4 | Yes |
| `ik; j => ij`, 2 rows, 3 columns, 2 taps | 12 | 4 | Yes |
| `ik; jk => ij`, same extents | 12 | 12 | No |

The checked table concerns the **final gate alone**. In the third row a
column adds a constant to every tap. The intermediate sums can change even
when the gate is shared. This does not license switching to the existing
`nonoverlapping` implementation in [Operation.tropical](../../tensor/operation.ml),
which changes the placement of the sums as well. The model takes valid
active occurrences as input, excludes sentinel scores and leaves physical
allocation, parallel writes and scheduling open.

## When can the column axis disappear?

[TropicalAxes.lean](Adjoint/TropicalAxes.lean) takes the matrix examples
above to arbitrary lists of rows i, columns j and taps k. A product
occurrence reads (i,k) on the left and (j,label(k)) on the right, and
writes (i,j). The label function may identify some or all taps.

`symbolic_iff` derives a key without constructing the implication matrix.

* With one distinct tap, every occurrence wins. A single cell suffices
  when the product is nonempty.
* With multiple distinct taps, the key always includes (i,k). Lowering
  that one left score makes it lose to a rival while every other selected
  left address still wins.
* Include j exactly when the right label varies across taps. Lowering
  the selected right score then makes a different label win, leaving all
  other columns unaffected. A constant label cancels from each comparison.

`safe_iff` certifies any bounded layout by collision agreement on this key.
For a layout faithfully indexing the left operand, `leftLayout` gives a
test independent of the product size. Accept if the row list is empty, the
column list has at most one distinct entry, or all taps have the same right
label. This requires only linear scans of the columns and taps with
constant-time labels and equality. No score data or output loop is needed.

## Checking the predictions against OCaml

[gate_layouts.ml](../../test/operations/gate_layouts.ml) joins the two backward
`Where` scatters by their actual mask addresses and checks that the resulting
triples recover the forward event multiset. This keeps duplicate occurrences
and avoids assuming a common traversal order. Five small contractions compare
the materialized gates and gradients with direct recomputation. For each one,
the experiment also checks every inferred implication against all binary
inputs and replays both scatters with the packed mask.

In the constant-offset matrix example the existing mask has 12 cells
(48 logical bytes). Packing needs 4 (16 bytes at the same precision).
With tap-dependent offsets both need 12. These sizes exclude the address map
and all other tensors. Only the original assignment runs in the backend.

The binary32 control gives a reason to keep this optimization experimental.
Adding 0 to scores 1 and 0 gives a unique winner. Adding 2^24 to both and
rounding each sum to nearest even gives a tie. Even though the column adds
one common offset, the gate can depend on the column in floating point.

## Which winner bits still agree after rounding?

[Rounded.lean](Adjoint/Rounded.lean) allows an arbitrary right address
`addr(j,k)`. The tap list is common to every output `(i,j)`. Each tap k
reads `x(i,k)` and `y(addr(j,k))`. Columns can share some or all addresses.
The two arrays are independently assignable. A tap wins if it passes every
pairwise comparison at that output, including ties.

With multiple distinct taps the exact key is **(i, k, right profile)**.
The profile lists `addr(j,l)` for every tap l in order. With one distinct
tap the key is constant, even when that tap occurs many times.
`key_sound` needs only deterministic pairwise comparisons that pass on
identical input pairs. `key_iff` proves necessity when the comparison admits
the following six scores, up to order and ties.

| Left value | Zero offset | Unit offset | High offset |
| --- | ---: | ---: | ---: |
| 0 | 0 | 1 | 3 |
| 1 | 1 | 2 | 3 |

The table shows ranks. The high offset collapses a strict difference.
The proof gives three small witnesses.

* Lowering one left entry separates distinct selected left addresses.
* If selected right addresses differ, give just one the high offset.
  Its depressed selection now ties or beats each rival. The other loses.
* If the selected addresses agree but a rival's addresses differ, boost
  one of its offsets by one, choosing an address different from the
  selection. Give only this rival and the selection a left one. No other
  rival can reach two, even if it aliases the boosted address.

Thus even a constant offset across taps can require different cells for
different columns, unlike the integer rule above. An axis that merely
repeats the entire profile can still be discarded. The assumptions exclude
unordered comparisons such as NaN against itself.

[RoundedLayout.lean](Adjoint/RoundedLayout.lean) proves that checking
those probe inputs suffices for any fixed direct layout (`probe_iff`).
`supports_iff_safe` replaces that input search with a test of addresses and
bounds. `packed_optimal` and `capacity_eq` give the minimum cell count.

* With no events the count is zero.
* With one distinct tap and at least one event it is one.
* Otherwise multiply the numbers of distinct rows, taps and right profiles.

`capacity` computes this number without enumerating row-column pairs.
`pullbacks` preserves both integer gradient scatters, including repeated
events. `replay` also preserves any stateful fold that consumes this same
sequence of events and winner bits. The step function can round its updates.
The proof requires the same order and leaves concurrent writes open.

## Computing one mask per group of replicas

[RoundedReplica.lean](Adjoint/RoundedReplica.lean) turns the criterion
into a writer for the replicated output in
[gate_rounded.ml](../../test/operations/gate_rounded.ml). At each
`(i,j,k)` it compares the score to the maximum at `(i,j,0)`. The
`compact_eq` theorem requires that the representative exists and all
replicas read identical right addresses at every active tap. It works
with any linearly ordered score type, provided forward and backward use
the same scoring function. `compact_pullbacks` retains each replica's
own incoming cotangent.

The checked example has two rows, two columns, three replicas and three
taps. `Integral.minimum` proves 12 direct cells necessary and sufficient
for its 36 product events. The offset 2^24 makes 1 and 0 tie in the second
column. The computed gradients are `[[63,56,0],[0,4032,4032]]` and
`[903,7280]`.

`Integral.witness` checks all 36 comparisons of the six probe scores by
rounding signed integer sums to 24 significant bits, nearest with ties
to even. This model uses unbounded exponents. The probes and fixture stay
in binary32 range and have exactly representable inputs. This leaves
IEEE formats in general, compiler lowering and backend arithmetic outside
the theorem.
