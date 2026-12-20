# A0 · What can a shape solver forget?

Two uses of a tensor can agree on every leading axis and disagree on the
last axis. Suppose the results are [2,3,9] and [2,3], and a later flat
equation gives their shared operand the word [3]. A leading 3 clashes
with 2 and a trailing 3 clashes with 9. Keeping just the shorter result
would let the trailing 3 through. The rank test alone succeeds.

This is the [Stage1 example](https://github.com/ahrefs/ocannl/issues/2984)
from the [historical review](../../archive/docs/reviews/2026-12-20/A0-solver-metatheory-review.md).
The [technical report](../ocannl-formal-core-technical-report.latex)
develops the repaired calculus. The [research agenda](https://github.com/ahrefs/ocannl/issues/2983)
also asks how much of that calculus describes the compiler.

## Ground caps

For a nonempty finite family of closed results, let *m* be the shortest
length. At offsets 0 through *m*−1 join the dimensions from the left
into P, and independently from the right into S. Different atoms join to
the claim-free broadcast top. Even an exact singleton remains an atom.
An operand with its marker after *i* axes and before *j* axes needs
*i* + *j* ≤ *m*. Its left axes must dominate the first *i* entries of
P. Its right axes, read backwards, must dominate the first *j* entries of
S. The example gives P = [2,3] and S = [⊤,⊤].

In [Shape.Caps](../../lean/shape/Shape/Caps.lean), `fits_iff` derives the
two checks from expansion. `summarize_iff` proves they replace replay.
`canonical` says equal accepted sets force equal tables. Thus
`one_cap_iff` requires P to equal the reverse of S. `surface_iff` links
the literal case to the consumers in A1.

**Two ordinary caps always suffice.** Keep one shortest original result
to enforce the rank limit. Add P followed by reversed S. The second cap
alone would admit operands too long, but on every operand of rank at most
*m* its two ends check exactly the required axes. This is `two_caps`.

The maximum rank 2*m* is sharp even with arbitrarily many caps.
For positive *m*, use *m* copies of **a** and a second result of those
same copies followed by **b** and *m*−1 copies of **a**, with **a** ≠ **b**.
Every equivalent cap must admit *m* leading copies of **a**. At rank
below 2*m*, the *m*th position from the right is still in that prefix.
So every such cap accepts the trailing operand **a** followed by
*m*−1 tops. The second original result refuses it (`rank_sharp`).
This bounds the rank needed to encode constraints as ordinary caps.
A solver storing the tables directly need never construct the long row.

## Binding, solutions and scheduling

* [Shape.Binding](../../lean/shape/Shape/Binding.lean) separates flat
  source equations from marked identities. `models_sub` justifies
  substitution by pulling back a valuation. `flat_unsound` shows where
  flat bindings break that argument. `inherit_iff` identifies the
  placement selected by open/closed matching. `grow_iff` characterizes
  the valuations that extend to a chosen template, and `deficit` proves
  coverage when all splits of the shortfall are allowed.
  `Trace.project_iff` composes these choices. A projected solution needs
  one extension consistent with every earlier event, including choices
  involving the same fresh names. `Trace.refute` requires coverage from
  the input, including the steps before the last split.
* [Shape.Principal](../../lean/shape/Shape/Principal.lean) treats visible
  dimension variables with atom lower bounds and directed comparisons.
  Two distinct atoms reaching a vertex force it to top. With at least
  two available atoms, a principal substitution exists exactly when
  every cap ends at a forced top and each edge either ends at a forced
  top or has a path back (`Store.principal_iff`). This includes cycles.
  In a normalized graph the criterion reduces to no caps and only
  reflexive edges (`Store.normalized_iff`). Even α ≤ β alone separates
  a satisfiable residual from a principal substitution. Lifting ground
  coverage to symbolic factorization here uses the constant/variable
  grammar and observability of every variable.
* [Shape.Rank.Scheduler](../../lean/shape/Shape/Scheduler.lean)
  combines signed rank preflight, the deferred row machine and finite
  dimension propagation. A new fact can wake parked rows, duplicate
  facts consume work, and a binding can reissue the entire store.
  `dispatch_lt` and `decreases` account for these events even when the
  queue grows. `dichotomy` rules out the ranks or proves termination
  for this scheduler. A blocked queue can still owe an equation.
  Row actions permit dropping jobs, so this is a scheduling theorem.
  Correspondence with production forwarding, speculative retries and
  rollback remains [open](https://github.com/ahrefs/ocannl/issues/2978).

## Reproducing the evidence

From the repository root, run these commands.

```sh
(cd lean/shape && lake --wfail build)
python3 docs/research/a0_cap_checks.py
python3 docs/research/a0_bounded.py
```

The first Python program checks the ground summary by expanding every
marked operand in a finite domain. The second implements Corollary 5.11
independently of OCaml. Supply an upper bound for each hole. A bound *h*
allows (*h*+1)(*h*+2)/2 rank and split choices. Repeated occurrences
share scalar slots and a split. In each branch, `greatest` propagates
upper atoms backwards. Every predecessor must equal the atom. Conflicting
requirements reject the branch. Setting every remaining variable to top
then satisfies every edge, yielding a greatest scalar witness for this
branch. `branches` retains the edges for the other solutions.

The script compares scalar answers with enumeration on a small alphabet,
then checks the late pin, a periodic word equation, incomparable branch
maxima and shared holes. For example, x[5,3] ≈ [3,5]x fails at rank zero
and succeeds at rank one with x = [3]. A least feasible rank from
preflight cannot serve as an upper bound. A negative answer excludes
only the specified box unless its bounds are independently justified.
Two checked algorithms decide the same bounded question. Ground search
enumerates words. [Symbolic search](a0-symbolic.md) enumerates placements
and computes a greatest scalar witness for each feasible placement.
The proof covers the Lean implementation. The [Python comparison](a0-cost.md)
measures separate implementations.

## Certified search

[Decision](../../lean/shape/Shape/Decision.lean) implements a small
reference semantics. `replay_iff` checks all five constraint kinds on a
ground answer, including a separate marked binding. `reduce` sends
every atom absent from the syntax to the broadcast top at once. A satisfied
axis comparison stays satisfied because the same map acts on both sides
and fixes top. The map commutes with splicing, and the gap retains its
length. This preserves existence and row lengths. It need not preserve
the values of arbitrary solutions.

`solveWith` tries joint assignments to all mentioned names over that
finite alphabet. Only row holes need upper bounds. The depth-first
traversal generates flank lengths, words and assignments on demand and
stops at the first successful replay. `solveWith_eq` proves it returns
the same first answer as searching the full candidate list.
`solveWith_iff` proves existence equivalence and `sound` checks the
returned witness as well as the bounds.

For alphabet size a and rank limit n, a single row has ∑ᵢ₌₀ⁿ (i+1)aⁱ
candidates. In [Compact](../../lean/shape/Shape/Compact.lean), the
executable check for `x[5,3] ≈ x[5,3]` gets cutoff 23 and returns the
empty row immediately. Materializing the list would require over three
trillion marked rows. A second check uses an explicit limit of 31.
Negative searches can still visit the entire
space. The verified negative result at the
[fork](../../lean/shape/Shape/Fork.lean) uses a rank limit of two
entailed by the input.

[Generation](a0-generation.md) relates a parsed graph to the marked store.
[GraphDecision.infer_iff](../../lean/shape/Shape/GraphDecision.lean)
requires limits on visible holes only. A spec label can match an entire
port including its fixed flanks. Its budget is the maximum rank of the
ports in the specifications, computed from those flanks and the visible
limits. Unused dictionary entries can be replaced by empty rows. The
zero-budget control would reject a one-axis identity if its fresh local
label also received zero.

The [small-model argument](a0-small-model.md) derives bounds for certain
stores with arbitrarily large solutions. The generated namespace has
infinitely many possible label names. [Compact](../../lean/shape/Shape/Compact.lean)
proves that restricting it to holes mentioned in the store preserves
satisfiability. `graph_iff` needs a directed path for every ordered pair
in that finite support. `groups_iff` permits separate groups of holes,
with unused names in singleton groups. Two holes in one constraint must
have the same group and each group needs its own paths. Dimension names
can occur in more than one group. [Components](../../lean/shape/Shape/Components.lean)
preserves a single scalar assignment throughout compression.

## Reading the evidence

* [Generation and rank checks](a0-generation.md) cover direct operations
  and the exact projection of generated assignments. A successful rank
  check can still leave no consistent placement.
* [Forwarding and paths](a0-forwarding.md) explain when the hidden
  intermediate can be eliminated. Direct propagation may reject a valid path.
* [Rank guard experiments](a0-termination.md) compare specific production
  transitions with a graph algorithm. They leave whole-driver termination open.
* [A0 paper plan](a0-paper.md) organizes the results around one shared use
  and records the evaluation and literature work still needed.
