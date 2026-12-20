# Which row bounds can travel through an intermediate?

[Issue #2982](https://github.com/ahrefs/ocannl/issues/2982) separates a
rank consequence from a comparison of axes. Write `c ≼ e` when the result
word `c` accepts the operand `e`. The result ignores its marker. The
operand inserts broadcast tops at its marker to match the result rank.
A top accepts any axis. Every other operand axis demands an equal atom,
which can include the basis and an exact singleton.

Take `c = [2,9]`, `e = [2]◇` and `w = ◇[2]`. The edge `c ≼ e`
checks the first axis. The edge `e ≼ w` compares the two singletons.
Forwarding directly to `c ≼ w` would check the last axis and reject
the store. The rank consequence `rank w ≤ rank c` still follows.

The following are checked in
[Shape.Forwarding](../../lean/shape/Shape/Forwarding.lean).
Build with `cd lean/shape && lake build Shape.Forwarding`.

## A sharp criterion for adding the direct comparison

Fix ground rows `e` and `w`. For every result that accepts `e` to accept
`w`, it is necessary and sufficient that

1. `rank w ≤ rank e`, and
2. the word obtained by inserting `rank e` tops at the marker of `e`
   accepts `w` (`sound_iff`).

If `e ≼ w` is known, the equivalent test is especially simple.
Count inward from each end of `w`. Every explicit axis past the length
of the corresponding flank of `e` must be top (`crossing_iff`).
For example, changing `w` in the example to `◇[⊤]` licenses forwarding.
The probe works because its gap exposes every crossing simultaneously.
A shorter gap could accidentally align a crossing with another copy of
the same atom. The criterion is uniform over incoming words. Extra
information about a particular word may justify a more local shortcut.

## What reciprocal edges imply

Two opposite comparisons hold exactly when the flat words agree
(`mutual_iff`). Thus even adding `w ≼ e` to the failing example does
not license aliasing. Moving the marker across a block preserves the
set of incoming comparisons exactly when the entire block is top
(`shift_iff`). This is about ground comparison contexts. A context
that explicitly asks for marked identity can still tell the difference.
A symbolic solver would need evidence valid in every remaining
valuation before using the shortcut.

## Elimination with shared witnesses

Let a fresh hidden middle `e` have a nonempty family of incoming
ground words and any finite family of outgoing ground marked rows.
These comparisons must be its only uses. At a chosen split `(k, m)`,
compute the summary `(P, S)` from [Caps](../../lean/shape/Shape/Caps.lean)
by joining from both ends. The first `k` entries of `P` followed by
the first `m` entries of `S` in reverse are the most informative
possible flat middle. Any other admissible middle at that split
only weakens axes to top. This candidate accepts every outgoing edge
that any other such middle can accept (`fixed_split`).

Consequently one can eliminate the middle exactly by enumerating
`k + m` up to the shortest input rank and testing all outgoing rows
against **the same** candidate (`project`). For a single input this
deletes the contiguous gap between a prefix and a suffix. There is no
assumption about a preferred closing policy. Binding the middle visibly,
or adding other uses, changes the projection problem.

The rank search cannot be bounded from the outgoing rank alone.
For distinct exact atoms `a,b`, take input `bⁿ a b` and the single
outgoing row `◇a`. The sole possible split is `(n+1, 0)` (`forced_rank`).
Every nonempty suffix ends in `b`, and the prefix ending in `a` is
unique. The smallest instance with `n=0` gives the essential shape of
#2982. The property for all `n` precludes truncating the search
at the rank of the outgoing operand.

## What passes along a path?

Write `Path n c w` for **n hidden rows and n+1 comparisons**,
from flat `c` to fixed marked `w`. Hidden rows are independently
quantified. Each one is shared between its two incident comparisons.

* At a fixed distance, delete one contiguous block per hidden row
  (possibly empty), then compare the surviving word with `w` at
  its own marker (`normal`). A hidden operand aligns by cutting out
  a gap from the incoming word and possibly weakening retained atoms
  to top. Postponing weakening can only help with the next comparison,
  because the intermediate is now a result at the same rank.
* Over **all positive distances**, the exact relation is subsequence
  followed by pointwise weakening to top (`closure`). Necessity follows
  by composing the deletions, including the final marker gap. For
  sufficiency, remove the unwanted positions one at a time and
  compare with the endpoint at equal ranks. Thus the rank deficit
  `length c - length w.flat` hidden rows suffice (`realize`).
  Empty deletions give the same criterion at any distance beyond
  that threshold (`saturated`).
* In #2982, the target has rank one below the source. The single
  hidden row makes the subsequence test exact, while removing it
  changes the verdict. Only the endpoint marker constrains the final
  cut. The source marker never matters.

This gives a necessary consequence along any path of actual comparisons.
It gives a sufficient test for the isolated existential path with enough
free middles. Replacing a fixed short path by its arbitrary-distance
relation, or choosing a different hidden witness for every path through
a shared variable, can invent solutions.

### The saturation threshold is sharp

Take the source `(⊤ a)ⁿ` and the endpoint `aⁿ◇` for an exact atom
`a`. The rank deficit is `n`. A path with `m` free intermediate rows
exists **iff** `n ≤ m` (`distance_sharp`). Each original `a` must
survive because there are just enough for the endpoint. Consequently
each arbitrary cut removes at most one of the separated tops. The
endpoint allows only a trailing gap, which cannot remove a top while
preserving every `a`. Deleting one top per hidden row attains the bound.

For example, `[⊤,2,⊤,2]` to `[2,2]◇` needs two free middle rows.
One choice is `◇[2,⊤,2]` followed by `[2]◇[2]`. The last comparison
changes the marker at equal rank. This is a worst-case bound on the
number of comparisons for given endpoints. It does not bound the
number of worklist steps of a solver.
